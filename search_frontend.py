import math
import os
import pickle
from collections import Counter

import numpy as np
from flask import Flask, request, jsonify

import sys
import inverted_index_gcp
from inverted_index_gcp import InvertedIndex, BLOCK_SIZE, TUPLE_SIZE  # noqa: F401 (needed to unpickle)
# The index pickles were written on the Spark cluster, where the module was
# named inverted_index_gcp_run; point that name at the same module.
sys.modules.setdefault('inverted_index_gcp_run', inverted_index_gcp)
from tokenizer import tokenize

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Root directory holding body_index/, title_index/, anchor_index/, aux/ ...
# On GCP the index is copied from the bucket to the VM's local disk first.
INDEX_DIR = os.environ.get('INDEX_DIR', os.path.expanduser('~/index'))

# /search ranking parameters (tuned in stage 6, see experiments log)
WEIGHTS = {
    'body': 0.50,       # BM25 on body, normalised by the max score of the query
    'title': 0.30,      # share of distinct query terms that appear in the title
    'anchor': 0.10,     # share of distinct query terms in anchor text
    'pagerank': 0.05,   # log(1 + PageRank), normalised by the corpus max
    'pageviews': 0.05,  # log(1 + page views), normalised by the corpus max
}
BM25_K1 = 1.5
BM25_B = 0.75


class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)


app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False


# ---------------------------------------------------------------------------
# Loading (once, when the server starts)
# ---------------------------------------------------------------------------
def _load_pickle(rel_path, default=None):
    path = os.path.join(INDEX_DIR, rel_path)
    if not os.path.exists(path):
        print(f'[load] missing {rel_path}')
        return default
    with open(path, 'rb') as f:
        return pickle.load(f)


def _load_index(folder, name):
    idx = _load_pickle(os.path.join(folder, f'{name}.pkl'))
    if idx is not None:
        print(f'[load] {name}: {len(idx.df):,} terms')
    return idx


INDEXES = {
    'body': _load_index('body_index', 'body'),
    'title': _load_index('title_index', 'title'),
    'anchor': _load_index('anchor_index', 'anchor'),
}

ID2TITLE = _load_pickle('aux/id2title.pkl', {})
_stats = _load_pickle('aux/corpus_stats.pkl', {'N': 1, 'avgdl': 1.0})
N_DOCS, AVGDL = _stats['N'], _stats['avgdl']


def _to_array(d, dtype, size):
    """dict {doc_id: value} -> dense numpy array indexed by doc_id (fast lookups)."""
    arr = np.zeros(size, dtype=dtype)
    if d:
        keys = np.fromiter(d.keys(), dtype=np.int64, count=len(d))
        vals = np.fromiter(d.values(), dtype=np.float64, count=len(d))
        ok = keys < size
        arr[keys[ok]] = vals[ok]
    return arr


_doc_len = _load_pickle('aux/doc_len.pkl', {})
_doc_norm = _load_pickle('aux/doc_norm.pkl', {})
_pagerank = _load_pickle('aux/pagerank.pkl', {})
_pageviews = _load_pickle('aux/pageviews.pkl', {})
MAX_ID = 1 + max([max(d) for d in (ID2TITLE, _pagerank, _pageviews) if d] + [0])

DOC_LEN = _to_array(_doc_len, np.float32, MAX_ID)
DOC_NORM = _to_array(_doc_norm, np.float32, MAX_ID)
PAGERANK = _to_array(_pagerank, np.float32, MAX_ID)
PAGEVIEWS = _to_array(_pageviews, np.float64, MAX_ID)
LOG_PR_MAX = math.log1p(float(PAGERANK.max())) or 1.0
LOG_PV_MAX = math.log1p(float(PAGEVIEWS.max())) or 1.0
del _doc_len, _doc_norm, _pagerank, _pageviews
print(f'[load] done: N={N_DOCS:,} max_id={MAX_ID:,}')


# ---------------------------------------------------------------------------
# Posting lists
# ---------------------------------------------------------------------------
_EMPTY = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64))


def read_posting_list(index, term):
    """Return (doc_ids, tfs) as numpy arrays. Reads the binary posting file
    directly from local disk and decodes all 6-byte records at once."""
    if index is None or term not in index.posting_locs:
        return _EMPTY
    n_bytes = index.df[term] * TUPLE_SIZE
    chunks = []
    for f_name, offset in index.posting_locs[term]:
        with open(os.path.join(INDEX_DIR, f_name), 'rb') as f:
            f.seek(offset)
            n_read = min(n_bytes, BLOCK_SIZE - offset)
            chunks.append(f.read(n_read))
            n_bytes -= n_read
    a = np.frombuffer(b''.join(chunks), dtype=np.uint8).reshape(-1, TUPLE_SIZE).astype(np.int64)
    doc_ids = (a[:, 0] << 24) | (a[:, 1] << 16) | (a[:, 2] << 8) | a[:, 3]
    tfs = ((a[:, 4] << 8) | a[:, 5]).astype(np.float64)
    return doc_ids, tfs


def _sum_by_doc(id_arrays, score_arrays):
    """Sum scores of the same doc_id coming from several posting lists."""
    if not id_arrays:
        return _EMPTY
    ids = np.concatenate(id_arrays)
    scores = np.concatenate(score_arrays)
    uniq, inv = np.unique(ids, return_inverse=True)
    return uniq, np.bincount(inv, weights=scores)


def _top(ids, scores, k):
    """Indices of the k best scores, best first."""
    if len(ids) > k:
        part = np.argpartition(-scores, k - 1)[:k]
        return part[np.argsort(-scores[part], kind='stable')]
    return np.argsort(-scores, kind='stable')


def _results(ids):
    return [(str(int(i)), ID2TITLE.get(int(i), '')) for i in ids]


# ---------------------------------------------------------------------------
# Ranking functions
# ---------------------------------------------------------------------------
def _safe_lookup(arr, ids):
    out = np.zeros(len(ids), dtype=np.float64)
    ok = ids < len(arr)
    out[ok] = arr[ids[ok]]
    return out


def cosine_tfidf(index, terms):
    """Cosine similarity of tf-idf vectors, weights = raw tf * idf with
    idf = log10(N/df), matching how doc_norm was built (see FORMAT.md):
    score(q,d) = sum_w (tf_q*idf)(tf_d*idf) / (doc_norm[d] * |q|)"""
    if not terms:
        return _EMPTY
    q_tf = Counter(terms)
    id_arrays, score_arrays, q_sq = [], [], 0.0
    for term, cnt in q_tf.items():
        df = index.df.get(term, 0)
        if df == 0:
            continue
        idf = math.log10(N_DOCS / df)
        w_q = cnt * idf
        q_sq += w_q ** 2
        ids, tfs = read_posting_list(index, term)
        id_arrays.append(ids)
        score_arrays.append(w_q * tfs * idf)
    ids, dots = _sum_by_doc(id_arrays, score_arrays)
    if len(ids) == 0 or q_sq == 0:
        return _EMPTY
    norms = _safe_lookup(DOC_NORM, ids)
    norms[norms == 0] = 1
    return ids, dots / (math.sqrt(q_sq) * norms)


def bm25(index, terms, k1=BM25_K1, b=BM25_B):
    id_arrays, score_arrays = [], []
    for term in set(terms):
        df = index.df.get(term, 0)
        if df == 0:
            continue
        idf = math.log((N_DOCS - df + 0.5) / (df + 0.5) + 1)
        ids, tfs = read_posting_list(index, term)
        dl = _safe_lookup(DOC_LEN, ids)
        id_arrays.append(ids)
        score_arrays.append(idf * tfs * (k1 + 1) / (tfs + k1 * (1 - b + b * dl / AVGDL)))
    return _sum_by_doc(id_arrays, score_arrays)


def distinct_term_matches(index, terms):
    """Number of DISTINCT query terms that appear in each doc (binary ranking)."""
    id_arrays, score_arrays = [], []
    for term in set(terms):
        ids, _ = read_posting_list(index, term)
        id_arrays.append(ids)
        score_arrays.append(np.ones(len(ids)))
    return _sum_by_doc(id_arrays, score_arrays)


def binary_ranking(index, query):
    terms = tokenize(query)
    ids, counts = distinct_term_matches(index, terms)
    return _results(ids[np.argsort(-counts, kind='stable')])


def combined_scores(query, k1=BM25_K1, b=BM25_B, weights=None):
    """All /search score components for the candidate docs.
    Every component is scaled to [0, 1], so the final score is a weighted sum."""
    weights = weights or WEIGHTS
    terms = tokenize(query)
    n_terms = max(len(set(terms)), 1)

    parts = {
        'body': bm25(INDEXES['body'], terms, k1=k1, b=b),
        'title': distinct_term_matches(INDEXES['title'], terms),
        'anchor': distinct_term_matches(INDEXES['anchor'], terms),
    }
    all_ids = np.unique(np.concatenate([p[0] for p in parts.values()]))
    if len(all_ids) == 0:
        return all_ids, np.zeros(0), {}
    comps = {}
    for name, (ids, scores) in parts.items():
        col = np.zeros(len(all_ids))
        col[np.searchsorted(all_ids, ids)] = scores
        comps[name] = col
    if comps['body'].max() > 0:
        comps['body'] = comps['body'] / comps['body'].max()
    comps['title'] = comps['title'] / n_terms
    comps['anchor'] = comps['anchor'] / n_terms
    comps['pagerank'] = np.log1p(_safe_lookup(PAGERANK, all_ids)) / LOG_PR_MAX
    comps['pageviews'] = np.log1p(_safe_lookup(PAGEVIEWS, all_ids)) / LOG_PV_MAX
    total = sum(weights[k] * comps[k] for k in weights)
    return all_ids, total, comps


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.errorhandler(Exception)
def _on_error(e):
    """Never crash during the testing period: log the error, return no results."""
    app.logger.exception(e)
    return jsonify([]), 200


@app.route("/search")
def search():
    ''' Returns up to a 100 of your best search results for the query. This is
        the place to put forward your best search engine, and you are free to
        implement the retrieval whoever you'd like within the bound of the
        project requirements (efficiency, quality, etc.). That means it is up to
        you to decide on whether to use stemming, remove stopwords, use
        PageRank, query expansion, etc.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    ids, total, _ = combined_scores(query)
    if len(ids):
        res = _results(ids[_top(ids, total, 100)])
    # END SOLUTION
    return jsonify(res)


@app.route("/search_explain")
def search_explain():
    ''' Development helper (not part of the graded API): top 20 /search results
        with every score component, to understand why a document ranked where
        it did. Example: /search_explain?query=hello+world '''
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify([])
    ids, total, comps = combined_scores(query)
    out = []
    for i in _top(ids, total, 20) if len(ids) else []:
        row = {'id': str(int(ids[i])), 'doc_title': ID2TITLE.get(int(ids[i]), ''),
               'total': round(float(total[i]), 4)}
        row.update({k: round(float(v[i]), 4) for k, v in comps.items()})
        out.append(row)
    return jsonify(out)


@app.route("/search_components")
def search_components():
    ''' Tuning helper (not part of the graded API). Returns the score components
        of the candidate documents of a query, so weights can be tuned offline
        (in Colab) without restarting the server for every combination.
        Candidates = union of the top K by each component (body, title, anchor)
        and by the current /search score, so no strong candidate is missed.
        Optional params: k (default 300), k1 and b (BM25 parameters).
        Example: /search_components?query=hello+world&k=300&k1=1.2&b=0.75
    Returns:
    --------
        {"components": ["body", "title", ...],
         "ids": ["12", ...],
         "values": [[body, title, anchor, pagerank, pageviews], ...]}
    '''
    query = request.args.get('query', '')
    k = int(request.args.get('k', 300))
    k1 = float(request.args.get('k1', BM25_K1))
    b = float(request.args.get('b', BM25_B))
    names = list(WEIGHTS)
    if len(query) == 0:
        return jsonify({'components': names, 'ids': [], 'values': []})
    ids, total, comps = combined_scores(query, k1=k1, b=b)
    if len(ids) == 0:
        return jsonify({'components': names, 'ids': [], 'values': []})
    keep = set(_top(ids, total, k).tolist())
    for name in ('body', 'title', 'anchor'):
        keep.update(_top(ids, comps[name], k).tolist())
    keep = np.array(sorted(keep))
    values = np.stack([comps[n][keep] for n in names], axis=1).round(5)
    return jsonify({'components': names,
                    'ids': [str(int(i)) for i in ids[keep]],
                    'values': values.tolist()})


@app.route("/search_body")
def search_body():
    ''' Returns up to a 100 search results for the query using TFIDF AND COSINE
        SIMILARITY OF THE BODY OF ARTICLES ONLY. DO NOT use stemming. DO USE the
        staff-provided tokenizer from Assignment 3 (GCP part) to do the
        tokenization and remove stopwords.

        To issue a query navigate to a URL like:
         http://YOUR_SERVER_DOMAIN/search_body?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of up to 100 search results, ordered from best to worst where each
        element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    ids, scores = cosine_tfidf(INDEXES['body'], tokenize(query))
    if len(ids):
        res = _results(ids[_top(ids, scores, 100)])
    # END SOLUTION
    return jsonify(res)


@app.route("/search_title")
def search_title():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD
        IN THE TITLE of articles, ordered in descending order of the NUMBER OF
        DISTINCT QUERY WORDS that appear in the title. DO NOT use stemming. DO
        USE the staff-provided tokenizer from Assignment 3 (GCP part) to do the
        tokenization and remove stopwords. For example, a document
        with a title that matches two distinct query words will be ranked before a
        document with a title that matches only one distinct query word,
        regardless of the number of times the term appeared in the title (or
        query).

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_title?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    res = binary_ranking(INDEXES['title'], query)
    # END SOLUTION
    return jsonify(res)


@app.route("/search_anchor")
def search_anchor():
    ''' Returns ALL (not just top 100) search results that contain A QUERY WORD
        IN THE ANCHOR TEXT of articles, ordered in descending order of the
        NUMBER OF QUERY WORDS that appear in anchor text linking to the page.
        DO NOT use stemming. DO USE the staff-provided tokenizer from Assignment
        3 (GCP part) to do the tokenization and remove stopwords. For example,
        a document with a anchor text that matches two distinct query words will
        be ranked before a document with anchor text that matches only one
        distinct query word, regardless of the number of times the term appeared
        in the anchor text (or query).

        Test this by navigating to the a URL like:
         http://YOUR_SERVER_DOMAIN/search_anchor?query=hello+world
        where YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ALL (not just top 100) search results, ordered from best to
        worst where each element is a tuple (wiki_id, title).
    '''
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    res = binary_ranking(INDEXES['anchor'], query)
    # END SOLUTION
    return jsonify(res)


@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    ''' Returns PageRank values for a list of provided wiki article IDs.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pagerank
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pagerank', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of floats:
          list of PageRank scores that correrspond to the provided article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    ids = np.array([int(i) for i in wiki_ids], dtype=np.int64)
    res = [float(x) for x in _safe_lookup(PAGERANK, ids)]
    # END SOLUTION
    return jsonify(res)


@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    ''' Returns the number of page views that each of the provide wiki articles
        had in August 2021.

        Test this by issuing a POST request to a URL like:
          http://YOUR_SERVER_DOMAIN/get_pageview
        with a json payload of the list of article ids. In python do:
          import requests
          requests.post('http://YOUR_SERVER_DOMAIN/get_pageview', json=[1,5,8])
        As before YOUR_SERVER_DOMAIN is something like XXXX-XX-XX-XX-XX.ngrok.io
        if you're using ngrok on Colab or your external IP on GCP.
    Returns:
    --------
        list of ints:
          list of page view numbers from August 2021 that correrspond to the
          provided list article IDs.
    '''
    res = []
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
      return jsonify(res)
    # BEGIN SOLUTION
    ids = np.array([int(i) for i in wiki_ids], dtype=np.int64)
    res = [int(x) for x in _safe_lookup(PAGEVIEWS, ids)]
    # END SOLUTION
    return jsonify(res)


def run(**options):
    app.run(**options)


if __name__ == '__main__':
    # run the Flask RESTful API, make the server publicly available (host='0.0.0.0') on port 8080
    # debug=False: the debug reloader would load the whole index twice
    app.run(host='0.0.0.0', port=8080, debug=False, threaded=True)
