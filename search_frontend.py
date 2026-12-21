from flask import Flask, request, jsonify
import re
import math
import pickle
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import numpy as np
from inverted_index_gcp import InvertedIndex, MultiFileReader

english_stopwords= frozenset(stopwords.words('english'))
corpus_stopwords= ["category", "references", "also", "external", "links",
                    "may", "first", "see", "history", "people", "one", "two",
                    "part", "thumb", "including", "second", "following",
                    "many", "however", "would", "became"]
all_stopwords= english_stopwords.union(corpus_stopwords)
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

def tokenize(text):
    tokens= [m.group() for m in RE_WORD.finditer(text.lower())]
    return [t for t in tokens if t not in all_stopwords]

stemmer = PorterStemmer()
def tokenize_stem(text):
    return [stemmer.stem(t) for t in tokenize(text)]
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

body_index = InvertedIndex.read_index("postings_gcp", "index")
title_index = InvertedIndex.read_index("postings_title", "index")
anchor_index = InvertedIndex.read_index("postings_anchor", "index")
body_stem_index = InvertedIndex.read_index("postings_body_stem", "index")
title_stem_index = InvertedIndex.read_index("postings_title_stem", "index")

id2title = load_pickle("titles/id2title.pkl")
doc_norms = load_pickle("doc_stats/doc_norms.pkl")
pagerank = load_pickle("pagerank/pagerank.pkl")
pageviews = load_pickle("pageviews/pageviews.pkl")
N = len(id2title)
doc_lens_dict = load_pickle("doc_stats/doc_lens.pkl")
avg_doc_len = sum(doc_lens_dict.values()) / len(doc_lens_dict)
doc_lens = np.zeros(max(doc_lens_dict) + 1, dtype=np.int32)
doc_lens[list(doc_lens_dict.keys())] = list(doc_lens_dict.values())
del doc_lens_dict
K1 = 1.5
B = 0.25
TITLE_WEIGHT = 0.25
ANCHOR_WEIGHT = 0.1
PAGERANK_WEIGHT = 0
PAGEVIEW_WEIGHT = 1
STEM_SHARE = 0.5

def binary_search(query, index):
    query_words= set(tokenize(query))
    doc_scores= Counter()
    for word in query_words:
        posting_list = index.read_a_posting_list(".", word)
        for doc_id, tf in posting_list:
            doc_scores[doc_id] += 1
    ranked = sorted(doc_scores.items(), key=lambda pair: pair[1], reverse=True)
    return [(str(doc_id), id2title.get(doc_id, "")) for doc_id, score in ranked]

def cosine_search(query, index, norms, top_n=100):
    query_counts = Counter(tokenize(query))

    query_weights= {}
    for word, tf in query_counts.items():
        df = index.df.get(word)
        if df is None:
            continue
        query_weights[word] = tf * math.log10(N / df)

    query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
    if query_norm == 0:
        return []

    doc_scores= Counter()
    for word, q_weight in query_weights.items():
        idf = math.log10(N / index.df[word])
        posting_list = index.read_a_posting_list("postings_gcp", word)
        for doc_id, tf in posting_list:
            doc_scores[doc_id] += q_weight * (tf * idf)

    for doc_id in doc_scores:
        doc_scores[doc_id] = doc_scores[doc_id] / (norms[doc_id] * query_norm)

    top = doc_scores.most_common(top_n)
    return [(str(doc_id), id2title.get(doc_id, "")) for doc_id, score in top]

def read_postings(index, base_dir, word):
    reader = MultiFileReader(base_dir)
    data = reader.read(index.posting_locs[word], index.df[word] * 6)
    reader.close()
    postings = np.frombuffer(data, dtype=[("doc_id", ">u4"), ("tf", ">u2")])
    return postings["doc_id"].astype(np.int64), postings["tf"].astype(np.float64)

def add_bm25_scores(words, index, base_dir, weight, doc_ids, scores):
    for word in set(words):
        df = index.df.get(word)
        if df is None:
            continue
        idf = math.log10((N + 1) / df)
        ids, tf = read_postings(index, base_dir, word)
        length_factor = 1 - B + B * doc_lens[ids] / avg_doc_len
        doc_ids.append(ids)
        scores.append(weight * idf * tf * (K1 + 1) / (tf + K1 * length_factor))

def add_body_scores(query, doc_ids, scores):
    add_bm25_scores(tokenize_stem(query), body_stem_index, ".", STEM_SHARE, doc_ids, scores)
    add_bm25_scores(tokenize(query), body_index, "postings_gcp", 1 - STEM_SHARE, doc_ids, scores)

def add_title_scores(query, doc_ids, scores):
    for word in set(tokenize_stem(query)):
        df = title_stem_index.df.get(word)
        if df is None:
            continue
        idf = math.log10((N + 1) / df)
        ids, tf = read_postings(title_stem_index, ".", word)
        doc_ids.append(ids)
        scores.append(TITLE_WEIGHT * idf * np.ones(len(ids)))

def add_anchor_scores(query, doc_ids, scores):
    for word in set(tokenize(query)):
        df = anchor_index.df.get(word)
        if df is None:
            continue
        idf = math.log10((N + 1) / df)
        ids, tf = read_postings(anchor_index, ".", word)
        doc_ids.append(ids)
        scores.append(ANCHOR_WEIGHT * idf * np.log10(1 + tf))

def top_results(doc_ids, scores, top_n=100):
    if len(doc_ids) == 0:
        return []
    all_ids = np.concatenate(doc_ids)
    all_scores = np.concatenate(scores)
    unique_ids, positions = np.unique(all_ids, return_inverse=True)
    total_scores = np.bincount(positions, weights=all_scores)
    best = np.argsort(-total_scores)[:1000]

    doc_scores = Counter()
    for i in best:
        doc_id = int(unique_ids[i])
        rank = pagerank.get(doc_id, 0)
        views = pageviews.get(doc_id, 0)
        doc_scores[doc_id] = total_scores[i]
        doc_scores[doc_id] += PAGERANK_WEIGHT * math.log10(1 + rank)
        doc_scores[doc_id] += PAGEVIEW_WEIGHT * math.log10(1 + views)

    top = doc_scores.most_common(top_n)
    return [(str(doc_id), id2title.get(doc_id, "")) for doc_id, score in top]

class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)

app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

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
    doc_ids = []
    scores = []
    add_body_scores(query, doc_ids, scores)
    add_title_scores(query, doc_ids, scores)
    add_anchor_scores(query, doc_ids, scores)
    res = top_results(doc_ids, scores)
    # END SOLUTION
    return jsonify(res)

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
    res = cosine_search(query, body_index, doc_norms)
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
    res = binary_search(query, title_index)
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
    res = binary_search(query, anchor_index)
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
    res = [float(pagerank.get(int(doc_id), 0.0)) for doc_id in wiki_ids]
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
    res = [int(pageviews.get(int(doc_id), 0)) for doc_id in wiki_ids]
    # END SOLUTION
    return jsonify(res)

def run(**options):
    app.run(**options)

if __name__ == '__main__':
    # run the Flask RESTful API, make the server publicly available (host='0.0.0.0') on port 8080
    app.run(host='0.0.0.0', port=8080, debug=False)
