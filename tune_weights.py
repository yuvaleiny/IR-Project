import json
import math
import random
from itertools import product
import numpy as np
import search_frontend as se

K1 = 1.5
B_VALUES = [0.25, 0.4]
STEM_SHARES = [1, 0.75, 0.5, 0.25, 0]
TITLE_WEIGHTS = [0.25, 0.5]
ANCHOR_WEIGHTS = [0.1, 0.25]
PAGEVIEW_WEIGHTS = [0.5, 1, 1.5]
DROPPED_WEIGHTS = [0, 0.5, 1, 2, 3]
CURRENT = (0.25, 1, 0.25, 0.1, 1, 0)
NAMES = ["b", "stem", "title", "anchor", "pageviews", "dropped"]

test_queries = ["Viking exploration North America",
                "Roman aqueducts engineering innovation",
                "DNA double helix discovery",
                "Robotics automation industry",
                "Shakespeare plays Elizabethan theatre",
                "Samurai code Bushido Japan"]


def precision_at_k(true_list, predicted_list, k):
    true_set = frozenset(true_list)
    predicted_list = predicted_list[:k]
    if len(predicted_list) == 0:
        return 0.0
    return round(len([1 for doc_id in predicted_list if doc_id in true_set]) / len(predicted_list), 3)
def recall_at_k(true_list, predicted_list, k):
    true_set = frozenset(true_list)
    predicted_list = predicted_list[:k]
    if len(true_set) < 1:
        return 1.0
    return round(len([1 for doc_id in predicted_list if doc_id in true_set]) / len(true_set), 3)
def f1_at_k(true_list, predicted_list, k):
    p = precision_at_k(true_list, predicted_list, k)
    r = recall_at_k(true_list, predicted_list, k)
    if p == 0.0 or r == 0.0:
        return 0.0
    return round(2.0 / (1.0/p + 1.0/r), 3)
def results_quality(true_list, predicted_list):
    p5 = precision_at_k(true_list, predicted_list, 5)
    f1_30 = f1_at_k(true_list, predicted_list, 30)
    if p5 == 0.0 or f1_30 == 0.0:
        return 0.0
    return round(2.0 / (1.0/p5 + 1.0/f1_30), 3)


view_scores = np.zeros(len(se.doc_lens))
for doc_id, views in se.pageviews.items():
    if doc_id < len(view_scores):
        view_scores[doc_id] = math.log10(1 + views)

def get_postings(words, index, base_dir):
    postings = []
    for word in set(words):
        df = index.df.get(word)
        if df is None:
            continue
        idf = math.log10((se.N + 1) / df)
        ids, tf = se.read_postings(index, base_dir, word)
        postings.append((ids, tf, idf))
    return postings

def body_scores(postings, all_ids, b):
    scores = np.zeros(len(all_ids))
    for ids, tf, idf in postings:
        length_factor = 1 - b + b * se.doc_lens[ids] / se.avg_doc_len
        positions = np.searchsorted(all_ids, ids)
        scores[positions] += idf * tf * (K1 + 1) / (tf + K1 * length_factor)
    return scores

def dropped_words(text):
    tokens = [m.group() for m in se.RE_WORD.finditer(text.lower())]
    return set(t for t in tokens if t in se.corpus_stopwords)

def dropped_scores(query, doc_ids):
    query_words = dropped_words(query)
    if len(query_words) == 0:
        return np.zeros(len(doc_ids))
    return np.array([len(query_words & dropped_words(se.id2title.get(doc_id, ""))) for doc_id in doc_ids.tolist()])

def check_query(query, true_ids, results):
    stems = se.tokenize_stem(query)
    words = se.tokenize(query)
    body_stem = get_postings(stems, se.body_stem_index, ".")
    body_word = get_postings(words, se.body_index, "postings_gcp")
    title = get_postings(stems, se.title_stem_index, ".")
    anchor = get_postings(words, se.anchor_index, ".")
    all_ids = np.unique(np.concatenate([ids for ids, tf, idf in body_stem + body_word + title + anchor]))

    title_scores = np.zeros(len(all_ids))
    for ids, tf, idf in title:
        title_scores[np.searchsorted(all_ids, ids)] += idf
    anchor_scores = np.zeros(len(all_ids))
    for ids, tf, idf in anchor:
        anchor_scores[np.searchsorted(all_ids, ids)] += idf * np.log10(1 + tf)

    for b in B_VALUES:
        stem_scores = body_scores(body_stem, all_ids, b)
        word_scores = body_scores(body_word, all_ids, b)
        for stem, title_w, anchor_w in product(STEM_SHARES, TITLE_WEIGHTS, ANCHOR_WEIGHTS):
            text = stem * stem_scores + (1 - stem) * word_scores + title_w * title_scores + anchor_w * anchor_scores
            best = np.arange(len(text))
            if len(text) > 1000:
                best = np.argpartition(-text, 1000)[:1000]
            ids = all_ids[best]
            dropped = dropped_scores(query, ids)
            for pageview_w, dropped_w in product(PAGEVIEW_WEIGHTS, DROPPED_WEIGHTS):
                total = text[best] + pageview_w * view_scores[ids] + dropped_w * dropped
                top = np.argsort(-total)[:30]
                pred_ids = ids[top].tolist()
                weights = (b, stem, title_w, anchor_w, pageview_w, dropped_w)
                results.setdefault(weights, []).append(results_quality(true_ids, pred_ids))


with open("queries_train.json") as f:
    queries = json.load(f)
train_queries = [q for q in queries if q not in test_queries]

results = {}
for q in train_queries:
    check_query(q, [int(doc_id) for doc_id in queries[q]], results)
    print("done:", q, flush=True)

def quality(weights, positions):
    return sum(results[weights][i] for i in positions) / len(positions)

everything = list(range(len(train_queries)))
print("\ncombinations:", len(results))
print("order:", NAMES)
print("current", CURRENT, round(quality(CURRENT, everything), 3))

print("\nversion 13, only the stem share changes")
for stem in STEM_SHARES:
    weights = (0.25, stem, 0.25, 0.1, 1, 0)
    print(stem, round(quality(weights, everything), 3))

print("\nversion 13, only the dropped words weight changes")
for dropped_w in DROPPED_WEIGHTS:
    weights = (0.25, 1, 0.25, 0.1, 1, dropped_w)
    print(dropped_w, round(quality(weights, everything), 3))
    for i in everything:
        if len(dropped_words(train_queries[i])) > 0:
            print("   ", train_queries[i], results[weights][i])

def cross_validation(options):
    random.seed(0)
    shuffled = everything[:]
    random.shuffle(shuffled)
    scores = []
    for fold in range(4):
        check = shuffled[fold::4]
        choose = [i for i in everything if i not in check]
        best = max(options, key=lambda weights: quality(weights, choose))
        scores.append(quality(best, check))
        print("chosen", best, "->", round(scores[-1], 3))
    print("average:", round(sum(scores) / 4, 3))

groups = {"regular": [w for w in results if w[1] == 1 and w[5] == 0],
          "only stem share": [w for w in results if w[5] == 0],
          "only dropped words": [w for w in results if w[1] == 1],
          "both": list(results)}

for name in groups:
    print("\n-----", name, "-----")
    ranked = sorted(groups[name], key=lambda weights: quality(weights, everything), reverse=True)
    for weights in ranked[:5]:
        print(weights, round(quality(weights, everything), 3))
    cross_validation(groups[name])

print("\nbest quality for every value")
for i in range(len(NAMES)):
    for value in sorted(set(weights[i] for weights in results)):
        best_quality = max(quality(weights, everything) for weights in results if weights[i] == value)
        print(NAMES[i], value, round(best_quality, 3))
