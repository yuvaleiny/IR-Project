# IR Project - Wikipedia search engine

Our final project in Information Retrieval (BGU, winter 2026-2027).

Team: Mika Ben Shabat, Yuval Einy, Reef Kedar

We built a search engine over all of English Wikipedia (6,348,910 articles). It's a Flask server that runs on a GCP machine, and the indexes are copied from the bucket to the machine's disk.

## What's in the repo

- `search_frontend.py` - the engine itself (loads the indexes and answers queries)
- `inverted_index_gcp.py` - the inverted index code we got from the staff
- `build_indexes_gcp_fixed.ipynb` - builds the title, anchor and stemmed indexes + doc lengths (Spark on Dataproc)
- `data_prep.ipynb` - makes the PageRank and page views files
- `evaluation.ipynb` - where we measured every version (quality + time) and wrote what we decided
- `tune_weights.py` - tries a lot of weight combinations on the train queries, with 4-fold cross validation. We kept changing the lists at the top between experiments, this is the last version
- `run_frontend_in_gcp.sh` - commands to create the machine and run the server
- `startup_script_gcp.sh` - installs what the machine needs
- `queries_train.json` - the 30 train queries from the staff
- `index_files.txt` - list of all the files in our bucket and their sizes

## The endpoints

- `/search` - our best version (explained below), up to 100 results
- `/search_body` - tf-idf + cosine similarity on the body, up to 100 results
- `/search_title` - how many different query words are in the title, all results
- `/search_anchor` - same but for anchor text, all results
- `/get_pagerank` - PageRank for a list of ids (POST)
- `/get_pageview` - page views from August 2021 for a list of ids (POST)

Only `/search` uses stemming, the other ones use the staff tokenizer like the instructions say.

## How /search works

1. Tokenize the query with the staff tokenizer and remove stopwords
2. Body: BM25 with k1=1.5 and b=0.25. Half the score comes from the stemmed index and half from the normal one
3. Title: idf of each query word that's in the title (using the stemmed title index), times 0.25
4. Anchor: idf * log(1 + tf) for each query word in links to the article, times 0.1
5. The top 1000 articles also get log(1 + page views)
6. Return the 100 with the highest score

We tried PageRank too but it didn't help, so its weight is 0.

The posting lists are read with numpy so a query takes less than a second. We don't cache results and don't call any outside service.

## Index files

Everything is in the bucket `gs://ir207434226`:

- `postings_gcp` - body without stemming (from assignment 3)
- `postings_body_stem` - body with stemming
- `postings_title`, `postings_title_stem` - titles, without and with stemming
- `postings_anchor` - anchor text
- `titles`, `doc_stats` - titles, doc lengths and norms
- `pagerank`, `pageviews`

## How to run it

The commands are in `run_frontend_in_gcp.sh`. Don't run it as one script! Run it part by part, because the last part deletes the machine.

Basically: create the machine, copy `search_frontend.py` and `inverted_index_gcp.py` to it, copy the index files from the bucket, and start the server. It takes about 2 minutes to load.

Then try: `http://SERVER_IP:8080/search?query=Mount+Everest`

## Results

Quality = harmonic mean of P@5 and F1@30. We used 24 of the train queries to pick versions and weights, and kept 6 aside as a test set.

| Version | Quality (24 train queries) |
|---|---|
| 1. cosine on the body | 0.157 |
| 2. BM25 on the body | 0.305 |
| 3. + title | 0.391 |
| 4. + anchor | 0.429 |
| 5. numpy (faster, same quality) | 0.429 |
| 7. + page views | 0.442 |
| 8. + stemming | 0.455 |
| 9. tuned weights | 0.572 |
| 13. tuned BM25 + page views weight | 0.618 |
| 15. stem + original word together | 0.627 |

The missing versions are experiments that didn't make it in, they're explained in `evaluation.ipynb`.

On the 6 test queries the final version got 0.584 (version 1 got 0.170). Average time over all 30 queries was 0.55 sec including the network.
