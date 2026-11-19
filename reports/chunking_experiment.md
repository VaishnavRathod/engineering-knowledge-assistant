# Chunking experiment

Corpus: 7 documents, cleaned text. Model tokenizer: all-MiniLM-L6-v2.

| setting (max/overlap) | chunks | median tokens | tiny <30 tok | starts mid-sentence | ends cleanly | overhead (x) |
|---|---|---|---|---|---|---|
| 100/20 | 7965 | 91 | 3.0% | 45.6% | 38.4% | 1.10 |
| 200/40 | 4228 | 186 | 1.3% | 37.6% | 43.5% | 1.14 |
| 250/50 | 3476 | 233 | 1.6% | 35.7% | 45.2% | 1.13 |

## My observations

- (write what you noticed here)


## Round 2: chunker v2 (sentence snapping + junk-page removal)

| variant | chunks | median tokens | tiny <30 tok | starts mid-sentence | ends cleanly | overhead (x) | junk pages dropped |
|---|---|---|---|---|---|---|---|
| v1  200/40 plain | 4228 | 186 | 1.3% | 37.6% | 43.5% | 1.14 | 0 |
| v2  200/40 snap+junk | 4317 | 176 | 0.8% | 33.6% | 69.7% | 1.13 | 24 |
| v2  250/50 snap+junk | 3516 | 218 | 0.9% | 27.8% | 72.6% | 1.12 | 24 |

Finding: page-10 chunks start at the page top for every size, so the lead-in sentence is on page 9. Chunk size cannot fix it; test neighbor expansion or cross-page overlap on Day 3.
