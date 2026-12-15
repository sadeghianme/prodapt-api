# Exploration, Findings & Next Steps

Scripts live in [`exploration/`](../exploration). Both run locally; saved outputs sit beside them.

## 1. Data profile (`exploration/explore_data.py`)

First 50,000 rows of `meta_Amazon_Fashion.jsonl` (output: `exploration/explore_data_output.txt`):

| Field | Populated | Implication |
|---|---|---|
| title | 100% | Always available; the strongest embedding signal |
| features | 55.5% | Bullet points; used when present |
| description | 8.8% | Mostly empty, so embedding text is short (median ~121 chars) |
| price | 9.8% | Too sparse to rely on for price filtering |
| average_rating | 100% | Usable for ranking or filtering |
| categories | **0%** | Empty in this dataset, so `Categories:` never reaches the embedding text |
| bought_together | **0%** | No bundle data, so "complete the outfit" can't come from this field |
| details | 99.7% | Brand/material/size dict: unused, a good next enrichment |

Takeaway: documents are short and title-driven, so embedding quality depends mostly on titles and features.

## 2. Retrieval comparison (`exploration/eval_queries.py`)

5 natural-language queries over the 10,000 products ingested, top-5 each (output: `exploration/eval_queries_output.txt`). A result is "relevant" if its title/preview contains any hand-picked expected term.

| Strategy | Precision@5 |
|---|---|
| Keyword (title word match) | 80% |
| Semantic (embeddings) | 96% |
| Semantic + LLM rerank | 96% |

- The clearest semantic win is an intent query: **"gift for a runner"** gets 0/5 from keyword search (earrings, from fuzzy word hits) and 4/5 from semantic search.
- On queries that share vocabulary with titles, keyword search scores the same on this metric, but its top hits are often worse (e.g. a baby faux-fur coat for "warm jacket for winter hiking"). The heuristic is too generous to show that.
- LLM rerank did not change precision on this heuristic. Its value is the per-item **reason** and the ordering, neither of which the metric captures. It costs ~4-5 s extra latency.

**Caveats:** 5 queries, term-match relevance, no human labels. This is a sanity check, not a benchmark.

## 3. Limitations

- Corpus is a 10k-product subset of the dataset (cost/time); results are limited to it.
- No structured filters: "under $30" or "4 stars and up" only influence the embedding, not the result set. Price is missing for ~90% of products anyway.
- `details` (brand, material), images and videos are not used.
- LLM rerank sees only 200 chars of product text per candidate and adds an OpenAI call per request.
- Chroma is local and file-based: fine for a prototype, not horizontally scalable.
- Each search makes an OpenAI embedding call, so query latency and cost depend on that API.

## 4. Next steps

1. **Query understanding:** have the LLM extract filters (max price, min rating, gender, category) from the query, apply them as Chroma `where` clauses, then embed the remainder.
2. **Hybrid retrieval:** combine BM25 keyword score with vector score to catch exact brand/model terms.
3. **Enrich documents:** add `details` (brand, material, color) to the embedded text.
4. **Real evaluation:** build a small labelled query set and track precision/NDCG across embedding models and prompt variants.
5. **Scale:** ingest the full dataset into a managed vector store (pgvector, Pinecone, etc.), add a query-embedding cache.
6. **Outfit-style queries:** decompose "outfit for the beach" into several item searches (top, bottom, shoes, accessories) and return a bundle.
