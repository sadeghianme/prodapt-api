# Semantic Recommendation Microservice (Amazon Fashion)

A FastAPI microservice that enables human-like product search for fashion items using semantic vector search (embeddings + Chroma). Optionally, results are re-ranked by an LLM and returned with natural language explanations ("why this matches").

## Architecture
![Architecture diagram](docs/architecture.jpg)

## Live demo

- App: https://prodapt.mehdisadeghian.com (Search tab + Documents tab with diagrams)
- API docs: https://prodapt.mehdisadeghian.com/docs
- UI repo: https://github.com/sadeghianme/prodapt-ui

The hosted instance serves 10,000 products. `GET /products?page=1&page_size=12` browses the catalog without any LLM/embedding call.

## Quickstart (2k rows)
- Create a `data` directory in the project root.
- Download `meta_Amazon_Fashion.jsonl.gz`, extract it, and move the extracted file to `root/data/`.

```shell
cp .env.example .env  # or create .env manually
uv run python -m app.ingest.ingest data/meta_Amazon_Fashion.jsonl --limit 2000
uv run uvicorn app.main:app --reload

curl -s -X POST http://127.0.0.1:8000/recommend -H "Content-Type: application/json" \
  -d '{"query":"outfit for beach summer","k":5,"use_llm":true}' | python -m json.tool
```

**Flow**
1. **Offline Ingestion**: Read the Amazon Fashion JSONL dataset.
2. **Text Synthesis**: Each product is converted to a rich text document (title, categories, features, description).
3. **Vectorization**: Documents are embedded using OpenAI embeddings and stored in a persistent **Chroma** vector store.
4. **Follow-ups**: (Only when `history` is sent) `gpt-4o-mini` rewrites the earlier queries and the new one into one standalone query, so "in black" keeps its context.
5. **Retrieval**: At query time, the service performs a k-nearest neighbor (kNN) semantic search.
6. **Reranking**: (Optional) LLM re-ranking reads the top 20 candidates, orders the best 10 and writes a one-line reason for each.

---

## Tech Stack
* **Framework**: Python 3.12, FastAPI
* **Vector Database**: Chroma (Persistent)
* **Embeddings**: OpenAI `text-embedding-3-small`
* **Dependency Management**: `uv`
* **DevOps**: Docker, Docker Compose, Makefile

---

## Requirements
* Python 3.12+
* OpenAI API key

Create a `.env` file in the root directory:

```bash
CHROMA_OPENAI_API_KEY=your_key_here
```

---

## Setup & Installation

### 1. Local Development

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Setup virtual environment and sync dependencies
uv venv
uv sync

# Run linting/typing checks
make check
```

### 2. Ingest Data
Place your `meta_Amazon_Fashion.jsonl` in the `data/` directory.

```bash
# Example ingestion (limited to 2,000 items for speed; the hosted demo uses --limit 10000)
uv run python -m app.ingest.ingest data/meta_Amazon_Fashion.jsonl --limit 2000
```

### 3. Run the API

```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

* Access Swagger UI at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## API Usage

### Health Check

```bash
curl -i http://127.0.0.1:8000/health
```

### Recommend (Semantic Only)

```bash
curl -s -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"query":"outfit for beach summer","k":5,"use_llm":false}' | python -m json.tool
```

### Recommend (Semantic + LLM Rerank + Explanations)

```bash
curl -s -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"query":"outfit for beach summer","k":5,"use_llm":true}' | python -m json.tool
```

Sample output for `{"query":"outfit for beach summer","k":3,"use_llm":true}` (trimmed):

```json
{
  "results": [
    {
      "id": "B0734GYWGK",
      "title": "Summer Womens Cover up Beach Wear Swimwear Bikini Lace Floral Long Beach Dress Style 3",
      "average_rating": 5.0,
      "distance": 0.439,
      "reason": "This cover-up dress is perfect for beach wear with its floral design and lightweight fabric."
    },
    {
      "id": "B07TGH6YC7",
      "title": "Harewom Women Summer Bikini Coverup Dress for Beach Vocation (Colorful Pom Navy Blue)",
      "average_rating": 5.0,
      "distance": 0.482,
      "reason": "This colorful bikini cover-up dress is ideal for beach vacations, adding a fun touch to summer outfits."
    },
    {
      "id": "B07RJHDDBG",
      "title": "Summer Cold Shoulder Tunic Dresses Ladies Colorblock Round Neck Short Sleeve Flowy Slim Boho Maxi Dress ...",
      "average_rating": 5.0,
      "distance": 0.540,
      "reason": "This cold shoulder tunic dress is stylish and comfortable, making it a great choice for a beach day."
    }
  ]
}
```

`distance` is a vector distance, not a percentage: lower means more similar.

### Follow-up Question

`history` holds up to 5 earlier queries, oldest first. They are rewritten together
with `query` into one standalone search, returned as `search_query`.

```bash
curl -s -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"query":"in black","history":["outfit for beach summer"],"k":5}' | python -m json.tool
```

Here `search_query` comes back as `"black outfit for beach summer"`.

### Filters

Optional `min_rating` (0-5, also requires 10+ reviews) and `max_price` (USD) are applied as a Chroma metadata `where` filter before the vector search ranks results. Every product has a rating; only about 11% have a price, so `max_price` searches a much smaller set.

```bash
curl -s -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"query":"outfit for beach summer","k":5,"min_rating":4,"max_price":30}' | python -m json.tool
```

---

## Docker Support

Build and run the entire stack in a containerized environment:

```bash
docker compose up -d --build
```

###  Makefile Helpers

For convenience and repeatability, common workflows are wrapped in a Makefile.

Key commands:
- `make build` – build the Docker image
- `make up` / `make down` – start or stop the API service
- `make dev-up` – start the API with live reload (development)
- `make ingest-2k` – ingest a small subset of the dataset (2k rows)
- `make ingest` – ingest the full dataset
---

## Design Decisions & Trade-offs

* **Chroma Persistent Store**: Selected for simple local persistence, allowing the vector store to survive service restarts without requiring a heavy external database.
* **Embeddings-First Retrieval**: Ensures high-speed candidate generation.
* **Optional LLM Reranking**: Balances quality vs. cost. The system prefetches  candidates from Chroma before passing the most relevant ones to the LLM.
* **Data Integrity**: Chroma requires metadata values to be scalar; the ingestion pipeline drops None values and stringifies non-scalars.
* **One vector per product, no chunking**: Product texts are short (median ~121 characters, p95 ~1,064), so each fits one embedding and a match maps directly to one product.
* **What is embedded vs stored**: Title, features and description are embedded because they carry meaning. Price, rating, store and image are stored as metadata for display. `categories` and `bought_together` are empty in this dataset; `details` (brand, material, size) is not used yet.
* **`text-embedding-3-small` + `gpt-4o-mini`**: Cheap and fast enough for a prototype; quality was checked on sample queries rather than a large labelled set.
* **LLM re-rank is opt-in**: It adds a few seconds and one LLM call per search. It reads only the top 20 candidates and explains up to 10, which keeps latency bounded. On 5 sample queries it did not raise precision@5 over plain semantic search (both 96%), so its main value today is the explanations. If it fails, plain kNN results are returned.
* **Follow-ups by query rewriting**: The API stays stateless; the client sends up to 5 earlier queries and an LLM rewrites them into one standalone query. This costs one extra call, only when history is present; if it fails, the recent queries are joined.
* **Local Chroma vs a managed vector DB**: No extra service to run and the data ships inside the Docker image. The cost is a single instance and no built-in keyword (BM25) ranking.

### Known limitations and next steps

* No keyword/BM25 search: exact brands, sizes or model codes can be missed. Next: BM25 plus reciprocal rank fusion, kept only if a labelled query set shows a gain.
* Filters are explicit controls only: "under $30" typed in the query is not extracted yet (next: LLM extraction into the same `where` filter). Color, size and brand are under 5% populated as fields, so they would need enrichment from titles at ingestion first.
* `details` not embedded: adding brand and material is the cheapest quality win.
* Evaluation is small (5 queries, heuristic labels); a larger labelled set is needed before tuning `k` or prompts.
* Production hardening: rate limiting and auth on `/recommend`, logging when the LLM falls back, a shared Chroma client, and a product database behind the vector store.

---

## Testing

```bash
uv run pytest -q            # unit + API tests (OpenAI/Chroma mocked, no key needed)
uv run pytest -q -m live    # live tests: real OpenAI + ingested data/chroma
make check                  # ruff, mypy, pytest
```

## Exploration & Findings

See [docs/EXPLORATION.md](docs/EXPLORATION.md) for the data profile, a keyword vs semantic vs LLM-rerank comparison, limitations and next steps. Scripts:

```bash
uv run python -m exploration.explore_data ../meta_Amazon_Fashion.jsonl --limit 50000
uv run python -m exploration.eval_queries   # needs API key + ingested data
```

## Running with the UI

The API allows CORS from `localhost`/`127.0.0.1` ports 3000, 5173 and 4101. Example on a custom port:

```bash
uv run uvicorn app.main:app --port 9000
# in semantic-ecom-ui:
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:9000 npx next dev -p 4101
```

---

## Data Management (Resetting the Store)

To completely reset the vector database and start ingestion from scratch, delete the local persistence folder:

```bash
rm -rf data/chroma/
```

---

**Author:** Mehdi Sadeghian