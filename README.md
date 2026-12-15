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
4. **Retrieval**: At query time, the service performs a k-nearest neighbor (kNN) semantic search.
5. **Reranking**: (Optional) LLM re-ranking selects the best items from the candidate pool and generates concise matching justifications.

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