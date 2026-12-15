"""Tiny relevance check: keyword baseline vs semantic vs semantic+LLM rerank.

A result counts as relevant if its title/preview contains any expected term.
This is a coarse heuristic, not a labelled benchmark. Needs OpenAI key + ingested data.

Usage: uv run python -m exploration.eval_queries
"""

from __future__ import annotations

import chromadb

from app.services.recommend import CHROMA_PATH, COLLECTION_NAME, recommend

K = 5
# natural-language query -> terms that indicate a relevant product
CASES: dict[str, list[str]] = {
    "I need an outfit to go to the beach this summer": [
        "beach",
        "swim",
        "bikini",
        "cover",
        "sandal",
        "sun",
        "summer",
    ],
    "warm jacket for winter hiking": [
        "jacket",
        "coat",
        "parka",
        "fleece",
        "ski",
        "snow",
        "winter",
    ],
    "something to wear to a wedding as a guest": [
        "wedding",
        "dress",
        "formal",
        "gown",
        "suit",
        "tie",
    ],
    "comfortable shoes for standing all day at work": [
        "shoe",
        "sneaker",
        "clog",
        "boot",
        "slip",
        "nurse",
        "work",
    ],
    "gift for a runner": [
        "running",
        "run",
        "athletic",
        "sport",
        "marathon",
        "sock",
        "shorts",
    ],
}


def hit(item: dict, terms: list[str]) -> bool:
    text = f"{item.get('title') or ''} {item.get('preview') or ''}".lower()
    return any(t in text for t in terms)


def keyword_baseline(query: str, docs: list[dict]) -> list[dict]:
    """Classic keyword search: rank by number of query words found in the title."""
    words = {w for w in query.lower().split() if len(w) > 3}
    scored = [(sum(w in (d["title"] or "").lower() for w in words), d) for d in docs]
    return [d for s, d in sorted(scored, key=lambda x: -x[0]) if s > 0][:K]


def main() -> None:
    col = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(COLLECTION_NAME)
    got = col.get(include=["metadatas", "documents"])
    docs = [
        {"title": (m or {}).get("title"), "preview": (d or "")[:200]}
        for m, d in zip(got["metadatas"] or [], got["documents"] or [])
    ]
    print(f"corpus size: {len(docs)}\n")

    totals = {"keyword": 0, "semantic": 0, "semantic+llm": 0}
    for q, terms in CASES.items():
        runs = {
            "keyword": keyword_baseline(q, docs),
            "semantic": recommend(q, K, use_llm=False),
            "semantic+llm": recommend(q, K, use_llm=True),
        }
        print(f"Q: {q}")
        for name, res in runs.items():
            h = sum(hit(r, terms) for r in res)
            totals[name] += h
            top = (res[0]["title"] or "")[:60] if res else "-"
            print(f"  {name:13s} {h}/{K} relevant   top: {top}")
        print()

    n = len(CASES) * K
    print("precision@%d overall:" % K)
    for name, h in totals.items():
        print(f"  {name:13s} {h / n:.0%}")


if __name__ == "__main__":
    main()
