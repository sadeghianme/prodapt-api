from __future__ import annotations

from typing import Any, Dict, List

import chromadb

from app.core.env import load_env
from app.services.rerank import rerank_with_llm

CHROMA_PATH = "./data/chroma"
COLLECTION_NAME = "products"


def recommend(query: str, k: int = 10, use_llm: bool = False) -> List[Dict[str, Any]]:
    load_env()

    q = query.strip()
    if not q:
        return []

    if k <= 0:
        return []

    print(f"Query: {q} - k: {k} - use_llm: {use_llm}")

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    col = client.get_collection(COLLECTION_NAME)

    prefetch_n = max(k * 3, 20)

    res = col.query(
        query_texts=[q],
        n_results=prefetch_n,
        include=["metadatas", "documents", "distances"],
    )

    ids = (res.get("ids") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    out: List[Dict[str, Any]] = []
    for pid, meta, doc, dist in zip(ids, metas, docs, dists):
        meta = meta or {}
        out.append(
            {
                "id": pid,
                "title": meta.get("title"),
                "price": meta.get("price"),
                "average_rating": meta.get("average_rating"),
                "rating_number": meta.get("rating_number"),
                "store": meta.get("store"),
                "main_category": meta.get("main_category"),
                "image_url": meta.get("image_url"),
                "distance": dist,
                "preview": (doc or "")[:200],
            }
        )

    if not out:
        return []

    if use_llm:
        try:
            return rerank_with_llm(q, out, k)
        except Exception:
            # Fallback to semantic results (never fail the endpoint)
            return out[:k]

    return out[:k]
