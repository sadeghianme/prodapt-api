from __future__ import annotations

from typing import Any, Dict, List, Optional

import chromadb

from app.core.env import load_env
from app.services.rerank import rerank_with_llm

CHROMA_PATH = "./data/chroma"
COLLECTION_NAME = "products"
# A 5-star average from one review is not a signal, so the rating filter
# also requires a minimum number of reviews.
MIN_REVIEWS_FOR_RATING = 10


def build_filter(
    min_rating: Optional[float] = None, max_price: Optional[float] = None
) -> Optional[Dict[str, Any]]:
    """Chroma metadata filter. Products missing a filtered field are excluded."""
    conditions: List[Dict[str, Any]] = []
    if min_rating is not None:
        conditions.append({"average_rating": {"$gte": min_rating}})
        conditions.append({"rating_number": {"$gte": MIN_REVIEWS_FOR_RATING}})
    if max_price is not None:
        conditions.append({"price": {"$lte": max_price}})
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def recommend(
    query: str,
    k: int = 10,
    use_llm: bool = False,
    min_rating: Optional[float] = None,
    max_price: Optional[float] = None,
) -> List[Dict[str, Any]]:
    load_env()

    q = query.strip()
    if not q:
        return []

    if k <= 0:
        return []

    where = build_filter(min_rating, max_price)
    print(f"Query: {q} - k: {k} - use_llm: {use_llm} - filter: {where}")

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    col = client.get_collection(COLLECTION_NAME)

    prefetch_n = max(k * 3, 20)

    res = col.query(
        query_texts=[q],
        n_results=prefetch_n,
        where=where,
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
