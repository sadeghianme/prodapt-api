from __future__ import annotations

from typing import Any, Dict, List

import chromadb

from app.services.recommend import CHROMA_PATH, COLLECTION_NAME


def list_products(page: int = 1, page_size: int = 12) -> Dict[str, Any]:
    """Browse the catalog without an embedding call (no OpenAI cost)."""
    col = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(COLLECTION_NAME)
    total = col.count()
    res = col.get(
        limit=page_size,
        offset=(page - 1) * page_size,
        include=["metadatas", "documents"],
    )
    items: List[Dict[str, Any]] = []
    for pid, meta, doc in zip(
        res.get("ids") or [], res.get("metadatas") or [], res.get("documents") or []
    ):
        meta = meta or {}
        items.append(
            {
                "id": pid,
                "title": meta.get("title"),
                "price": meta.get("price"),
                "average_rating": meta.get("average_rating"),
                "rating_number": meta.get("rating_number"),
                "store": meta.get("store"),
                "main_category": meta.get("main_category"),
                "image_url": meta.get("image_url"),
                "preview": (doc or "")[:200],
            }
        )
    return {"items": items, "total": total, "page": page, "page_size": page_size}
