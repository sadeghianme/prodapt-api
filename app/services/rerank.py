from __future__ import annotations

import json
from typing import Any, Dict, List

from app.core.openai_client import get_openai_client

# LLM latency grows with the number of reasons it writes, so bound both sides.
MAX_LLM_CANDIDATES = 20
MAX_LLM_PICKS = 10


def rerank_with_llm(
    query: str, candidates: List[Dict[str, Any]], k: int
) -> List[Dict[str, Any]]:
    """
    candidates: list of {"id","title","price","average_rating","preview",...}
    Returns: top-k results. The LLM orders and explains the best MAX_LLM_PICKS;
    any remaining slots are filled with the other candidates in vector order.
    """
    if not candidates:
        return []

    # Keep prompt small: only send minimal fields
    compact = [
        {
            "id": c["id"],
            "title": c.get("title"),
            "price": c.get("price"),
            "rating": c.get("average_rating"),
            "text": (c.get("preview") or "")[:200],
        }
        for c in candidates[:MAX_LLM_CANDIDATES]
    ]
    picks = min(k, MAX_LLM_PICKS)

    system = (
        "You are a ranking assistant for fashion product recommendations. "
        "Given a user query and candidate products, select the best matches. "
        "Return STRICT JSON only."
    )

    user = {
        "query": query,
        "k": picks,
        "candidates": compact,
        "output_format": {
            "results": [
                {
                    "id": "string",
                    "reason": "1 short sentence explaining why it matches the query",
                }
            ]
        },
    }

    client = get_openai_client()

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ],
        response_format={"type": "json_object"},
    )

    data = json.loads(resp.choices[0].message.content or "{}")
    ordered = data.get("results", [])

    by_id = {c["id"]: c for c in candidates}
    out: List[Dict[str, Any]] = []
    used: set[str] = set()
    for item in ordered:
        pid = item.get("id")
        if pid in by_id and pid not in used and len(out) < picks:
            merged = dict(by_id[pid])
            merged["reason"] = item.get("reason")
            out.append(merged)
            used.add(pid)

    rest = [c for c in candidates if c["id"] not in used]
    return out + rest[: max(0, k - len(out))]
