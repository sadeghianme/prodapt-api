from __future__ import annotations

import json
from typing import List

from app.core.openai_client import get_openai_client

SYSTEM_PROMPT = (
    "You turn a shopping conversation into one standalone product search query. "
    "Combine the latest message with the earlier messages it refers to. "
    "If the latest message starts a new topic, ignore the earlier ones. "
    'Return STRICT JSON only: {"query": "..."}'
)


def build_search_query(query: str, history: List[str]) -> str:
    """
    history: earlier user messages, oldest first.
    Returns a query that makes sense on its own, so a follow-up such as
    "in black" keeps the context of what was asked before.
    """
    previous = [h.strip() for h in history if h.strip()]
    if not previous:
        return query

    try:
        resp = get_openai_client().chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            timeout=8,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"earlier_messages": previous, "latest_message": query},
                        ensure_ascii=False,
                    ),
                },
            ],
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        rewritten = str(data.get("query") or "").strip()
        if rewritten:
            return rewritten
    except Exception as exc:
        print(f"Follow-up rewrite failed: {exc!r}")

    # Fallback: keep the recent context by simple concatenation
    return " ".join([*previous[-2:], query])
