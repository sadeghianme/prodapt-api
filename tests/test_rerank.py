from __future__ import annotations

import json
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

from app.services import rerank as rr

CANDIDATES: List[Dict[str, Any]] = [
    {"id": "A", "title": "Hat", "price": 5, "average_rating": 4.0, "preview": "hat"},
    {
        "id": "B",
        "title": "Dress",
        "price": 9,
        "average_rating": 4.5,
        "preview": "dress",
    },
    {
        "id": "C",
        "title": "Shoes",
        "price": 7,
        "average_rating": 3.9,
        "preview": "shoes",
    },
]


def _client_returning(content: str) -> MagicMock:
    client = MagicMock()
    client.chat.completions.create.return_value.choices = [
        MagicMock(message=MagicMock(content=content))
    ]
    return client


def test_empty_candidates_short_circuits() -> None:
    with patch.object(rr, "get_openai_client") as g:
        assert rr.rerank_with_llm("q", [], 3) == []
        g.assert_not_called()


def test_rerank_orders_by_llm_adds_reason_and_ignores_unknown_ids() -> None:
    content = json.dumps(
        {
            "results": [
                {"id": "C", "reason": "r-c"},
                {"id": "ZZZ", "reason": "hallucinated"},
                {"id": "A", "reason": "r-a"},
            ]
        }
    )
    client = _client_returning(content)
    with patch.object(rr, "get_openai_client", return_value=client):
        out = rr.rerank_with_llm("beach", CANDIDATES, 5)

    # LLM picks first, unknown id dropped, remaining slots filled in vector order
    assert [r["id"] for r in out] == ["C", "A", "B"]
    assert "reason" not in out[2]
    assert out[0]["reason"] == "r-c" and out[0]["title"] == "Shoes"

    sent = client.chat.completions.create.call_args.kwargs
    assert sent["response_format"] == {"type": "json_object"}
    user = json.loads(sent["messages"][1]["content"])
    assert user["query"] == "beach" and len(user["candidates"]) == 3


def test_rerank_respects_k() -> None:
    content = json.dumps({"results": [{"id": i, "reason": "x"} for i in "ABC"]})
    with patch.object(rr, "get_openai_client", return_value=_client_returning(content)):
        assert len(rr.rerank_with_llm("q", CANDIDATES, 2)) == 2


def test_rerank_falls_back_to_vector_order_on_empty_llm_output() -> None:
    with patch.object(rr, "get_openai_client", return_value=_client_returning("{}")):
        out = rr.rerank_with_llm("q", CANDIDATES, 2)
    assert [r["id"] for r in out] == ["A", "B"]


def test_rerank_bounds_llm_work_but_still_returns_k() -> None:
    many: List[Dict[str, Any]] = [{"id": f"P{i}"} for i in range(72)]
    content = json.dumps(
        {"results": [{"id": f"P{i}", "reason": "x"} for i in range(15)]}
    )
    client = _client_returning(content)
    with patch.object(rr, "get_openai_client", return_value=client):
        out = rr.rerank_with_llm("q", many, 24)

    sent = json.loads(
        client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    )
    assert len(sent["candidates"]) == 20 and sent["k"] == 10
    assert len(out) == 24 and len({r["id"] for r in out}) == 24
    assert sum("reason" in r for r in out) == 10
