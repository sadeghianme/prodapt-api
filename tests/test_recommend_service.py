from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

from app.services import recommend as rec


def _fake_collection(n: int = 5) -> MagicMock:
    col = MagicMock()
    col.query.return_value = {
        "ids": [[f"P{i}" for i in range(n)]],
        "metadatas": [[{"title": f"Item {i}", "price": 10.0 + i} for i in range(n)]],
        "documents": [[f"Title: Item {i}" + "x" * 300 for i in range(n)]],
        "distances": [[0.1 * i for i in range(n)]],
    }
    return col


def _patched(col: MagicMock):
    client = MagicMock()
    client.get_collection.return_value = col
    return (
        patch.object(rec, "load_env"),
        patch.object(rec.chromadb, "PersistentClient", return_value=client),
    )


def test_blank_query_and_bad_k_return_empty_without_touching_chroma() -> None:
    with (
        patch.object(rec, "load_env"),
        patch.object(rec.chromadb, "PersistentClient") as pc,
    ):
        assert rec.recommend("   ", 5) == []
        assert rec.recommend("dress", 0) == []
        pc.assert_not_called()


def test_semantic_only_maps_fields_truncates_preview_and_limits_k() -> None:
    col = _fake_collection(5)
    p1, p2 = _patched(col)
    with p1, p2:
        out = rec.recommend("beach", k=2, use_llm=False)

    assert [r["id"] for r in out] == ["P0", "P1"]
    assert out[0]["title"] == "Item 0"
    assert out[1]["price"] == 11.0
    assert len(out[0]["preview"]) == 200
    assert "reason" not in out[0]
    # prefetch is max(k*3, 20)
    assert col.query.call_args.kwargs["n_results"] == 20


def test_empty_chroma_result_returns_empty() -> None:
    col = MagicMock()
    col.query.return_value = {
        "ids": [[]],
        "metadatas": [[]],
        "documents": [[]],
        "distances": [[]],
    }
    p1, p2 = _patched(col)
    with p1, p2:
        assert rec.recommend("beach", 3) == []


def test_llm_rerank_result_is_returned() -> None:
    reranked: List[Dict[str, Any]] = [{"id": "P3", "reason": "because"}]
    p1, p2 = _patched(_fake_collection(5))
    with p1, p2, patch.object(rec, "rerank_with_llm", return_value=reranked) as rr:
        out = rec.recommend("beach", k=1, use_llm=True)
    assert out == reranked
    assert rr.call_args.args[0] == "beach"
    assert len(rr.call_args.args[1]) == 5 and rr.call_args.args[2] == 1


def test_llm_failure_falls_back_to_semantic_results() -> None:
    p1, p2 = _patched(_fake_collection(5))
    with p1, p2, patch.object(rec, "rerank_with_llm", side_effect=RuntimeError("boom")):
        out = rec.recommend("beach", k=3, use_llm=True)
    assert [r["id"] for r in out] == ["P0", "P1", "P2"]
