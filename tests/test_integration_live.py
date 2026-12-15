"""Live tests against the real Chroma store + OpenAI. Run with: pytest -m live"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from app.main import app

load_dotenv()
HAS_KEY = bool(os.getenv("OPENAI_API_KEY") or os.getenv("CHROMA_OPENAI_API_KEY"))
HAS_STORE = Path("data/chroma/chroma.sqlite3").exists()

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not (HAS_KEY and HAS_STORE), reason="needs API key and ingested data/chroma"
    ),
]

client = TestClient(app)


def test_live_semantic_search_finds_beach_items() -> None:
    r = client.post("/recommend", json={"query": "outfit for beach summer", "k": 5})
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 5
    dists = [x["distance"] for x in results]
    assert dists == sorted(dists)
    assert any(
        w in (x["title"] or "").lower()
        for x in results
        for w in ("beach", "swim", "bikini", "summer")
    )


def test_live_llm_rerank_adds_reasons() -> None:
    r = client.post(
        "/recommend",
        json={"query": "warm jacket for winter hiking", "k": 3, "use_llm": True},
    )
    assert r.status_code == 200
    results = r.json()["results"]
    assert results and all(x["reason"] for x in results)
