from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_ok_includes_request_id_header() -> None:
    rid = "mehdi-test-123"
    r = client.get("/health", headers={"X-Request-ID": rid})
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
    assert r.headers.get("x-request-id") == rid


def test_recommend_semantic_only_returns_results() -> None:
    mocked_results: List[Dict[str, Any]] = [
        {
            "id": "B00TEST123",
            "title": "Summer Beach Dress",
            "price": 29.99,
            "average_rating": 4.5,
            "rating_number": 321,
            "store": "FashionBrand",
            "main_category": "AMAZON FASHION",
            "image_url": "https://example.com/image.jpg",
            "distance": 0.23,
            "preview": "Title: Summer Beach Dress\nCategories: Women > Dresses",
            "reason": None,
        }
    ]

    # IMPORTANT: patch the symbol where it's USED (in app.api.routes), not where it's defined.
    with patch("app.api.routes.recommend", return_value=mocked_results) as mock_fn:
        payload = {"query": "outfit for beach summer", "k": 5, "use_llm": False}
        r = client.post("/recommend", json=payload)

    assert r.status_code == 200
    body = r.json()
    assert "results" in body
    assert isinstance(body["results"], list)
    assert body["results"][0]["id"] == "B00TEST123"
    assert body["results"][0]["title"] == "Summer Beach Dress"

    mock_fn.assert_called_once_with(
        "outfit for beach summer", 5, use_llm=False, min_rating=None, max_price=None
    )


def test_recommend_with_llm_flag_is_forwarded() -> None:
    mocked_results: List[Dict[str, Any]] = [
        {
            "id": "B00TEST456",
            "title": "Straw Sun Hat",
            "distance": 0.31,
            "reason": "Good for sun protection.",
        }
    ]

    with patch("app.api.routes.recommend", return_value=mocked_results) as mock_fn:
        payload = {"query": "beach sun protection", "k": 3, "use_llm": True}
        r = client.post("/recommend", json=payload)

    assert r.status_code == 200
    assert r.json()["results"][0]["reason"] == "Good for sun protection."
    mock_fn.assert_called_once_with(
        "beach sun protection", 3, use_llm=True, min_rating=None, max_price=None
    )


def test_recommend_validation_rejects_empty_query() -> None:
    r = client.post("/recommend", json={"query": "", "k": 5, "use_llm": False})
    assert r.status_code == 422


def test_recommend_validation_rejects_k_out_of_range() -> None:
    r = client.post("/recommend", json={"query": "test", "k": 999, "use_llm": False})
    assert r.status_code == 422
