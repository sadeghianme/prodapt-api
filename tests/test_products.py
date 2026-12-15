from __future__ import annotations

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.services import browse

client = TestClient(app)


def _col() -> MagicMock:
    col = MagicMock()
    col.count.return_value = 25
    col.get.return_value = {
        "ids": ["A", "B"],
        "metadatas": [{"title": "Hat", "price": 5.0}, None],
        "documents": ["Title: Hat", "x" * 300],
    }
    return col


def test_list_products_pages_with_offset_and_maps_fields() -> None:
    col = _col()
    client_mock = MagicMock()
    client_mock.get_collection.return_value = col
    with patch.object(browse.chromadb, "PersistentClient", return_value=client_mock):
        out = browse.list_products(page=3, page_size=12)
    assert col.get.call_args.kwargs["limit"] == 12
    assert col.get.call_args.kwargs["offset"] == 24
    assert out["total"] == 25 and out["page"] == 3
    assert out["items"][0]["title"] == "Hat"
    assert out["items"][1]["title"] is None
    assert len(out["items"][1]["preview"]) == 200


def test_products_endpoint_returns_page() -> None:
    payload = {
        "items": [{"id": "A", "title": "Hat"}],
        "total": 1,
        "page": 1,
        "page_size": 12,
    }
    with patch("app.api.routes.list_products", return_value=payload) as m:
        r = client.get("/products?page=1&page_size=12")
    assert r.status_code == 200
    assert r.json()["items"][0]["id"] == "A" and r.json()["total"] == 1
    m.assert_called_once_with(1, 12)


def test_products_endpoint_validates_params() -> None:
    assert client.get("/products?page=0").status_code == 422
    assert client.get("/products?page_size=999").status_code == 422
