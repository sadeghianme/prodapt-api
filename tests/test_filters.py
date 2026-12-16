from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.services.recommend import MIN_REVIEWS_FOR_RATING, build_filter


def test_no_filters_means_no_where_clause():
    assert build_filter() is None


def test_price_only():
    assert build_filter(max_price=50) == {"price": {"$lte": 50}}


def test_rating_also_requires_enough_reviews():
    assert build_filter(min_rating=4) == {
        "$and": [
            {"average_rating": {"$gte": 4}},
            {"rating_number": {"$gte": MIN_REVIEWS_FOR_RATING}},
        ]
    }


def test_rating_and_price_combined():
    where = build_filter(min_rating=4, max_price=50)
    assert where is not None
    assert {"price": {"$lte": 50}} in where["$and"]
    assert len(where["$and"]) == 3


def test_endpoint_forwards_filters(monkeypatch):
    seen = {}

    def fake_recommend(query, k, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(routes, "recommend", fake_recommend)
    res = TestClient(app).post(
        "/recommend", json={"query": "dress", "min_rating": 4, "max_price": 50}
    )
    assert res.status_code == 200
    assert seen["min_rating"] == 4
    assert seen["max_price"] == 50


def test_endpoint_rejects_bad_filter_values():
    client = TestClient(app)
    assert (
        client.post("/recommend", json={"query": "x", "min_rating": 6}).status_code
        == 422
    )
    assert (
        client.post("/recommend", json={"query": "x", "max_price": 0}).status_code
        == 422
    )
