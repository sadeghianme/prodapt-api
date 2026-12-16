from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.services import followup


def fake_client(content: str):
    message = SimpleNamespace(content=content)
    resp = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    completions = SimpleNamespace(create=lambda **_: resp)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def test_no_history_keeps_query_and_skips_llm(monkeypatch):
    def boom():
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(followup, "get_openai_client", boom)
    assert followup.build_search_query("red dress", []) == "red dress"


def test_history_is_rewritten_by_llm(monkeypatch):
    client = fake_client('{"query": "black summer dress"}')
    monkeypatch.setattr(followup, "get_openai_client", lambda: client)
    result = followup.build_search_query("in black", ["summer dress"])
    assert result == "black summer dress"


def test_llm_failure_falls_back_to_concatenation(monkeypatch):
    def boom():
        raise RuntimeError("no key")

    monkeypatch.setattr(followup, "get_openai_client", boom)
    result = followup.build_search_query("in black", ["summer dress"])
    assert result == "summer dress in black"


def test_endpoint_searches_the_rewritten_query(monkeypatch):
    seen = {}

    def fake_recommend(query, k, use_llm=False):
        seen["query"] = query
        return []

    monkeypatch.setattr(routes, "build_search_query", lambda q, h: "black dress")
    monkeypatch.setattr(routes, "recommend", fake_recommend)

    res = TestClient(app).post(
        "/recommend", json={"query": "in black", "history": ["dress"]}
    )
    assert res.status_code == 200
    assert seen["query"] == "black dress"
    assert res.json()["search_query"] == "black dress"
