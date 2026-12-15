from __future__ import annotations

import os

import pytest

from app.core import env


def test_load_env_normalizes_either_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "load_dotenv", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("CHROMA_OPENAI_API_KEY", "sk-test")
    env.load_env()
    assert os.environ["OPENAI_API_KEY"] == "sk-test"


def test_load_env_raises_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "load_dotenv", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CHROMA_OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        env.load_env()
