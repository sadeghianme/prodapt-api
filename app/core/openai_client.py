from __future__ import annotations

import os

from openai import OpenAI

from app.core.env import load_env


def get_openai_client() -> OpenAI:
    load_env()
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("CHROMA_OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY (or CHROMA_OPENAI_API_KEY)")
    return OpenAI(api_key=api_key)
