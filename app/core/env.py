from __future__ import annotations

import os
from dotenv import load_dotenv


def load_env() -> None:
    load_dotenv()

    # Normalize keys so both are always available
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("CHROMA_OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Missing API key. Set CHROMA_OPENAI_API_KEY or OPENAI_API_KEY in your environment or .env"
        )

    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["CHROMA_OPENAI_API_KEY"] = api_key
