from __future__ import annotations

from typing import Any

import chromadb

CHROMA_PATH = "./data/chroma"


def get_chroma_client() -> Any:
    # PersistentClient automatically persists to disk.
    return chromadb.PersistentClient(path=CHROMA_PATH)
