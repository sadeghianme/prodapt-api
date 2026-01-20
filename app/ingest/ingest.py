from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional

from chromadb.utils import embedding_functions
from tqdm import tqdm

from app.core.chroma import get_chroma_client
from app.core.env import load_env

COLLECTION_NAME = "products"
EMBEDDING_MODEL = "text-embedding-3-small"


def sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            continue
        # Chroma metadata must be scalar: bool/int/float/str
        if isinstance(v, (bool, int, float, str)):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean


def _open_text(path: Path) -> Iterator[str]:
    """Open .jsonl or .jsonl.gz as text lines."""
    if path.suffix == ".gz":
        f = gzip.open(path, "rt", encoding="utf-8")
    else:
        f = path.open("rt", encoding="utf-8")

    with f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def iter_products(path: Path) -> Iterable[Dict[str, Any]]:
    for line in _open_text(path):
        yield json.loads(line)


def _join_list(value: Any, sep: str = " ") -> str:
    if isinstance(value, list):
        return sep.join(str(x).strip() for x in value if str(x).strip())
    return str(value).strip() if value else ""


def build_document_text(item: Dict[str, Any]) -> str:
    """Build the text we embed (human-meaningful fields only)."""
    title = (item.get("title") or "").strip()
    features = _join_list(item.get("features"))
    description = _join_list(item.get("description"))
    categories = _join_list(item.get("categories"), sep=" > ")

    parts: list[str] = []
    if title:
        parts.append(f"Title: {title}")
    if categories:
        parts.append(f"Categories: {categories}")
    if features:
        parts.append(f"Features: {features}")
    if description:
        parts.append(f"Description: {description}")

    return "\n".join(parts)


def pick_primary_image_url(item: Dict[str, Any]) -> Optional[str]:
    images = item.get("images")
    if not isinstance(images, list) or not images:
        return None

    for img in images:
        if not isinstance(img, dict):
            continue

        # Prefer MAIN image first if present
        # We'll just scan all anyway
        for key in ("hi_res", "large", "thumb"):
            val = img.get(key)

            # dataset: val is usually a string
            if isinstance(val, str):
                url = val.strip()
                if url:
                    return url

            # some datasets: val can be list
            if isinstance(val, list) and val:
                url = str(val[0]).strip()
                if url:
                    return url

    return None


def ingest_dataset(
    dataset_path: Path, batch_size: int = 128, limit: Optional[int] = None
) -> None:
    load_env()

    client = get_chroma_client()

    embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
        model_name=EMBEDDING_MODEL,
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[Dict[str, Any]] = []

    seen = 0
    for item in tqdm(iter_products(dataset_path), desc="Ingesting"):
        pid = item.get("parent_asin")
        if not isinstance(pid, str) or not pid.strip():
            continue

        doc_text = build_document_text(item)
        if not doc_text:
            continue

        meta_raw: Dict[str, Any] = {
            "title": (item.get("title") or "").strip(),
            "price": item.get("price"),
            "average_rating": item.get("average_rating"),
            "rating_number": item.get("rating_number"),
            "store": item.get("store"),
            "main_category": item.get("main_category"),
            "image_url": pick_primary_image_url(item),
        }
        meta = sanitize_metadata(meta_raw)

        ids.append(pid)
        documents.append(doc_text)
        metadatas.append(meta)

        if len(ids) >= batch_size:
            # upsert makes reruns safe (no duplicate id crashes)
            collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
            ids.clear()
            documents.clear()
            metadatas.clear()

        seen += 1
        if limit is not None and seen >= limit:
            break

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest Amazon Fashion JSONL(.gz) into Chroma"
    )
    parser.add_argument(
        "path", type=str, help="Path to meta_Amazon_Fashion.jsonl or .jsonl.gz"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0, help="0 = no limit")
    args = parser.parse_args()

    ingest_dataset(
        Path(args.path),
        batch_size=args.batch_size,
        limit=None if args.limit == 0 else args.limit,
    )


if __name__ == "__main__":
    main()
