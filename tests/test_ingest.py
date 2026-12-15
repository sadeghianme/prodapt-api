from __future__ import annotations

import gzip
import json
from pathlib import Path

from app.ingest.ingest import (
    build_document_text,
    iter_products,
    pick_primary_image_url,
    sanitize_metadata,
)


def test_sanitize_metadata_drops_none_and_stringifies_non_scalars() -> None:
    out = sanitize_metadata(
        {"a": None, "b": 1, "c": 2.5, "d": "x", "e": True, "f": [1, 2], "g": {"k": 1}}
    )
    assert "a" not in out
    assert out["b"] == 1 and out["c"] == 2.5 and out["d"] == "x" and out["e"] is True
    assert out["f"] == "[1, 2]"
    assert out["g"] == "{'k': 1}"


def test_build_document_text_includes_all_fields_in_order() -> None:
    text = build_document_text(
        {
            "title": " Beach Dress ",
            "categories": ["Women", "Dresses"],
            "features": ["Light", "Breathable"],
            "description": ["Great for summer."],
        }
    )
    assert text.splitlines() == [
        "Title: Beach Dress",
        "Categories: Women > Dresses",
        "Features: Light Breathable",
        "Description: Great for summer.",
    ]


def test_build_document_text_skips_empty_fields() -> None:
    assert build_document_text({"title": "", "features": [], "description": None}) == ""
    assert build_document_text({"title": "Hat"}) == "Title: Hat"


def test_pick_primary_image_prefers_hi_res_then_large_then_thumb() -> None:
    assert (
        pick_primary_image_url(
            {"images": [{"hi_res": "H", "large": "L", "thumb": "T"}]}
        )
        == "H"
    )
    assert pick_primary_image_url({"images": [{"hi_res": None, "large": "L"}]}) == "L"
    assert pick_primary_image_url({"images": [{"thumb": ["T1", "T2"]}]}) == "T1"


def test_pick_primary_image_handles_missing_or_bad_data() -> None:
    assert pick_primary_image_url({}) is None
    assert pick_primary_image_url({"images": []}) is None
    assert pick_primary_image_url({"images": ["not-a-dict", {"large": "  "}]}) is None


def test_iter_products_reads_jsonl_and_gz(tmp_path: Path) -> None:
    rows = [{"parent_asin": "A1"}, {"parent_asin": "A2"}]
    payload = "\n".join(json.dumps(r) for r in rows) + "\n\n"

    plain = tmp_path / "p.jsonl"
    plain.write_text(payload, encoding="utf-8")
    gz = tmp_path / "p.jsonl.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as f:
        f.write(payload)

    assert list(iter_products(plain)) == rows
    assert list(iter_products(gz)) == rows
