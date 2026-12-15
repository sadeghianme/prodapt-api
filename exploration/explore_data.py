"""Quick data profile of the Amazon Fashion dataset (no API calls).

Usage: uv run python -m exploration.explore_data ../meta_Amazon_Fashion.jsonl --limit 50000
"""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from pathlib import Path

from app.ingest.ingest import build_document_text, iter_products

FIELDS = [
    "title",
    "features",
    "description",
    "categories",
    "price",
    "average_rating",
    "store",
    "images",
    "details",
    "bought_together",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--limit", type=int, default=50000)
    a = ap.parse_args()

    n = 0
    present: Counter[str] = Counter()
    lens: list[int] = []
    prices: list[float] = []
    cats: Counter[str] = Counter()
    empty_docs = 0
    for item in iter_products(Path(a.path)):
        n += 1
        for f in FIELDS:
            if item.get(f) not in (None, "", [], {}):
                present[f] += 1
        doc = build_document_text(item)
        if not doc:
            empty_docs += 1
        lens.append(len(doc))
        p = item.get("price")
        if isinstance(p, (int, float)):
            prices.append(float(p))
        c = item.get("categories") or []
        if c:
            cats[str(c[0])] += 1
        if n >= a.limit:
            break

    print(f"rows profiled: {n}")
    print("\nfield completeness:")
    for f in FIELDS:
        print(f"  {f:16s} {present[f] / n:6.1%}")
    print(f"\nrows with empty embedding text: {empty_docs}")
    print(
        f"embedding text chars: median={statistics.median(lens):.0f} "
        f"p95={sorted(lens)[int(0.95 * n)]} max={max(lens)}"
    )
    if prices:
        q = statistics.quantiles(prices, n=10)
        print(
            f"price: n={len(prices)} median=${statistics.median(prices):.2f} "
            f"p10=${q[0]:.2f} p90=${q[-1]:.2f}"
        )
    print("\ntop first-level categories:", cats.most_common(5))


if __name__ == "__main__":
    main()
