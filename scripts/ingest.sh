#!/usr/bin/env bash
set -euo pipefail

DATA_PATH="${1:-data/meta_Amazon_Fashion.jsonl}"

uv run python -m app.ingest.ingest "$DATA_PATH"
