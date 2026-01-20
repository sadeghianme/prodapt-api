.PHONY: help build up down logs sh dev-up dev-down ingest ingest-2k test check smoke

help:
	@echo "Docker:"
	@echo "  make build        - build docker image"
	@echo "  make up           - start api (prod-ish)"
	@echo "  make dev-up       - start api with reload"
	@echo "  make down         - stop containers"
	@echo "  make logs         - follow logs"
	@echo "  make sh           - shell into api container"
	@echo ""
	@echo "Ingest:"
	@echo "  make ingest-2k    - ingest 2000 rows"
	@echo "  make ingest       - ingest full dataset"
	@echo ""
	@echo "Test:"
	@echo "  make test         - test api recommend"
	@echo "  make check        - format, check and test app"
	@echo "  make smoke        - test health"

build:
	docker compose build --no-cache

up:
	docker compose up -d --build

dev-up:
	docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build

down:
	docker compose down

dev-down:
	docker compose -f docker-compose.yml -f docker-compose.dev.yml down

logs:
	docker compose logs -f --tail=200

sh:
	docker compose exec api /bin/bash || docker compose exec api /bin/sh

ingest-2k:
	docker compose exec api python -m app.ingest.ingest data/meta_Amazon_Fashion.jsonl --limit 2000

ingest:
	docker compose exec api python -m app.ingest.ingest data/meta_Amazon_Fashion.jsonl

test:
	uv run pytest -q -ra

check:
	uv run ruff format .
	uv run ruff check .
	uv run mypy app
	uv run pytest -q

smoke:
	uv run pytest -q tests/test_smoke.py