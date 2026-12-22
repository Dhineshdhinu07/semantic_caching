.DEFAULT_GOAL := help
SHELL := /bin/bash

## help: list available targets
help:
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/## //' | awk -F: '{printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

## dev: create the virtualenv and install everything
dev:
	uv sync --all-extras
	uv run pre-commit install

## lint: ruff check + format check
lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

## fmt: autofix and format
fmt:
	uv run ruff check --fix src tests
	uv run ruff format src tests

## type: strict mypy
type:
	uv run mypy

## test: unit tests only (no infra required)
test:
	uv run pytest tests/unit -m "not integration and not eval"

## up: start redis + postgres and create the test database
up:
	docker compose up -d redis postgres
	@until docker compose exec -T postgres pg_isready -U semcache -d semcache >/dev/null 2>&1; do sleep 1; done
	@$(MAKE) --no-print-directory db-test-create
	@echo "redis + postgres ready"

## down: stop the stack (keeps volumes)
down:
	docker compose down

## db-test-create: create semcache_test, which the integration suite requires
db-test-create:
	@docker compose exec -T postgres psql -U semcache -d semcache -v ON_ERROR_STOP=1 -tAc \
		"SELECT 1 FROM pg_database WHERE datname='semcache_test'" | grep -q 1 \
		|| docker compose exec -T postgres createdb -U semcache semcache_test
	@echo "semcache_test ready"

## migrate: apply database migrations
migrate:
	uv run alembic upgrade head

## test-all: unit + integration (needs: make up)
test-all:
	uv run pytest -m "not eval"

## cov: unit tests with coverage report
cov:
	uv run pytest tests/unit --cov --cov-report=term-missing

## check: everything CI runs
check: lint type test

## clean: remove caches and build artifacts
clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml dist build
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

.PHONY: help dev up down db-test-create migrate lint fmt type test test-all cov check clean
