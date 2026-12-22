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

.PHONY: help dev lint fmt type test test-all cov check clean
