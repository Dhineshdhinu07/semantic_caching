# semcache-gateway

Semantic caching and cost-aware model routing for RAG services.

A gateway that sits between a RAG application and the LLM provider. It answers as many
requests as possible without calling a model at all, routes the rest to the cheapest model
that can still answer correctly, and reports cost and latency per request on a dashboard.

> Status: under construction. See `docs/BUILD_GUIDE.md` for the full build walkthrough.

## Quick start

```bash
make dev     # create venv, install deps, install pre-commit hooks
make check   # lint + strict types + unit tests
```
