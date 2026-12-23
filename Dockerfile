# Multi-stage build.
#
# Stage 1 resolves dependencies into a self-contained venv; stage 2 copies only that
# venv and the source. The build toolchain, uv and the lock file never reach the
# runtime image, which keeps it small and shrinks the CVE surface.

# ---------------------------------------------------------------- builder
FROM python:3.12-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Build the venv at the path it will RUN from. uv writes absolute shebangs into
# console scripts, so a venv built at /build and copied to /app leaves every entry
# point pointing at /build/.venv/bin/python and the container dies instantly with
# "exec ...: no such file or directory".
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependency layer first: it changes far less often than source, so edits to src/
# do not invalidate a multi-minute dependency install.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev


# ------------------------------------------------------------ model weights
# Baked at build time so a cold container does not download ~90MB on first request
# and so the runtime image needs no network access at all.
FROM builder AS models

ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ENV HF_HOME=/models \
    HF_HUB_DISABLE_TELEMETRY=1
RUN /app/.venv/bin/python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('${EMBEDDING_MODEL}').encode(['warmup'])"


# ---------------------------------------------------------------- runtime
FROM python:3.12-slim-bookworm AS runtime

LABEL org.opencontainers.image.title="semcache-gateway" \
      org.opencontainers.image.description="Semantic caching and cost-aware routing for RAG services" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

# Non-root from the start: a container that never needs root should never have it.
RUN groupadd --system --gid 1001 semcache \
 && useradd --system --uid 1001 --gid semcache --home /app --no-create-home semcache \
 && mkdir -p /app /models \
 && chown -R semcache:semcache /app /models

WORKDIR /app

COPY --from=builder --chown=semcache:semcache /app/.venv /app/.venv
COPY --from=models  --chown=semcache:semcache /models /models
COPY --chown=semcache:semcache src/ /app/src/
COPY --chown=semcache:semcache config/ /app/config/
COPY --chown=semcache:semcache alembic.ini /app/alembic.ini
COPY --chown=semcache:semcache alembic/ /app/alembic/
COPY --chown=semcache:semcache dashboard/dist/ /app/dashboard/dist/

USER semcache

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/healthz',timeout=3).status==200 else 1)"

# One worker per container: scale with replicas, not with in-container forks, so the
# orchestrator can see and schedule each one. The embedding model would otherwise be
# loaded once per fork, multiplying memory.
CMD ["uvicorn", "semcache.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--no-access-log", "--timeout-graceful-shutdown", "20"]
