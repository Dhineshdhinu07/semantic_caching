"""Unit tests for the sentence-transformers embedder.

Every test here runs against a fake model: no weights on disk, no download, no network.
What is actually under test is the wrapper's concurrency behaviour — lazy loading,
load-once, off-the-loop execution, clean shutdown — because that is where this class
can hurt the service, not the arithmetic inside torch.

The single real-model test at the bottom is marked ``integration`` and is skipped by
the default unit run.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from semcache.config import EmbeddingSettings
from semcache.embeddings import Embedder, SentenceTransformerEmbedder
from semcache.embeddings import sentence_transformer as st_module
from semcache.errors import ConfigError, EmbeddingError

EncodeCall = tuple[list[str], dict[str, Any]]


class FakeModel:
    """Stands in for ``SentenceTransformer``. Records calls, returns fixed arrays."""

    def __init__(self, recorder: FakeFactory) -> None:
        self._recorder = recorder

    def encode(self, sentences: list[str], **kwargs: Any) -> Any:
        self._recorder.encode_calls.append((list(sentences), dict(kwargs)))
        if self._recorder.encode_delay_s:
            # Blocking on purpose: this is what a real encode does to the thread it
            # runs on, and the point of the wrapper is that it is never the loop's.
            time.sleep(self._recorder.encode_delay_s)
        if self._recorder.encode_error is not None:
            raise self._recorder.encode_error
        rows = len(sentences) if self._recorder.rows is None else self._recorder.rows
        return np.full((rows, self._recorder.dimensions), 0.5, dtype=np.float32)


class FakeFactory:
    """Callable stand-in for the ``SentenceTransformer`` class itself."""

    def __init__(self) -> None:
        self.dimensions = 384
        self.encode_delay_s = 0.0
        self.encode_error: Exception | None = None
        self.build_error: Exception | None = None
        self.rows: int | None = None
        self.imports = 0
        self.builds: list[tuple[str, dict[str, Any]]] = []
        self.encode_calls: list[EncodeCall] = []

    def __call__(self, model_name: str, **options: Any) -> FakeModel:
        self.builds.append((model_name, dict(options)))
        if self.build_error is not None:
            raise self.build_error
        return FakeModel(self)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeFactory:
    """Patch the lazy-import seam so no real model class is ever touched."""
    factory = FakeFactory()

    def _import() -> st_module.ModelFactory:
        factory.imports += 1
        return factory

    monkeypatch.setattr(st_module, "_import_sentence_transformer", _import)
    return factory


@pytest.fixture
def embedding_settings() -> EmbeddingSettings:
    return EmbeddingSettings(
        backend="sentence_transformers",
        model_name="fake/test-model",
        dimensions=384,
        batch_size=7,
        max_workers=2,
        device="cpu",
        normalize=True,
    )


@pytest.fixture
async def embedder(
    fake: FakeFactory, embedding_settings: EmbeddingSettings
) -> AsyncIterator[SentenceTransformerEmbedder]:
    instance = SentenceTransformerEmbedder(embedding_settings)
    yield instance
    await instance.aclose()


# ------------------------------------------------------------------- lazy loading
async def test_constructor_touches_no_weights(
    fake: FakeFactory, embedding_settings: EmbeddingSettings
) -> None:
    """Importing torch or reading weights in ``__init__`` would stall app startup."""
    instance = SentenceTransformerEmbedder(embedding_settings)
    try:
        assert fake.imports == 0
        assert fake.builds == []
        assert instance.is_ready is False
        assert instance.name == "sentence_transformers:fake/test-model"
        assert instance.dimensions == 384
    finally:
        await instance.aclose()


async def test_thread_pool_respects_max_workers(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    """The pool is the concurrency bound on CPU work; unbounded threads thrash."""
    fake.encode_delay_s = 0.02
    await asyncio.gather(*(embedder.embed_one(f"q{index}") for index in range(12)))

    assert embedder.is_ready is True
    assert len(embedder._executor._threads) <= 2


async def test_model_is_built_exactly_once(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    await embedder.embed(["one"])
    await embedder.embed(["two"])
    assert len(fake.builds) == 1


async def test_empty_batch_does_not_load_weights(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    assert await embedder.embed([]) == []
    assert fake.builds == []
    assert embedder.is_ready is False


# ------------------------------------------------------------------ off-the-loop
async def test_encode_does_not_block_the_event_loop(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    """A concurrent task must keep making progress while an encode is in flight.

    If ``encode`` were awaited inline, the ticker would not advance at all and every
    other request on this worker would stall for the duration of the encode.
    """
    await embedder.warmup()
    fake.encode_delay_s = 0.25

    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    try:
        started = time.perf_counter()
        await embedder.embed(["slow"])
        elapsed = time.perf_counter() - started
    finally:
        task.cancel()

    assert elapsed >= 0.25, "the fake encode did not actually run"
    # ~25 ticks are expected; the floor is loose because CI machines are busy.
    assert ticks >= 8, f"event loop was starved: only {ticks} ticks during a 0.25s encode"


async def test_concurrent_embeds_share_one_load(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    """Ten cold requests at once must not build ten models."""
    fake.encode_delay_s = 0.02
    await asyncio.gather(*(embedder.embed_one(f"q{index}") for index in range(10)))
    assert len(fake.builds) == 1


# ---------------------------------------------------------------------- warmup
async def test_warmup_loads_weights_and_runs_a_throwaway_encode(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    await embedder.warmup()
    assert len(fake.builds) == 1
    assert len(fake.encode_calls) == 1
    assert embedder.is_ready is True


async def test_warmup_is_idempotent_under_concurrency(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    """Startup hooks and health checks can race; weights must still load once."""
    fake.encode_delay_s = 0.05
    await asyncio.gather(*(embedder.warmup() for _ in range(10)))

    assert len(fake.builds) == 1
    assert len(fake.encode_calls) == 1


async def test_warmup_then_embed_does_not_reload(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    await embedder.warmup()
    await embedder.embed(["real question"])
    assert len(fake.builds) == 1
    assert len(fake.encode_calls) == 2


# ------------------------------------------------------------------- dimensions
async def test_dimension_mismatch_raises_config_error(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    """A silent width mismatch corrupts every vector in the index, so fail at load."""
    fake.dimensions = 768

    with pytest.raises(ConfigError) as caught:
        await embedder.warmup()

    assert caught.value.details["model_dimensions"] == 768
    assert caught.value.details["configured_dimensions"] == 384
    assert "768" in caught.value.message
    assert "384" in caught.value.message


async def test_dimension_mismatch_is_not_swallowed_as_embedding_error(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    fake.dimensions = 16
    with pytest.raises(ConfigError):
        await embedder.embed(["anything"])


# -------------------------------------------------------------- pass-through args
@pytest.mark.parametrize("normalize", [True, False])
async def test_encode_receives_the_configured_knobs(
    fake: FakeFactory, embedding_settings: EmbeddingSettings, normalize: bool
) -> None:
    settings = embedding_settings.model_copy(update={"normalize": normalize})
    instance = SentenceTransformerEmbedder(settings)
    try:
        await instance.embed(["a", "b", "c"])
    finally:
        await instance.aclose()

    texts, kwargs = fake.encode_calls[-1]
    assert texts == ["a", "b", "c"]
    assert kwargs["batch_size"] == 7
    assert kwargs["normalize_embeddings"] is normalize
    assert kwargs["convert_to_numpy"] is True
    # A progress bar in a server process writes junk to stderr on every request.
    assert kwargs["show_progress_bar"] is False


async def test_device_and_cache_dir_reach_the_model(
    fake: FakeFactory, embedding_settings: EmbeddingSettings, tmp_path: Path
) -> None:
    settings = embedding_settings.model_copy(update={"device": "cpu", "cache_dir": tmp_path})
    instance = SentenceTransformerEmbedder(settings)
    try:
        await instance.warmup()
    finally:
        await instance.aclose()

    model_name, options = fake.builds[0]
    assert model_name == "fake/test-model"
    assert options["device"] == "cpu"
    assert options["cache_folder"] == str(tmp_path)


async def test_device_auto_is_left_to_the_library(
    fake: FakeFactory, embedding_settings: EmbeddingSettings
) -> None:
    """ "auto" is our word, not sentence-transformers': passing it through would crash."""
    settings = embedding_settings.model_copy(update={"device": "auto"})
    instance = SentenceTransformerEmbedder(settings)
    try:
        await instance.warmup()
    finally:
        await instance.aclose()

    _, options = fake.builds[0]
    assert "device" not in options
    assert "cache_folder" not in options


# ---------------------------------------------------------------------- outputs
async def test_vectors_are_plain_floats_not_numpy(
    embedder: SentenceTransformerEmbedder,
) -> None:
    """numpy must stop at this boundary or it leaks into Redis and JSON encoding."""
    vectors = await embedder.embed(["one", "two"])

    assert len(vectors) == 2
    assert all(len(vector) == 384 for vector in vectors)
    assert all(type(value) is float for value in vectors[0])


async def test_embed_one_returns_a_single_vector(
    embedder: SentenceTransformerEmbedder,
) -> None:
    vector = await embedder.embed_one("just one")
    assert len(vector) == 384
    assert isinstance(vector[0], float)


async def test_row_count_mismatch_raises_embedding_error(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    """Misaligned rows would attach each answer to another query's vector."""
    await embedder.warmup()
    fake.rows = 1

    with pytest.raises(EmbeddingError, match="returned 1 vectors for 3 inputs"):
        await embedder.embed(["a", "b", "c"])


# ----------------------------------------------------------------------- failures
async def test_encode_failure_is_wrapped(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    await embedder.warmup()
    fake.encode_error = RuntimeError("CUDA out of memory")

    with pytest.raises(EmbeddingError) as caught:
        await embedder.embed(["boom"])
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert caught.value.details["model"] == "fake/test-model"


async def test_load_failure_is_wrapped(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    fake.build_error = OSError("no such file: model.safetensors")

    with pytest.raises(EmbeddingError, match="failed to load embedding model"):
        await embedder.warmup()
    assert embedder.is_ready is False


async def test_load_failure_does_not_poison_a_later_retry(
    fake: FakeFactory, embedder: SentenceTransformerEmbedder
) -> None:
    """A transient disk or download failure must not wedge the embedder forever."""
    fake.build_error = OSError("transient")
    with pytest.raises(EmbeddingError):
        await embedder.warmup()

    fake.build_error = None
    await embedder.warmup()
    assert embedder.is_ready is True


# ---------------------------------------------------------------------- shutdown
async def test_aclose_shuts_down_the_thread_pool(
    embedder: SentenceTransformerEmbedder,
) -> None:
    await embedder.warmup()
    executor = embedder._executor

    await embedder.aclose()

    assert embedder.is_ready is False
    with pytest.raises(RuntimeError, match="cannot schedule new futures after shutdown"):
        executor.submit(int)


async def test_use_after_close_fails_loudly(embedder: SentenceTransformerEmbedder) -> None:
    await embedder.warmup()
    await embedder.aclose()

    with pytest.raises(EmbeddingError, match="closed"):
        await embedder.embed(["anything"])


async def test_aclose_is_idempotent(embedder: SentenceTransformerEmbedder) -> None:
    await embedder.aclose()
    await embedder.aclose()


def test_satisfies_the_embedder_protocol(
    fake: FakeFactory, embedding_settings: EmbeddingSettings
) -> None:
    assert isinstance(SentenceTransformerEmbedder(embedding_settings), Embedder)


# -------------------------------------------------------------------- integration
@pytest.mark.integration
async def test_real_model_puts_synonyms_closer_than_unrelated_words() -> None:
    """The claim the fake cannot make: this vector space is actually semantic.

    Downloads all-MiniLM-L6-v2 on first run. Skipped by the default unit suite.
    """
    settings = EmbeddingSettings(
        backend="sentence_transformers",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        dimensions=384,
        device="cpu",
        max_workers=1,
    )
    instance = SentenceTransformerEmbedder(settings)
    try:
        car, automobile, banana = await instance.embed(["car", "automobile", "banana"])
    finally:
        await instance.aclose()

    def cosine(left: list[float], right: list[float]) -> float:
        return sum(a * b for a, b in zip(left, right, strict=True))

    synonym = cosine(car, automobile)
    unrelated = cosine(car, banana)

    assert synonym > unrelated + 0.20, f"synonym={synonym:.4f} unrelated={unrelated:.4f}"
    assert synonym > 0.60
