"""Unit tests for the hashing-trick embedder and the embedder factory.

No network, no weights, no infrastructure. The similarity-ordering test below is the
one that matters: if it fails, the semantic cache has no vector space worth caching in.
"""

from __future__ import annotations

import math
import subprocess
import sys
import unicodedata

import pytest

from semcache.config import EmbeddingSettings, Settings
from semcache.embeddings import Embedder, HashEmbedder, SentenceTransformerEmbedder
from semcache.embeddings.factory import build_embedder
from semcache.errors import ConfigError
from semcache.types import Vector

REFUND = "what is a refund policy"
REFUND_PARAPHRASE = "what's the refund policy"
PASSWORD = "how do I reset my password"

DIMENSION_CASES = [64, 128, 256, 384]


def cosine(left: Vector, right: Vector) -> float:
    """Plain dot product: both inputs are expected to be L2-normalized already."""
    return sum(a * b for a, b in zip(left, right, strict=True))


def l2_norm(vector: Vector) -> float:
    return math.sqrt(sum(value * value for value in vector))


# --------------------------------------------------------------------------- shape
@pytest.mark.parametrize("dimensions", DIMENSION_CASES)
async def test_vector_has_configured_dimension(dimensions: int) -> None:
    embedder = HashEmbedder(dimensions=dimensions)
    assert len(await embedder.embed_one(REFUND)) == dimensions


@pytest.mark.parametrize("dimensions", DIMENSION_CASES)
async def test_vectors_are_unit_norm(dimensions: int) -> None:
    embedder = HashEmbedder(dimensions=dimensions)
    for text in (REFUND, PASSWORD, "a", "0123456789 " * 40):
        assert l2_norm(await embedder.embed_one(text)) == pytest.approx(1.0, abs=1e-9)


async def test_normalize_false_leaves_raw_magnitudes() -> None:
    raw = await HashEmbedder(dimensions=128, normalize=False).embed_one(REFUND)
    assert l2_norm(raw) > 1.0


def test_rejects_non_positive_dimensions() -> None:
    with pytest.raises(ValueError, match="dimensions must be positive"):
        HashEmbedder(dimensions=0)


def test_satisfies_the_embedder_protocol() -> None:
    assert isinstance(HashEmbedder(dimensions=64), Embedder)


# --------------------------------------------------------------------- determinism
def test_identical_across_instances() -> None:
    first = HashEmbedder(dimensions=256).embed_sync(REFUND)
    second = HashEmbedder(dimensions=256).embed_sync(REFUND)
    assert first == second


def test_identical_across_processes_with_different_hash_seeds() -> None:
    """The guarantee that in-process tests cannot catch.

    Python salts ``hash()`` of str per process, so an implementation that regressed to
    ``hash()`` would pass every other test here and then silently return different
    vectors in each uvicorn worker — entries written by one worker would never be found
    by another. Two subprocesses, two hash seeds, byte-identical output.
    """
    script = (
        "from semcache.embeddings import HashEmbedder;"
        "print(HashEmbedder(dimensions=256).embed_sync('what is a refund policy'))"
    )
    outputs = [
        subprocess.run(  # noqa: S603 - fixed argv, no shell, no user input
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"},
        ).stdout
        for seed in ("0", "123456")
    ]
    assert outputs[0] == outputs[1]
    assert outputs[0].strip()


# ----------------------------------------------------------------------- similarity
@pytest.mark.parametrize("dimensions", DIMENSION_CASES)
def test_paraphrase_scores_far_above_unrelated(dimensions: int) -> None:
    """The property the whole semantic cache rests on.

    A reworded question must land near the original and nowhere near an unrelated one.
    The margin is asserted with real headroom, not merely ``>``, so that a regression
    into near-noise fails loudly instead of passing by a rounding error.
    """
    embedder = HashEmbedder(dimensions=dimensions)
    near = cosine(embedder.embed_sync(REFUND), embedder.embed_sync(REFUND_PARAPHRASE))
    far = cosine(embedder.embed_sync(REFUND), embedder.embed_sync(PASSWORD))

    assert near > 0.70, f"paraphrase similarity collapsed to {near:.4f}"
    assert far < 0.25, f"unrelated questions scored {far:.4f}"
    assert near - far > 0.45, f"margin collapsed to {near - far:.4f}"


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("refund", "refunds"),
        ("cancel my subscription", "cancel my subscriptions"),
        ("shipping", "shipping."),
        ("Business Hours", "business hours"),
    ],
)
def test_morphological_and_casing_variants_stay_close(left: str, right: str) -> None:
    """Punctuation and casing are free; plurals cost some similarity but not the hit.

    A bare one-word pair ("refund"/"refunds") is the floor at ~0.63, because a single
    token carries no surrounding context to share. Asserted against an unrelated
    control in the same breath, so the bar means something rather than being a number
    picked to pass.
    """
    embedder = HashEmbedder(dimensions=256)
    variant = cosine(embedder.embed_sync(left), embedder.embed_sync(right))
    control = cosine(embedder.embed_sync(left), embedder.embed_sync("quarterly tax filing"))

    assert variant > 0.60, f"{left!r} vs {right!r} scored {variant:.4f}"
    assert variant - control > 0.50


def test_self_similarity_is_one() -> None:
    embedder = HashEmbedder(dimensions=256)
    assert cosine(embedder.embed_sync(REFUND), embedder.embed_sync(REFUND)) == pytest.approx(1.0)


# ---------------------------------------------------------------------- odd inputs
@pytest.mark.parametrize("text", ["", "   ", "\t\n  ", "!!! ... ---"])
async def test_featureless_input_returns_a_zero_vector(text: str) -> None:
    """Zero, not a crash and not noise: it scores 0.0 against everything."""
    vector = await HashEmbedder(dimensions=64).embed_one(text)
    assert len(vector) == 64
    assert l2_norm(vector) == 0.0


def test_unicode_composed_and_decomposed_forms_match() -> None:
    """NFKC first, so the same word typed two ways is one cache entry, not two."""
    embedder = HashEmbedder(dimensions=256)
    composed = unicodedata.normalize("NFC", "café refund")
    decomposed = unicodedata.normalize("NFD", "café refund")
    assert composed != decomposed
    assert embedder.embed_sync(composed) == embedder.embed_sync(decomposed)


@pytest.mark.parametrize(
    "text", ["日本語の払い戻しについて", "Ελληνικά", "ملف تعريف الارتباط", "🎉 emoji only"]
)
def test_non_latin_input_produces_a_usable_vector(text: str) -> None:
    vector = HashEmbedder(dimensions=256).embed_sync(text)
    assert l2_norm(vector) == pytest.approx(1.0, abs=1e-9)


def test_long_input_stays_finite_and_normalized() -> None:
    embedder = HashEmbedder(dimensions=256)
    vector = embedder.embed_sync("refund policy details " * 2_000)
    assert all(math.isfinite(value) for value in vector)
    assert l2_norm(vector) == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------- batch + api
async def test_embed_preserves_order_and_length() -> None:
    embedder = HashEmbedder(dimensions=128)
    texts = [REFUND, PASSWORD, REFUND_PARAPHRASE]
    vectors = await embedder.embed(texts)
    assert len(vectors) == len(texts)
    for text, vector in zip(texts, vectors, strict=True):
        assert vector == embedder.embed_sync(text)


async def test_embed_empty_batch_returns_empty_list() -> None:
    assert await HashEmbedder(dimensions=64).embed([]) == []


async def test_warmup_and_aclose_are_safe_noops() -> None:
    embedder = HashEmbedder(dimensions=64)
    await embedder.warmup()
    await embedder.aclose()
    assert len(await embedder.embed_one(REFUND)) == 64


# ------------------------------------------------------------------------- factory
def _settings(**overrides: object) -> Settings:
    return Settings(embedding=EmbeddingSettings(**overrides))  # type: ignore[arg-type]


def test_factory_builds_the_hash_backend() -> None:
    embedder = build_embedder(_settings(backend="hash", dimensions=128, normalize=False))
    assert isinstance(embedder, HashEmbedder)
    assert embedder.dimensions == 128
    assert embedder.normalize is False


def test_factory_builds_the_transformer_backend_without_loading_weights() -> None:
    embedder = build_embedder(_settings(backend="sentence_transformers", dimensions=384))
    assert isinstance(embedder, SentenceTransformerEmbedder)
    assert embedder.is_ready is False


def test_factory_rejects_an_unknown_backend() -> None:
    settings = _settings(backend="hash")
    object.__setattr__(settings.embedding, "backend", "word2vec")

    with pytest.raises(ConfigError) as caught:
        build_embedder(settings)
    assert caught.value.details["backend"] == "word2vec"
