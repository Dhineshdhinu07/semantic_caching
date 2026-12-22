"""Dependency-free embedder built on the signed hashing trick.

This exists so the gateway has a real, *structurally meaningful* vector space with no
model weights, no download and no network: unit tests, CI and the offline demo all run
against it. It is deliberately not a stub returning noise — the semantic cache is only
testable if near-duplicate questions actually land near each other.

Quality is obviously below a transformer: it is lexical, not semantic ("car" and
"automobile" share nothing here). What it does capture is rewording and morphology,
which is the bulk of real cache traffic, at microseconds instead of milliseconds.

Measured on a 20-question support corpus at 384 dimensions: paraphrase pairs score
0.75 mean / 0.47 min, unrelated pairs 0.08 mean / 0.40 max. Note the ceiling —
paraphrases top out around 0.75, so ``cache.similarity_threshold`` (default 0.92, tuned
for the transformer backend) must be lowered when running on this backend.
"""

from __future__ import annotations

import functools
import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from semcache.logging import get_logger
from semcache.types import Vector

_log = get_logger(__name__)

# Unicode-aware word tokens. `\w+` keeps digits, because model numbers, years and
# amounts carry meaning in support questions, and folds punctuation away.
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

_TRIGRAM_PAD = "#"
_NGRAM = 3

# Bounded memoization of the (feature -> bucket, sign) map. Real traffic reuses the same
# function words and trigrams constantly, so this removes most of the hashing cost.
_BUCKET_CACHE_SIZE = 262_144


@functools.lru_cache(maxsize=_BUCKET_CACHE_SIZE)
def _bucket(feature: str, dimensions: int) -> tuple[int, int]:
    """Map a feature to its bucket index and its +1/-1 sign.

    Two independently personalized blake2b digests, never Python's ``hash()``: ``hash()``
    is salted per process for ``str``, so vectors would differ between the worker that
    wrote a cache entry and the one that reads it — silent, total cache corruption.

    The sign comes from a second hash so that colliding features cancel about as often
    as they add. Without it, every collision inflates similarity in one direction and
    unrelated questions drift together, which on a semantic cache means serving a wrong
    answer rather than merely missing a hit.
    """
    raw = feature.encode("utf-8")
    index_digest = hashlib.blake2b(raw, digest_size=8, person=b"semcache-idx").digest()
    sign_digest = hashlib.blake2b(raw, digest_size=8, person=b"semcache-sgn").digest()
    index = int.from_bytes(index_digest, "big") % dimensions
    sign = 1 if sign_digest[0] & 1 else -1
    return index, sign


def _features(text: str) -> Counter[str]:
    """Extract feature counts: word tokens plus boundary-padded character trigrams.

    NFKC normalization first, so visually identical text (decomposed vs precomposed
    accents, full-width digits) produces identical vectors and therefore cache hits.

    Both families are weighted equally. Trigrams are ~6x more numerous, so this is
    effectively character-dominant, and measurement backs that up: going from
    quarter-weight to equal weight lifted paraphrase similarity from 0.67 to 0.75 mean
    while *lowering* the worst unrelated pair from 0.56 to 0.40. Short questions share
    mostly function words ("how do I ..."), and the character layer is what tells them
    apart. Past equal weight the curve flattens and word identity starts to wash out.
    """
    normalized = unicodedata.normalize("NFKC", text).casefold()
    counts: Counter[str] = Counter()
    for token in _TOKEN_RE.findall(normalized):
        # Namespaced so the word "ref" and the trigram "ref" cannot land on the same
        # feature by accident.
        counts[f"w:{token}"] += 1
        padded = f"{_TRIGRAM_PAD}{token}{_TRIGRAM_PAD}"
        for start in range(len(padded) - _NGRAM + 1):
            counts[f"t:{padded[start : start + _NGRAM]}"] += 1
    return counts


class HashEmbedder:
    """Deterministic lexical embedder. No weights, no I/O, stable across processes.

    Satisfies the :class:`~semcache.embeddings.base.Embedder` protocol. Selected with
    ``embedding.backend="hash"``; it is the backend every unit test runs against.
    """

    name: str = "hash"

    def __init__(self, *, dimensions: int = 384, normalize: bool = True) -> None:
        """Build an embedder producing ``dimensions``-wide vectors.

        Args:
            dimensions: Width of the output vector. Larger means fewer hash collisions
                and sharper similarities; 256+ is sensible, 64 is fine for tests.
            normalize: L2-normalize outputs so cosine similarity is a plain dot product.

        Raises:
            ValueError: If ``dimensions`` is not positive.
        """
        if dimensions <= 0:
            raise ValueError(f"dimensions must be positive, got {dimensions}")
        self.dimensions = dimensions
        self.normalize = normalize

    def embed_sync(self, text: str) -> Vector:
        """Embed one string synchronously.

        Public because this is pure CPU work measured in tens of microseconds: callers
        already holding the loop (tests, admission checks) should not pay for a thread
        hop that costs more than the embedding.
        """
        vector = [0.0] * self.dimensions
        for feature, count in _features(text).items():
            index, sign = _bucket(feature, self.dimensions)
            # Sublinear tf: a word repeated ten times matters more than one used once,
            # but nowhere near ten times more.
            vector[index] += sign * (1.0 + math.log(count))

        if not self.normalize:
            return vector

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            # Empty or feature-less input (whitespace, lone punctuation). A zero vector
            # scores 0.0 against everything, which is the honest answer; normalizing
            # here would divide by zero.
            return vector
        return [value / norm for value in vector]

    async def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Embed a batch, preserving input order."""
        return [self.embed_sync(text) for text in texts]

    async def embed_one(self, text: str) -> Vector:
        """Embed a single string."""
        return self.embed_sync(text)

    async def warmup(self) -> None:
        """No-op: there are no weights to load."""
        _log.debug("hash_embedder_warmup_noop", dimensions=self.dimensions)

    async def aclose(self) -> None:
        """No-op: there is no pool and no connection to release."""
