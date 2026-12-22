"""Transformer embedder backed by ``sentence-transformers``.

``SentenceTransformer.encode`` is CPU-bound and blocking: calling it directly from a
coroutine stalls every other in-flight request on the worker, including the cache
lookups and health checks that are supposed to be fast. Everything here therefore runs
on a :class:`~concurrent.futures.ThreadPoolExecutor` — the GIL is released inside
torch's kernels, so threads (not processes) are enough and avoid shipping weights and
tensors across a process boundary.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol, cast

import numpy as np

from semcache.config import EmbeddingSettings
from semcache.errors import ConfigError, EmbeddingError
from semcache.logging import get_logger
from semcache.types import Vector

_log = get_logger(__name__)

_PROBE_TEXT = "semcache warmup probe"


class _EncoderModel(Protocol):
    """The slice of ``SentenceTransformer`` this module actually depends on.

    Narrow on purpose: it is the whole contract a unit-test fake has to satisfy.
    """

    def encode(self, sentences: list[str], **kwargs: Any) -> Any: ...


ModelFactory = Callable[..., _EncoderModel]
"""Builds a model from a name plus keyword options. ``SentenceTransformer`` itself."""


def _import_sentence_transformer() -> ModelFactory:
    """Import the heavy dependency on first use.

    A module-level import pulls torch in (seconds, hundreds of MB) at process start and
    again at test-collection time, for a backend the process may never select. This
    function is also the seam unit tests patch, so they run with no weights on disk.
    """
    from sentence_transformers import SentenceTransformer

    return cast("ModelFactory", SentenceTransformer)


class SentenceTransformerEmbedder:
    """Lazy, thread-pooled wrapper around a local sentence-transformers model.

    Satisfies the :class:`~semcache.embeddings.base.Embedder` protocol. Weights are
    loaded on first use (or by :meth:`warmup`), never in ``__init__``, so importing the
    app or building settings stays instant.
    """

    name: str
    dimensions: int

    def __init__(self, settings: EmbeddingSettings) -> None:
        """Configure the embedder. No weights are touched here.

        Args:
            settings: The ``embedding`` section of the application settings.
        """
        self._settings = settings
        # Includes the model id: downstream cache keys namespace on this, so vectors
        # from two different models can never be compared against each other.
        self.name = f"sentence_transformers:{settings.model_name}"
        self.dimensions = settings.dimensions

        self._model: _EncoderModel | None = None
        self._load_lock = asyncio.Lock()
        self._closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=settings.max_workers,
            thread_name_prefix="semcache-embed",
        )

    @property
    def is_ready(self) -> bool:
        """True once weights are loaded and the model has produced a vector."""
        return self._model is not None

    # ------------------------------------------------------------------ blocking half
    def _build_model(self) -> _EncoderModel:
        """Construct the underlying model. Runs on a worker thread, never the loop."""
        factory = _import_sentence_transformer()
        options: dict[str, Any] = {}
        if self._settings.device != "auto":
            # "auto" means: let sentence-transformers probe for CUDA/MPS itself.
            options["device"] = self._settings.device
        if self._settings.cache_dir is not None:
            # Pins the HF download cache to a known path so a Docker build can bake the
            # weights into the image and the container never reaches the network to boot.
            options["cache_folder"] = str(self._settings.cache_dir)
        return factory(self._settings.model_name, **options)

    def _encode_blocking(self, model: _EncoderModel, texts: list[str]) -> list[Vector]:
        """Run the model and hand back plain Python floats. Worker thread only."""
        try:
            raw = model.encode(
                texts,
                batch_size=self._settings.batch_size,
                normalize_embeddings=self._settings.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(
                f"embedding model {self._settings.model_name!r} failed to encode: {exc}",
                model=self._settings.model_name,
                batch=len(texts),
            ) from exc

        array = np.atleast_2d(np.asarray(raw, dtype=np.float32))
        if array.shape[0] != len(texts):
            # Silent misalignment would attach each answer to the wrong query's vector.
            raise EmbeddingError(
                f"embedding model returned {array.shape[0]} vectors for {len(texts)} inputs",
                model=self._settings.model_name,
            )
        # numpy stops here: Vector is plain floats, so it survives JSON and Redis.
        return [[float(value) for value in row] for row in array.tolist()]

    def _load_blocking(self) -> _EncoderModel:
        """Load weights and prove the output width. Worker thread only.

        The width is *measured* from a probe encode rather than read from
        ``get_sentence_embedding_dimension()``: truncation settings and custom pooling
        can make the two disagree, and what matters is the width that actually lands in
        the vector index. A mismatch there is silent — Redis happily stores the wrong
        width and every later similarity is garbage — so it is worth one extra encode.
        """
        try:
            model = self._build_model()
        except Exception as exc:
            raise EmbeddingError(
                f"failed to load embedding model {self._settings.model_name!r}: {exc}",
                model=self._settings.model_name,
            ) from exc

        probe = self._encode_blocking(model, [_PROBE_TEXT])
        measured = len(probe[0])
        if measured != self.dimensions:
            raise ConfigError(
                f"embedding model {self._settings.model_name!r} produces {measured}-dimensional "
                f"vectors but embedding.dimensions is {self.dimensions}; fix the config or "
                f"pick a matching model",
                model=self._settings.model_name,
                model_dimensions=measured,
                configured_dimensions=self.dimensions,
            )
        return model

    # --------------------------------------------------------------------- async half
    async def _ensure_model(self) -> _EncoderModel:
        """Return the loaded model, loading it once across concurrent callers."""
        if self._closed:
            raise EmbeddingError("embedder is closed", model=self._settings.model_name)
        # Fast path without the lock: once loaded this runs on every request.
        if (model := self._model) is not None:
            return model

        async with self._load_lock:
            if self._model is None:
                loop = asyncio.get_running_loop()
                _log.info("embedding_model_loading", model=self._settings.model_name)
                self._model = await loop.run_in_executor(self._executor, self._load_blocking)
                _log.info(
                    "embedding_model_loaded",
                    model=self._settings.model_name,
                    dimensions=self.dimensions,
                    device=self._settings.device,
                )
            return self._model

    async def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Embed a batch, preserving input order.

        Raises:
            EmbeddingError: If the model fails, is closed, or returns the wrong count.
            ConfigError: On first load, if the model's width contradicts the config.
        """
        if not texts:
            # Never pay a model load to answer "nothing".
            return []
        model = await self._ensure_model()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            functools.partial(self._encode_blocking, model, list(texts)),
        )

    async def embed_one(self, text: str) -> Vector:
        """Embed a single string."""
        vectors = await self.embed([text])
        return vectors[0]

    async def warmup(self) -> None:
        """Load weights and run a throwaway encode so the first request is not slow.

        Idempotent and safe under concurrency: the load lock collapses parallel calls
        into a single load, and loading already includes the probe encode that forces
        torch to allocate its kernels.
        """
        await self._ensure_model()

    async def aclose(self) -> None:
        """Release the thread pool and drop the weights. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._model = None  # let the GC reclaim a few hundred MB of weights
        # wait=False: joining worker threads from the event loop would block shutdown on
        # whatever encode is in flight. In-flight futures still complete.
        self._executor.shutdown(wait=False)
        _log.info("embedding_model_closed", model=self._settings.model_name)
