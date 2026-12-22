"""Embedding backends: the vector space the semantic cache and router share."""

from __future__ import annotations

from semcache.embeddings.base import Embedder
from semcache.embeddings.factory import build_embedder
from semcache.embeddings.hash import HashEmbedder
from semcache.embeddings.sentence_transformer import SentenceTransformerEmbedder

__all__ = [
    "Embedder",
    "HashEmbedder",
    "SentenceTransformerEmbedder",
    "build_embedder",
]
