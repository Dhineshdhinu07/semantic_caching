"""What may be written to the cache, and for how long.

Admission is the other half of cache correctness. Two mistakes are easy to make and
expensive to find:

* **Storing junk.** Error strings, empty completions and two-character queries pollute
  the vector index. A stored error is served as an answer forever; a two-character
  query is a near neighbour of everything.
* **Storing volatile answers for a day.** "What is the latest release?" has a correct
  answer that changes without any corpus version bump. A 24-hour TTL on that is not a
  cache policy, it is a correctness bug with good latency numbers.
"""

from __future__ import annotations

import re
from typing import Final

from semcache.config import CacheSettings
from semcache.types import TenantId

DEFAULT_VOLATILE_TTL_S: Final = 300
"""Five minutes: long enough to absorb a burst of identical questions, short enough
that a stale "latest" answer is a nuisance rather than an incident."""


class DefaultAdmissionPolicy:
    """Size, quality and freshness rules for cache writes."""

    def __init__(self, settings: CacheSettings, *, volatile_ttl_s: int | None = None) -> None:
        """
        Args:
            settings: Supplies the length bounds, ``cache_errors``, ``volatile_markers``
                and ``semantic_ttl_s``.
            volatile_ttl_s: TTL for time-sensitive answers. ``CacheSettings`` has no
                field for it yet, so this falls back to the setting if one appears and
                to :data:`DEFAULT_VOLATILE_TTL_S` otherwise.
        """
        self._settings = settings
        self.volatile_ttl_s = (
            int(getattr(settings, "volatile_ttl_s", DEFAULT_VOLATILE_TTL_S))
            if volatile_ttl_s is None
            else volatile_ttl_s
        )
        markers = [m.strip().lower() for m in settings.volatile_markers if m.strip()]
        # Word-bounded so "today" matches "today's" but not a substring of some
        # unrelated token. Compiled once; this runs on every write.
        self._volatile_re = (
            re.compile(r"\b(?:" + "|".join(re.escape(m) for m in markers) + r")\b")
            if markers
            else None
        )

    # ----------------------------------------------------------------- admission
    def should_store(
        self, *, query: str, answer: str, tenant_id: TenantId, had_error: bool
    ) -> tuple[bool, str | None]:
        """Decide whether this answer may be cached.

        Returns ``(allowed, reason_if_denied)``. Every refusal names its rule so the
        dashboard can show *why* a tenant's hit rate is low instead of just that it is.
        """
        del tenant_id  # Per-tenant admission overrides are not implemented yet.

        if had_error and not self._settings.cache_errors:
            return False, "error responses are not cached (cache.cache_errors is false)"

        if not answer.strip():
            return False, "empty answer"

        query_len = len(query.strip())
        if query_len < self._settings.min_query_chars:
            return False, (
                f"query is {query_len} chars, below min_query_chars="
                f"{self._settings.min_query_chars}"
            )
        if query_len > self._settings.max_query_chars:
            return False, (
                f"query is {query_len} chars, above max_query_chars="
                f"{self._settings.max_query_chars}"
            )

        if len(answer) > self._settings.max_answer_chars:
            return False, (
                f"answer is {len(answer)} chars, above max_answer_chars="
                f"{self._settings.max_answer_chars}"
            )

        return True, None

    # ----------------------------------------------------------------------- ttl
    def is_volatile(self, query: str) -> bool:
        """Whether the query asks about something that changes on its own."""
        if self._volatile_re is None:
            return False
        return self._volatile_re.search(query.lower()) is not None

    def ttl_for(self, *, query: str, answer: str) -> int:
        """Per-entry TTL in seconds.

        Volatile queries get the short TTL; everything else gets the configured
        semantic TTL. The volatile TTL is capped by the normal one so that lowering
        ``semantic_ttl_s`` can never accidentally *lengthen* a volatile entry's life.
        """
        del answer  # Length does not affect freshness; kept for the protocol signature.
        if self.is_volatile(query):
            return min(self.volatile_ttl_s, self._settings.semantic_ttl_s)
        return self._settings.semantic_ttl_s


__all__ = ["DEFAULT_VOLATILE_TTL_S", "DefaultAdmissionPolicy"]
