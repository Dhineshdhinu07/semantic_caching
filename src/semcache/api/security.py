"""PII detection and redaction.

Two jobs, both about not turning a cache into a data-leak:

1. A query containing personal data must never be persisted as a cache entry, because
   a near-duplicate query from a *different* user could then be served someone else's
   data back.
2. Query text must not land in logs or the telemetry store by default.

These are regex heuristics, not a compliance product. They are deliberately biased
toward false positives: wrongly skipping a cache write costs a few cents, wrongly
storing a customer's card number costs rather more.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class PIIKind(StrEnum):
    EMAIL = "email"
    PHONE = "phone"
    SSN = "ssn"
    CREDIT_CARD = "credit_card"
    IP_ADDRESS = "ip_address"
    IBAN = "iban"
    SECRET = "secret"  # noqa: S105 - an enum label, not a credential


_PATTERNS: Final[tuple[tuple[PIIKind, re.Pattern[str]], ...]] = (
    (PIIKind.EMAIL, re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b")),
    (PIIKind.SSN, re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        PIIKind.CREDIT_CARD,
        re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    ),
    (
        PIIKind.PHONE,
        re.compile(r"(?<!\d)(?:\+\d{1,3}[ -]?)?(?:\(\d{2,4}\)[ -]?)?\d{3,4}[ -]\d{3,4}(?!\d)"),
    ),
    (PIIKind.IP_ADDRESS, re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    (PIIKind.IBAN, re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
    (
        PIIKind.SECRET,
        re.compile(
            r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_\-]{20,}|ghp_[A-Za-z0-9]{20,}"
            r"|AKIA[0-9A-Z]{16})\b"
        ),
    ),
)


def _luhn_ok(digits: str) -> bool:
    """Luhn checksum. Without it, any 16-digit order number trips the card detector."""
    total = 0
    parity = len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass(frozen=True, slots=True)
class PIIFinding:
    kinds: frozenset[PIIKind]

    @property
    def detected(self) -> bool:
        return bool(self.kinds)

    def __bool__(self) -> bool:
        return self.detected


class PIIDetector:
    """Scans text for things that must not be cached or logged."""

    def scan(self, text: str) -> PIIFinding:
        found: set[PIIKind] = set()
        for kind, pattern in _PATTERNS:
            for match in pattern.finditer(text):
                if kind is PIIKind.CREDIT_CARD:
                    digits = re.sub(r"\D", "", match.group())
                    if not (13 <= len(digits) <= 19 and _luhn_ok(digits)):
                        continue
                found.add(kind)
                break
        return PIIFinding(frozenset(found))

    def redact(self, text: str) -> str:
        """Replace anything that looks like PII with a typed placeholder."""
        out = text
        for kind, pattern in _PATTERNS:
            if kind is PIIKind.CREDIT_CARD:

                def _card(m: re.Match[str]) -> str:
                    digits = re.sub(r"\D", "", m.group())
                    ok = 13 <= len(digits) <= 19 and _luhn_ok(digits)
                    return "[REDACTED:credit_card]" if ok else m.group()

                out = pattern.sub(_card, out)
            else:
                out = pattern.sub(f"[REDACTED:{kind.value}]", out)
        return out


def preview(text: str, *, limit: int = 120, redact: bool = True) -> str:
    """Short, safe excerpt of a query for dashboards and logs."""
    body = PIIDetector().redact(text) if redact else text
    body = " ".join(body.split())
    return body if len(body) <= limit else body[: limit - 1] + "\u2026"
