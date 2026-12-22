"""PII detection. Biased toward false positives on purpose: a missed cache write costs
cents, a cached customer record costs rather more."""

from __future__ import annotations

import pytest

from semcache.api.security import PIIDetector, PIIKind, preview


@pytest.fixture
def detector() -> PIIDetector:
    return PIIDetector()


class TestDetection:
    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            ("email me at jane.doe+tag@example.co.uk about it", PIIKind.EMAIL),
            ("my ssn is 123-45-6789", PIIKind.SSN),
            ("card 4111 1111 1111 1111 was declined", PIIKind.CREDIT_CARD),
            ("server at 192.168.10.44 is down", PIIKind.IP_ADDRESS),
            ("key sk-abcdefghijklmnopqrstuvwx leaked", PIIKind.SECRET),
            ("token AIzaSyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6 here", PIIKind.SECRET),
        ],
    )
    def test_detects(self, detector: PIIDetector, text: str, kind: PIIKind) -> None:
        finding = detector.scan(text)
        assert finding.detected
        assert kind in finding.kinds

    @pytest.mark.parametrize(
        "text",
        [
            "what is the refund policy for orders over $500",
            "how do I configure the HNSW index",
            "order 1234567890123456789012 shipped",  # too long to be a card
            "version 2.5.1 released",
        ],
    )
    def test_clean_text_is_clean(self, detector: PIIDetector, text: str) -> None:
        assert not detector.scan(text).detected

    def test_order_number_is_not_a_card(self, detector: PIIDetector) -> None:
        # 16 digits that fail Luhn must not trip the card detector, or every
        # order-status question would become uncacheable.
        assert PIIKind.CREDIT_CARD not in detector.scan("order 1234567812345678").kinds

    def test_valid_card_passes_luhn(self, detector: PIIDetector) -> None:
        assert PIIKind.CREDIT_CARD in detector.scan("4242424242424242").kinds


class TestRedaction:
    def test_replaces_with_typed_placeholder(self, detector: PIIDetector) -> None:
        out = detector.redact("contact bob@example.com or 4242424242424242")
        assert "bob@example.com" not in out
        assert "4242424242424242" not in out
        assert "[REDACTED:email]" in out
        assert "[REDACTED:credit_card]" in out

    def test_leaves_ordinary_text_alone(self, detector: PIIDetector) -> None:
        text = "what is the refund policy"
        assert detector.redact(text) == text


class TestPreview:
    def test_truncates_and_redacts(self) -> None:
        out = preview("reach me at a@b.com " + "x" * 300, limit=40)
        assert len(out) <= 40
        assert "a@b.com" not in out

    def test_collapses_whitespace(self) -> None:
        assert preview("a\n\n  b\tc") == "a b c"
