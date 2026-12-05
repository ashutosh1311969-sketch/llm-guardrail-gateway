"""PII and secret redaction guardrails for outbound LLM prompts."""

import re
from dataclasses import dataclass, field

from app.schemas import ChatMessage


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Result of redacting a text string or message list."""

    text: str
    redacted: bool
    counts: dict[str, int] = field(default_factory=dict)


def _passes_luhn(digits: str) -> bool:
    """Validate a digit string using the Luhn checksum algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_GITHUB_PAT_RE = re.compile(r"\b(?:github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})\b")
_BEARER_TOKEN_RE = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_CREDIT_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{3})[\s.-]?\d{3,4}[\s.-]?\d{4}(?![\w-])"
)

_SIMPLE_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("aws_key", _AWS_KEY_RE, "[REDACTED_AWS_KEY]"),
    ("github_token", _GITHUB_PAT_RE, "[REDACTED_GITHUB_TOKEN]"),
    ("bearer_token", _BEARER_TOKEN_RE, "[REDACTED_BEARER_TOKEN]"),
)

_POST_CARD_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("email", _EMAIL_RE, "[REDACTED_EMAIL]"),
    ("phone", _PHONE_RE, "[REDACTED_PHONE]"),
)


def _redact_credit_cards(text: str) -> tuple[str, int]:
    """Replace Luhn-valid credit card numbers with [REDACTED_CREDIT_CARD] and return count."""
    redacted_count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal redacted_count
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _passes_luhn(digits):
            redacted_count += 1
            return "[REDACTED_CREDIT_CARD]"
        return raw

    return _CREDIT_CARD_RE.sub(_replace, text), redacted_count


def redact_text(text: str) -> RedactionResult:
    """Detect and redact PII and secrets in a single string.

    Replaces matches with ``[REDACTED_<TYPE>]``.
    """
    current = text
    counts: dict[str, int] = {}

    for pii_type, pattern, replacement in _SIMPLE_PATTERNS:
        current, count = pattern.subn(replacement, current)
        if count > 0:
            counts[pii_type] = counts.get(pii_type, 0) + count

    current, card_count = _redact_credit_cards(current)
    if card_count > 0:
        counts["credit_card"] = counts.get("credit_card", 0) + card_count

    for pii_type, pattern, replacement in _POST_CARD_PATTERNS:
        current, count = pattern.subn(replacement, current)
        if count > 0:
            counts[pii_type] = counts.get(pii_type, 0) + count

    return RedactionResult(text=current, redacted=bool(counts), counts=counts)


def redact_messages_with_counts(
    messages: list[ChatMessage],
) -> tuple[list[ChatMessage], bool, dict[str, int]]:
    """Return redacted messages, whether any PII was found, and per-type redaction counts."""
    redacted_messages: list[ChatMessage] = []
    any_redacted = False
    total_counts: dict[str, int] = {}

    for msg in messages:
        result = redact_text(msg.content)
        if result.redacted:
            any_redacted = True
            for pii_type, count in result.counts.items():
                total_counts[pii_type] = total_counts.get(pii_type, 0) + count
        redacted_messages.append(ChatMessage(role=msg.role, content=result.text))

    return redacted_messages, any_redacted, total_counts


def redact_messages(messages: list[ChatMessage]) -> tuple[list[ChatMessage], bool]:
    """Return a redacted copy of chat messages and whether any PII was found."""
    redacted_messages, any_redacted, _ = redact_messages_with_counts(messages)
    return redacted_messages, any_redacted
