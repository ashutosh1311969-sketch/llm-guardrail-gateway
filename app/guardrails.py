"""PII and secret redaction guardrails for outbound LLM prompts."""

import re
from dataclasses import dataclass

from app.schemas import ChatMessage


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Result of redacting a text string or message list."""

    text: str
    redacted: bool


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

_SIMPLE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (_AWS_KEY_RE, "[REDACTED_AWS_KEY]"),
    (_GITHUB_PAT_RE, "[REDACTED_GITHUB_TOKEN]"),
    (_BEARER_TOKEN_RE, "[REDACTED_BEARER_TOKEN]"),
)

_POST_CARD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (_EMAIL_RE, "[REDACTED_EMAIL]"),
    (_PHONE_RE, "[REDACTED_PHONE]"),
)


def _redact_credit_cards(text: str) -> tuple[str, bool]:
    """Replace Luhn-valid credit card numbers with [REDACTED_CREDIT_CARD]."""
    changed = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal changed
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _passes_luhn(digits):
            changed = True
            return "[REDACTED_CREDIT_CARD]"
        return raw

    return _CREDIT_CARD_RE.sub(_replace, text), changed


def redact_text(text: str) -> RedactionResult:
    """Detect and redact PII and secrets in a single string.

    Replaces matches with ``[REDACTED_<TYPE>]``.
    """
    current = text
    any_redacted = False

    for pattern, replacement in _SIMPLE_PATTERNS:
        current, count = pattern.subn(replacement, current)
        if count > 0:
            any_redacted = True

    current, card_redacted = _redact_credit_cards(current)
    if card_redacted:
        any_redacted = True

    for pattern, replacement in _POST_CARD_PATTERNS:
        current, count = pattern.subn(replacement, current)
        if count > 0:
            any_redacted = True

    return RedactionResult(text=current, redacted=any_redacted)


def redact_messages(messages: list[ChatMessage]) -> tuple[list[ChatMessage], bool]:
    """Return a redacted copy of chat messages and whether any PII was found."""
    redacted_messages: list[ChatMessage] = []
    any_redacted = False

    for msg in messages:
        result = redact_text(msg.content)
        if result.redacted:
            any_redacted = True
        redacted_messages.append(ChatMessage(role=msg.role, content=result.text))

    return redacted_messages, any_redacted
