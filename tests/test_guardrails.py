"""Unit tests for PII and secret redaction guardrails."""

import pytest

from app.guardrails import redact_messages, redact_text
from app.schemas import ChatMessage


@pytest.mark.parametrize(
    ("raw", "expected_token"),
    [
        ("Contact alice.smith@example.com for details.", "[REDACTED_EMAIL]"),
        ("Call me at +1-415-555-0199 tomorrow.", "[REDACTED_PHONE]"),
        ("Office line: (415) 555-0142.", "[REDACTED_PHONE]"),
        ("Card: 4111-1111-1111-1111", "[REDACTED_CREDIT_CARD]"),
        ("Card: 4532 0151 1283 0366", "[REDACTED_CREDIT_CARD]"),
        ("AWS key AKIAIOSFODNN7EXAMPLE leaked", "[REDACTED_AWS_KEY]"),
        ("Token: ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890", "[REDACTED_GITHUB_TOKEN]"),
        ("Token: github_pat_11ABCDEFG0123456789_abcdefghijklmnop", "[REDACTED_GITHUB_TOKEN]"),
        (
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.xyz",
            "[REDACTED_BEARER_TOKEN]",
        ),
    ],
)
def test_redact_text_sensitive_patterns(raw: str, expected_token: str) -> None:
    """Every sensitive pattern should be detected and replaced with its redaction marker."""
    result = redact_text(raw)
    assert result.redacted is True
    assert expected_token in result.text


def test_redact_text_leaves_clean_prompt_unchanged() -> None:
    """Non-sensitive text should not be modified or flagged as redacted."""
    prompt = "Summarize why Kubernetes pod CrashLoopBackOff occurs with exit code 137."
    result = redact_text(prompt)
    assert result.redacted is False
    assert result.text == prompt


def test_redact_text_ignores_non_luhn_digit_sequences() -> None:
    """16-digit IDs that fail the Luhn check should not be treated as credit cards."""
    prompt = "Correlation ID 1234-5678-9012-3456 failed."
    result = redact_text(prompt)
    assert result.redacted is False
    assert result.text == prompt


def test_redact_messages_preserves_roles_and_flags_redaction() -> None:
    """redact_messages should redact across messages while preserving roles."""
    messages = [
        ChatMessage(role="system", content="You are a helpful assistant."),
        ChatMessage(
            role="user",
            content="My email is bob@corp.io and key is AKIAIOSFODNN7EXAMPLE.",
        ),
    ]
    redacted, any_redacted = redact_messages(messages)
    assert any_redacted is True
    assert redacted[0].role == "system"
    assert redacted[0].content == "You are a helpful assistant."
    assert "[REDACTED_EMAIL]" in redacted[1].content
    assert "[REDACTED_AWS_KEY]" in redacted[1].content
    assert "bob@corp.io" not in redacted[1].content
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted[1].content
