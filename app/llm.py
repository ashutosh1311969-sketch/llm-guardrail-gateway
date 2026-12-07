"""Google Gemini LLM client with automatic primary-to-fallback routing."""

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass

from google import genai
from google.genai import errors, types

from app.config import Settings
from app.schemas import ChatMessage

logger = logging.getLogger(__name__)

# Approximate USD per 1M tokens (input, output) for cost telemetry.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.5-flash-lite": (0.075, 0.30),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
}
_DEFAULT_PRICING_PER_1M: tuple[float, float] = (0.15, 0.60)


@dataclass(frozen=True, slots=True)
class LLMResult:
    """Result returned by the Gemini gateway client."""

    content: str
    model_used: str
    estimated_cost_usd: float
    failover_used: bool = False


@dataclass(frozen=True, slots=True)
class StreamChunk:
    """Single streamed delta chunk from the Gemini gateway client."""

    text: str
    model_used: str
    input_tokens: int = 0
    output_tokens: int = 0


def is_retryable_status(status_code: int | None) -> bool:
    """Return True if the HTTP status code warrants falling back to secondary model."""
    return status_code == 429 or (status_code is not None and 500 <= status_code < 600)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate estimated USD cost from token counts and model pricing."""
    in_rate, out_rate = _MODEL_PRICING_PER_1M.get(model, _DEFAULT_PRICING_PER_1M)
    cost = (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate
    return round(cost, 8)


def _build_gemini_payload(
    messages: list[ChatMessage],
    temperature: float | None,
    max_tokens: int | None,
) -> tuple[list[types.Content], types.GenerateContentConfig | None]:
    """Convert OpenAI-style messages into Gemini Contents and GenerateContentConfig."""
    system_parts: list[str] = []
    contents: list[types.Content] = []

    for msg in messages:
        if msg.role == "system":
            system_parts.append(msg.content)
        else:
            gemini_role = "model" if msg.role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )

    if not contents and system_parts:
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text="\n".join(system_parts))],
            )
        )
        system_parts.clear()

    config_kwargs: dict[str, object] = {}
    if system_parts:
        config_kwargs["system_instruction"] = "\n".join(system_parts)
    if temperature is not None:
        config_kwargs["temperature"] = temperature
    if max_tokens is not None:
        config_kwargs["max_output_tokens"] = max_tokens

    config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None
    return contents, config


class GeminiGatewayClient:
    """Async Google Gemini client with primary -> fallback model failover."""

    def __init__(self, settings: Settings, client: genai.Client | None = None) -> None:
        self._settings = settings
        self._client = client

    def _get_client(self) -> genai.Client:
        if self._client is None:
            if not self._settings.gemini_api_key:
                raise ValueError("GEMINI_API_KEY must be configured before calling Gemini.")
            self._client = genai.Client(api_key=self._settings.gemini_api_key)
        return self._client

    async def generate_single(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        """Call a single specified model without internal fallback."""
        contents, config = _build_gemini_payload(messages, temperature, max_tokens)
        return await self._invoke_model(model, contents, config)

    async def generate_stream_single(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream content chunks from a single specified model."""
        contents, config = _build_gemini_payload(messages, temperature, max_tokens)
        stream = await self._get_client().aio.models.generate_content_stream(
            model=model,
            contents=contents,
            config=config,
        )
        async for chunk in stream:
            text = getattr(chunk, "text", None) or ""
            usage = getattr(chunk, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0) if usage else 0
            yield StreamChunk(
                text=text,
                model_used=model,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )

    async def generate(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        """Call the primary model and fall back on 429 or 5xx errors."""
        contents, config = _build_gemini_payload(messages, temperature, max_tokens)
        fallback_model = self._settings.fallback_model

        try:
            return await self._invoke_model(model, contents, config)
        except errors.APIError as exc:
            if is_retryable_status(exc.code) and fallback_model and fallback_model != model:
                logger.warning(
                    "Primary model %s failed with status=%s; falling back to %s",
                    model,
                    exc.code,
                    fallback_model,
                )
                res = await self._invoke_model(fallback_model, contents, config)
                return LLMResult(
                    content=res.content,
                    model_used=res.model_used,
                    estimated_cost_usd=res.estimated_cost_usd,
                    failover_used=True,
                )
            raise

    async def _invoke_model(
        self,
        model: str,
        contents: list[types.Content],
        config: types.GenerateContentConfig | None,
    ) -> LLMResult:
        response = await self._get_client().aio.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        text = response.text or ""
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        cost = estimate_cost_usd(model, input_tokens, output_tokens)
        return LLMResult(content=text, model_used=model, estimated_cost_usd=cost)
