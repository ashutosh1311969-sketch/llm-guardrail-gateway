"""OpenTelemetry distributed tracing setup for the LLM Gateway."""

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

from app.config import Settings

_TRACER_NAME = "llm-guardrail-gateway"


def configure_telemetry(app: FastAPI, settings: Settings) -> TracerProvider:
    """Configure OpenTelemetry tracing and instrument the FastAPI application.

    Exports spans via OTLP/HTTP when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set,
    to stdout when ``OTEL_CONSOLE_EXPORT`` is enabled, or operates as a
    no-op provider in tests and local runs without an exporter.
    """
    existing = trace.get_tracer_provider()
    if isinstance(existing, TracerProvider):
        provider = existing
    else:
        resource = Resource.create({"service.name": settings.otel_service_name})
        provider = TracerProvider(resource=resource)

        endpoint = settings.otel_exporter_otlp_endpoint.strip()
        if endpoint:
            exporter = OTLPSpanExporter(endpoint=endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        elif settings.otel_console_export:
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

        trace.set_tracer_provider(provider)

    if not getattr(app.state, "_otel_instrumented", False):
        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=provider,
            excluded_urls="health,metrics",
        )
        app.state._otel_instrumented = True

    return provider


def get_tracer(name: str = _TRACER_NAME) -> trace.Tracer:
    """Return an OpenTelemetry tracer instance."""
    return trace.get_tracer(name)
