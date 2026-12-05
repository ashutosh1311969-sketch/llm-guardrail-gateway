"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Gateway settings validated by pydantic-settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    primary_model: str = "gemini-2.5-flash"
    fallback_model: str = "gemini-2.5-flash-lite"
    redis_url: str = "redis://localhost:6379/0"
    rate_limit_per_min: int = 20
    cache_ttl_seconds: int = 300
    otel_service_name: str = "llm-guardrail-gateway"
    otel_exporter_otlp_endpoint: str = ""
    otel_console_export: bool = False
    database_url: str = "sqlite+aiosqlite:///./gateway.db"
    admin_api_key: str = ""
    circuit_failure_threshold: int = 3
    circuit_recovery_timeout_seconds: int = 30


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
