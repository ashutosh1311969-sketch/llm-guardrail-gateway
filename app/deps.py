"""Shared FastAPI dependencies for Redis, database, and LLM clients."""

from fastapi import Request
from redis.asyncio import Redis

from app.db import GovernanceDB
from app.llm import GeminiGatewayClient


def get_redis(request: Request) -> Redis:
    """Dependency returning the shared async Redis client."""
    return request.app.state.redis


def get_llm_client(request: Request) -> GeminiGatewayClient:
    """Dependency returning the shared Gemini gateway client."""
    return request.app.state.llm_client


def get_db(request: Request) -> GovernanceDB:
    """Dependency returning the shared GovernanceDB instance."""
    return request.app.state.db
