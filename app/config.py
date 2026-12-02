"""Application settings, loaded from environment variables / the .env file.

pydantic-settings reads each field from an env var with the same name
(case-insensitive) and validates its type. Secrets never appear in code.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM — empty defaults so the app (and /health) can start before keys are set
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.8-flash"
    # Used by the v2 agent when the main model keeps returning 429/503
    gemini_fallback_model: str = "gemini-3.5-flash-lite"
    # Seconds to skip a failing model before trying it again (circuit breaker)
    gemini_circuit_cooldown: float = Field(default=300, ge=0)

    # Tools
    tavily_api_key: SecretStr = SecretStr("")
    database_url: str = "postgresql://jobs:jobs_dev_password@localhost:5432/jobs"
    data_dir: Path = Path("data")
    # Your years of work experience. match_jobs ranks jobs that need much more lower
    cv_years_experience: float = Field(default=0, ge=0)
    # GitHub MCP server (v2 agent). Empty = run without GitHub tools
    github_personal_access_token: SecretStr = SecretStr("")


@lru_cache
def get_settings() -> Settings:
    """Return one shared Settings instance (read .env only once)."""
    return Settings()
