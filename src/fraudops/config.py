from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUDOPS_", env_file=".env", extra="ignore")

    artifacts: Path = ROOT / "artifacts"
    policies: Path = ROOT / "knowledge" / "policies"
    database: Path = ROOT / "artifacts" / "cases.db"

    # offline | openai (any OpenAI-compatible endpoint, e.g. Groq or vLLM) | bedrock
    llm_provider: str = "offline"
    llm_model: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    aws_region: str = "us-east-1"

    # "key:user:role" entries separated by commas. Empty means every request is refused.
    api_keys: str = ""

    kafka_bootstrap: str = "localhost:9092"
    kafka_topic: str = "transactions"


settings = Settings()
