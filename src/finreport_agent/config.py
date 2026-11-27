"""Application settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM: any OpenAI-compatible chat API (Groq by default). Empty key => offline mode.
    llm_api_key: str = Field(default="", validation_alias=AliasChoices("LLM_API_KEY", "GROQ_API_KEY"))
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    llm_max_tokens: int = 2048

    # Data
    data_dir: Path = Path("./sample_data")          # reports/ (md, txt, pdf) + companies.json + market_prices.json
    index_dir: Path = Path("./data/index")
    database_url: str = "sqlite:///./data/finreport.db"
    reports_out_dir: Path = Path("./data/reports_out")

    # Market data
    market_provider: str = "mock"                   # "mock" | "alphavantage"
    alphavantage_api_key: str = ""

    # Retrieval
    embedding_provider: str = "hash"                # "hash" | "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 768
    retrieval_top_k: int = 6
    rrf_k: int = 60
    reranker: str = "none"                          # "none" | "lexical" | "llm" | "cross-encoder"

    # Number verification: relative tolerance when matching a number in an answer to evidence
    number_tolerance: float = 0.005

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
