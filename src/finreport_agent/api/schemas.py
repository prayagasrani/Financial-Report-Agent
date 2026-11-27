"""Request models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class IndexRequest(BaseModel):
    data_dir: str | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    user_id: str = "default"


class CompareRequest(BaseModel):
    metrics: list[str] = Field(min_length=1)
    companies: list[str] | None = None
    years: list[int] | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    company: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    mode: str = "hybrid_rrf"


class PeerReportRequest(BaseModel):
    companies: list[str] | None = None
    year: int | None = None


class WatchRequest(BaseModel):
    user_id: str = "default"
    company: str
