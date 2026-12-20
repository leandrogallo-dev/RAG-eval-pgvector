from typing import Literal
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    mode: Literal["vector", "hybrid"] = "hybrid"


class SourceChunk(BaseModel):
    id: int
    ticker: str
    filing: str
    score: float
    content: str


class AskResponse(BaseModel):
    log_id: int
    question: str
    answer: str
    mode: str
    sources: list[SourceChunk]
    retrieval_ms: float
    generation_ms: float
    total_ms: float


class FeedbackRequest(BaseModel):
    log_id: int
    feedback: Literal[1, -1]  # 1 = ok, -1 = bad


class StatsResponse(BaseModel):
    total_queries: int
    avg_retrieval_ms: float
    avg_generation_ms: float
    positive_feedback: int
    negative_feedback: int
    total_chunks: int