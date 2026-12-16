from uuid import UUID

from pydantic import BaseModel, Field


class RetrievedSource(BaseModel):

    id: UUID
    reference: int
    source: str
    chunk_id: int
    page_numbers: list[int] = Field(default_factory=list)
    headings: list[str] = Field(default_factory=list)
    score: float


class RAGMetrics(BaseModel):

    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    retrieved_chunks: int


class RAGResponse(BaseModel):

    question: str
    answer: str
    sources: list[RetrievedSource]
    metrics: RAGMetrics
