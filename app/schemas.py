from uuid import UUID

from pydantic import BaseModel, Field

from pydantic import field_validator

from app.config import settings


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

class RAGRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=4000,
        description="Question to be answered by the RAG pipeline.",
    )

    top_k: int = Field(
        default=settings.retrieval_top_k,
        ge=1,
        le=20,
        description="Number of chunks to retrieve.",
    )

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value: str) -> str:

        if isinstance(value, str):
            return value.strip()

        return value
