from decimal import Decimal
from typing import Self

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from app.config import settings

class ProductFilters(BaseModel):

    category: str | None = Field(
        default=None,
        min_length=1,
        description="Product category.",
    )

    min_price: Decimal | None = Field(
        default=None,
        ge=0,
        description="Minimum product price.",
    )

    max_price: Decimal | None = Field(
        default=None,
        ge=0,
        description="Maximum product price.",
    )

    @model_validator(mode="after")
    def validate_price_range(self) -> Self:

        if (
            self.min_price is not None
            and self.max_price is not None
            and self.min_price > self.max_price
        ):
            raise ValueError(
                "min_price cannot be greater than max_price."
            )

        return self

class RetrievedSource(BaseModel):

    id: int
    reference: int
    name: str
    description: str
    category: str
    price: Decimal

    score: float


class RAGMetrics(BaseModel):

    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    retrieved_products: int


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
        description="Number of products to retrieve.",
    )

    filters: ProductFilters = Field(
        default_factory=ProductFilters,
        description="Optional structured product filters.",
    )

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value: str) -> str:

        if isinstance(value, str):
            return value.strip()

        return value
