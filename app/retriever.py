from typing import Any, Protocol
from decimal import Decimal

from app.config import settings
from app.schemas import ProductFilters
from app.embeddings import EmbeddingService


class VectorStore(Protocol):

    async def search(
        self,
        query_embedding: list[float],
         *,
        category: str | None = None,
        min_price: Decimal | None = None,
        max_price: Decimal | None = None,
        top_k: int,
    ) -> list[dict[str, Any]]:
        ...


class Retriever:

    def __init__(
        self,
        store: VectorStore,
        embedding_service: EmbeddingService,
    ) -> None:

        self.store = store
        self.embedding_service = embedding_service

    async def retrieve(
        self,
        query: str,
        top_k: int = settings.retrieval_top_k,
        *,
        filters: ProductFilters | None = None,
    ) -> list[dict[str, Any]]:

        query = query.strip()
        
        if filters is None:
            filters = ProductFilters()

        if not query:
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query_embedding = await  (
            self.embedding_service.embed_query(query)
        )

        results = await self.store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            category=filters.category,
            min_price=filters.min_price,
            max_price=filters.max_price,
        )

        return results
