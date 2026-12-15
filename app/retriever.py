from typing import Any, Protocol

from app.config import settings
from app.embeddings import EmbeddingService


class VectorStore(Protocol):

    async def search(
        self,
        query_embedding: list[float],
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
    ) -> list[dict[str, Any]]:

        query = query.strip()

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
        )

        return results
