from decimal import Decimal
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from app.config import settings


class QdrantStore:
    def __init__(self, client: AsyncQdrantClient):
        self.client = client
        self.collection_name = settings.qdrant_collection
        self.vector_name = settings.qdrant_vector_name
        self.dimension = settings.embedding_dimension

    async def search(
        self,
        query_embedding: list[float],
        *,
        category: str | None = None,
        min_price: Decimal | None = None,
        max_price: Decimal | None = None,
        top_k: int,
    ) -> list[dict[str, Any]]:

        if len(query_embedding) != self.dimension:
            raise ValueError(
                f"Expected embedding dimension {self.dimension}, "
                f"got {len(query_embedding)}."
            )

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if min_price is not None and min_price < 0:
            raise ValueError("min_price must be non-negative.")

        if max_price is not None and max_price < 0:
            raise ValueError("max_price must be non-negative.")

        if (
            min_price is not None
            and max_price is not None
            and min_price > max_price
        ):
            raise ValueError(
                "min_price must not exceed max_price."
            )

        conditions: list[models.Condition] = []

        if category is not None:
            conditions.append(
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=category),
                )
            )

        if min_price is not None or max_price is not None:
            conditions.append(
                models.FieldCondition(
                    key="price",
                    range=models.Range(
                        gte=(
                            float(min_price)
                            if min_price is not None
                            else None
                        ),
                        lte=(
                            float(max_price)
                            if max_price is not None
                            else None
                        ),
                    ),
                )
            )

        query_filter = (
            models.Filter(must=conditions)
            if conditions
            else None
        )

        response = await self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            using=self.vector_name,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

        results: list[dict[str, Any]] = []

        for point in response.points:
            payload = point.payload or {}

            results.append(
                {
                    "id": payload["id"],
                    "name": payload["name"],
                    "description": payload["description"],
                    "category": payload["category"],
                    "price": Decimal(str(payload["price"])),
                    "score": float(point.score),
                }
            )

        return results
