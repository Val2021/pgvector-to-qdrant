from decimal import Decimal

import httpx
import pytest
import pytest_asyncio
from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient

from app.config import settings
from app.embeddings import EmbeddingService
from app.qdrant_store import QdrantStore
from app.retriever import Retriever
from app.schemas import ProductFilters


@pytest_asyncio.fixture
async def retriever():

    qdrant_client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        grpc_port=6334,
        prefer_grpc=True,
        timeout=60,
    )

    try:

        async with httpx.AsyncClient() as client:

            embedding_service = EmbeddingService(
                client=client,
            )

            store = QdrantStore(client=qdrant_client)

            yield Retriever(
                store=store,
                embedding_service=embedding_service,
            )

    finally:
        await qdrant_client.close()


@pytest.mark.asyncio
async def test_semantic_search(retriever):

    results = await retriever.retrieve(
        query="Find a laptop suitable for remote work.",
        top_k=5,
    )

    assert len(results) == 5

    required_fields = {
        "id",
        "name",
        "description",
        "category",
        "price",
        "score",
    }

    assert all(
        required_fields.issubset(product)
        for product in results
    )

    assert len({
        product["id"] for product in results
    }) == len(results)

    scores = [
        product["score"] for product in results
    ]

    assert all(
        -1.000001 <= score <= 1.000001
        for score in scores
    )

    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_category_filter(retriever):

    results = await retriever.retrieve(
        query="Equipment suitable for remote work.",
        top_k=5,
        filters=ProductFilters(
            category="electronics",
        ),
    )

    assert 0 < len(results) <= 5

    assert all(
        product["category"] == "electronics"
        for product in results
    )


@pytest.mark.asyncio
async def test_max_price_filter(retriever):

    max_price = Decimal("500.00")

    results = await retriever.retrieve(
        query="Useful equipment for a home office.",
        top_k=5,
        filters=ProductFilters(
            max_price=max_price,
        ),
    )

    assert 0 < len(results) <= 5

    assert all(
        product["price"] <= max_price
        for product in results
    )


@pytest.mark.asyncio
async def test_price_range_filter(retriever):

    min_price = Decimal("100.00")
    max_price = Decimal("500.00")

    results = await retriever.retrieve(
        query="Equipment for everyday use.",
        top_k=5,
        filters=ProductFilters(
            min_price=min_price,
            max_price=max_price,
        ),
    )

    assert 0 < len(results) <= 5

    assert all(
        min_price <= product["price"] <= max_price
        for product in results
    )


@pytest.mark.asyncio
async def test_combined_filters(retriever):

    max_price = Decimal("1500.00")

    results = await retriever.retrieve(
        query="Find a laptop suitable for remote work.",
        top_k=5,
        filters=ProductFilters(
            category="electronics",
            max_price=max_price,
        ),
    )

    assert 0 < len(results) <= 5

    assert all(
        product["category"] == "electronics"
        and product["price"] <= max_price
        for product in results
    )


@pytest.mark.asyncio
async def test_no_matching_products(retriever):

    results = await retriever.retrieve(
        query="Find a product.",
        top_k=5,
        filters=ProductFilters(
            category="nonexistent_category",
        ),
    )

    assert results == []


@pytest.mark.asyncio
async def test_empty_query(retriever):

    with pytest.raises(
        ValueError,
        match="Query cannot be empty.",
    ):
        await retriever.retrieve(
            query="   ",
        )


@pytest.mark.asyncio
async def test_invalid_top_k(retriever):

    with pytest.raises(
        ValueError,
        match="top_k must be positive.",
    ):
        await retriever.retrieve(
            query="Find a laptop.",
            top_k=0,
        )


def test_invalid_price_range():

    with pytest.raises(ValidationError):

        ProductFilters(
            min_price=Decimal("500.00"),
            max_price=Decimal("100.00"),
        )
