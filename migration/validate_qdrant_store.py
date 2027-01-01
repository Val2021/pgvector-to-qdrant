import asyncio
import json
import logging

from decimal import Decimal
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from app.config import settings
from app.qdrant_store import QdrantStore
from app.retriever import VectorStore


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)

BASELINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "baseline"
    / "retrieval_results.json"
)


def load_query_embedding() -> list[float]:
    with BASELINE_PATH.open(encoding="utf-8") as file:
        baseline = json.load(file)

    results = (
        baseline
        if isinstance(baseline, list)
        else baseline["results"]
    )

    query = next(
        result
        for result in results
        if result["query_id"] == "Q01"
    )

    logger.info("Baseline query: %s", query["question"])

    embedding = query["query_embedding"]

    logger.info("Embedding dimension: %s", len(embedding))

    return embedding


async def main() -> None:
    query_embedding = load_query_embedding()

    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        grpc_port=6334,
        prefer_grpc=True,
    )

    store: VectorStore = QdrantStore(client=client)

    scenarios = [
        ("Dense search", None, None, None),
        ("Category filter", "electronics", None, None),
        ("Minimum price", None, Decimal("1000"), None),
        ("Maximum price", None, None, Decimal("1500")),
        (
            "Combined filters",
            "electronics",
            Decimal("1000"),
            Decimal("1500"),
        ),
        (
            "No matching products",
            "nonexistent_category",
            None,
            None,
        ),
    ]

    required_fields = {
        "id",
        "name",
        "description",
        "category",
        "price",
        "score",
    }

    top_k = 5

    try:
        for name, category, min_price, max_price in scenarios:
            logger.info("=" * 60)
            logger.info("Scenario: %s", name)

            products = await store.search(
                query_embedding=query_embedding,
                category=category,
                min_price=min_price,
                max_price=max_price,
                top_k=top_k,
            )

            logger.info("Retrieved products: %s", len(products))

            expected_empty = name == "No matching products"

            passed = (
                len(products) == 0
                if expected_empty
                else 0 < len(products) <= top_k
            )

            product_ids: set[int] = set()

            for rank, product in enumerate(products, start=1):
                valid = required_fields.issubset(product)

                if not valid:
                    raise RuntimeError(
                        f"Missing fields: "
                        f"{required_fields - product.keys()}"
                    )

                valid = (
                    isinstance(product["id"], int)
                    and isinstance(product["price"], Decimal)
                    and isinstance(product["score"], float)
                    and all(
                        isinstance(product[field], str)
                        for field in (
                            "name",
                            "description",
                            "category",
                        )
                    )
                )

                if category is not None:
                    valid = (
                        valid
                        and product["category"] == category
                    )

                if min_price is not None:
                    valid = (
                        valid
                        and product["price"] >= min_price
                    )

                if max_price is not None:
                    valid = (
                        valid
                        and product["price"] <= max_price
                    )

                if product["id"] in product_ids:
                    valid = False

                product_ids.add(product["id"])

                passed = passed and valid

                logger.info(
                    "Rank: %s | ID: %s | Name: %s | "
                    "Category: %s | Price: %s | "
                    "Score: %.6f | Valid: %s",
                    rank,
                    product["id"],
                    product["name"],
                    product["category"],
                    product["price"],
                    product["score"],
                    valid,
                )

            logger.info(
                "Validation: %s",
                "PASSED" if passed else "FAILED",
            )

            if not passed:
                raise RuntimeError(
                    f"QdrantStore validation failed: {name}"
                )

        logger.info("=" * 60)
        logger.info(
            "All QdrantStore scenarios passed successfully."
        )

    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
