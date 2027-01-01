import asyncio
import logging

from qdrant_client import AsyncQdrantClient, models

from app.config import settings


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


async def main():
    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        grpc_port=6334,
        prefer_grpc=True,
    )

    scenarios = [
        ("Category filter", "electronics", None, None),
        ("Minimum price", None, 1000, None),
        ("Maximum price", None, None, 1500),
        ("Price range", None, 1000, 1500),
        ("Combined filters", "electronics", 1000, 1500),
        ("No matching products", "nonexistent_category", None, None),
    ]

    try:
        for name, category, min_price, max_price in scenarios:
            conditions = []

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
                            gte=min_price,
                            lte=max_price,
                        ),
                    )
                )

            payload_filter = models.Filter(must=conditions)

            count = await client.count(
                collection_name=settings.qdrant_collection,
                count_filter=payload_filter,
                exact=True,
            )

            points, _ = await client.scroll(
                collection_name=settings.qdrant_collection,
                scroll_filter=payload_filter,
                limit=5,
                with_payload=True,
                with_vectors=False,
            )

            logger.info("=" * 60)
            logger.info("Scenario: %s", name)
            logger.info("Matching points: %s", count.count)

            expected_empty = name == "No matching products"
            passed = (
                count.count == 0 and not points
                if expected_empty
                else count.count > 0 and bool(points)
            )

            for point in points:
                payload = point.payload or {}

                actual_category = payload.get("category")
                actual_price = payload.get("price")

                valid = isinstance(actual_price, (int, float))

                if category is not None:
                    valid = valid and actual_category == category

                if min_price is not None:
                    valid = valid and actual_price >= min_price

                if max_price is not None:
                    valid = valid and actual_price <= max_price

                passed = passed and valid

                logger.info(
                    "Product ID: %s | Category: %s | Price: %s | Valid: %s",
                    payload.get("id"),
                    actual_category,
                    actual_price,
                    valid,
                )

            logger.info(
                "Validation: %s",
                "PASSED" if passed else "FAILED",
            )

            if not passed:
                raise RuntimeError(
                    f"Filter validation failed: {name}"
                )

        logger.info("=" * 60)
        logger.info("All filter scenarios passed successfully.")

    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
