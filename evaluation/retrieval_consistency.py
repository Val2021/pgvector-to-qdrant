import asyncio
import json
import logging

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import httpx

from app.config import settings
from app.embeddings import EmbeddingService
from app.pgvector_store import PgvectorStore, create_pool
from app.schemas import ProductFilters


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]

QUERIES_PATH = (
    BASE_DIR
    / "evaluation"
    / "queries.jsonl"
)

BASELINE_PATH = (
    BASE_DIR
    / "results"
    / "baseline"
    / "retrieval_results.json"
)


def load_queries() -> list[dict]:

    with QUERIES_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        queries = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not queries:
        raise ValueError(
            "Evaluation queries cannot be empty."
        )

    query_ids = {
        query["id"]
        for query in queries
    }

    if len(query_ids) != len(queries):
        raise ValueError(
            "Duplicate evaluation query IDs."
        )

    return queries


def validate_filters(
    products: list[dict],
    filters: ProductFilters,
) -> bool:

    for product in products:

        if (
            filters.category is not None
            and product["category"] != filters.category
        ):
            return False

        price = Decimal(str(product["price"]))

        if (
            filters.min_price is not None
            and price < filters.min_price
        ):
            return False

        if (
            filters.max_price is not None
            and price > filters.max_price
        ):
            return False

    return True


async def capture_pgvector_baseline() -> dict:

    queries = load_queries()

    results = []
    embedding_cache = {}

    pool = await create_pool()

    async with (
        pool,
        httpx.AsyncClient() as embedding_client,
    ):

        await pool.wait()

        store = PgvectorStore(pool=pool)

        embedding_service = EmbeddingService(
            client=embedding_client,
        )

        for query in queries:

            query_id = query["id"]
            question = query["question"]
            top_k = query["top_k"]
            scenario = query["scenario"]

            filters = ProductFilters(
                **query.get("filters", {})
            )

            if not question.strip():
                raise ValueError(
                    f"Empty question: {query_id}"
                )

            if not 1 <= top_k <= 20:
                raise ValueError(
                    f"Invalid top_k: {query_id}"
                )

            if question not in embedding_cache:

                embedding_cache[question] = (
                    await embedding_service.embed_query(
                        question
                    )
                )

            query_embedding = embedding_cache[question]

            products = await store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                category=filters.category,
                min_price=filters.min_price,
                max_price=filters.max_price,
            )

            filter_compliance = validate_filters(
                products=products,
                filters=filters,
            )

            retrieved_products = [
                {
                    "rank": rank,
                    "id": product["id"],
                    "name": product["name"],
                    "category": product["category"],
                    "price": str(product["price"]),
                    "score": float(product["score"]),
                }
                for rank, product in enumerate(
                    products,
                    start=1,
                )
            ]

            expected_empty = (
                scenario == "no_matching_products"
            )

            empty_result = len(products) == 0

            passed = (
                filter_compliance
                and len(products) <= top_k
                and empty_result == expected_empty
                and len({
                    product["id"]
                    for product in products
                }) == len(products)
            )

            results.append({
                "query_id": query_id,
                "scenario": scenario,
                "question": question,
                "top_k": top_k,
                "filters": filters.model_dump(
                    mode="json",
                    exclude_none=True,
                ),
                "query_embedding": query_embedding,
                "retrieved_count": len(products),
                "filter_compliance": filter_compliance,
                "expected_empty": expected_empty,
                "empty_result": empty_result,
                "passed": passed,
                "products": retrieved_products,
            })

            logger.info(
                "%s | %s | Retrieved: %d | "
                "Filters: %s | Status: %s",
                query_id,
                scenario,
                len(products),
                filter_compliance,
                "PASS" if passed else "FAIL",
            )

    passed_queries = sum(
        result["passed"]
        for result in results
    )

    return {
        "database": "pgvector",
        "captured_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "embedding_model": settings.embedding_model,
        "embedding_dimension": settings.embedding_dimension,
        "summary": {
            "total_queries": len(results),
            "passed_queries": passed_queries,
            "failed_queries": len(results) - passed_queries,
            "unique_query_embeddings": len(embedding_cache),
            "filter_violations": sum(
                not result["filter_compliance"]
                for result in results
            ),
            "expected_empty_queries": sum(
                result["expected_empty"]
                for result in results
            ),
            "correct_empty_results": sum(
                result["expected_empty"]
                and result["empty_result"]
                for result in results
            ),
        },
        "results": results,
    }


def save_baseline(baseline: dict) -> None:

    BASELINE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with BASELINE_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            baseline,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    logger.info(
        "Baseline saved to: %s",
        BASELINE_PATH,
    )


async def main() -> None:

    logger.info(
        "Starting pgvector retrieval consistency evaluation."
    )

    if BASELINE_PATH.exists():
        raise FileExistsError(
            f"Baseline already exists: {BASELINE_PATH}"
        )

    baseline = await capture_pgvector_baseline()

    summary = baseline["summary"]

    logger.info(
        "Total queries: %d",
        summary["total_queries"],
    )

    logger.info(
        "Passed queries: %d",
        summary["passed_queries"],
    )

    logger.info(
        "Failed queries: %d",
        summary["failed_queries"],
    )

    logger.info(
        "Unique query embeddings: %d",
        summary["unique_query_embeddings"],
    )

    logger.info(
        "Filter violations: %d",
        summary["filter_violations"],
    )

    logger.info(
        "Correct empty results: %d/%d",
        summary["correct_empty_results"],
        summary["expected_empty_queries"],
    )

    if summary["failed_queries"] > 0:

        raise RuntimeError(
            "Retrieval baseline validation failed."
        )

    save_baseline(baseline)

    logger.info(
        "Pgvector retrieval baseline successfully captured."
    )


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    asyncio.run(main())
