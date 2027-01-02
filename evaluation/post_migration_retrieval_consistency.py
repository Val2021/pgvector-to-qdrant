import asyncio
import json
import logging
import math

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import AsyncQdrantClient
from rich.table import Table

from app.config import settings
from app.qdrant_store import QdrantStore
from app.schemas import ProductFilters

from evaluation.retrieval_consistency import (
    load_queries,
    validate_filters,
)

from evaluation.reporting import (
    configure_logging,
    console,
    print_header,
    print_retrieval_report,
    print_success,
)


logger = logging.getLogger(__name__)


BASE_DIR = Path(__file__).resolve().parents[1]

BASELINE_PATH = (
    BASE_DIR
    / "results"
    / "baseline"
    / "retrieval_results.json"
)

OUTPUT_PATH = (
    BASE_DIR
    / "results"
    / "post_migration"
    / "retrieval_results.json"
)

SCORE_TOLERANCE = 0.000001


def load_baseline() -> dict:

    logger.info(
        "Loading pgvector retrieval baseline: %s",
        BASELINE_PATH.relative_to(BASE_DIR),
    )

    with BASELINE_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        baseline = json.load(file)

    results = baseline["results"]

    if not results:
        raise ValueError("Retrieval baseline is empty.")

    if baseline["database"] != "pgvector":
        raise ValueError("Unexpected baseline database.")

    if (
        baseline["embedding_dimension"]
        != settings.embedding_dimension
    ):
        raise ValueError("Embedding dimension mismatch.")

    if not all(result["passed"] for result in results):
        raise ValueError("Baseline contains failed queries.")

    query_ids = {
        result["query_id"]
        for result in results
    }

    if len(query_ids) != len(results):
        raise ValueError("Duplicate baseline query IDs.")

    logger.info(
        "Baseline loaded: %s queries.",
        len(results),
    )

    return baseline


def validate_query_definitions(
    baseline: dict,
) -> None:

    queries = {
        query["id"]: query
        for query in load_queries()
    }

    baseline_queries = {
        result["query_id"]: result
        for result in baseline["results"]
    }

    if set(queries) != set(baseline_queries):
        raise ValueError(
            "Query IDs differ from the baseline."
        )

    for query_id, query in queries.items():

        original = baseline_queries[query_id]

        current_filters = ProductFilters(
            **query.get("filters", {})
        )

        original_filters = ProductFilters(
            **original["filters"]
        )

        if (
            query["question"] != original["question"]
            or query["scenario"] != original["scenario"]
            or query["top_k"] != original["top_k"]
            or current_filters != original_filters
        ):

            raise ValueError(
                f"Query definition changed: {query_id}"
            )

        embedding = original["query_embedding"]

        if (
            len(embedding) != settings.embedding_dimension
            or not all(
                math.isfinite(value)
                for value in embedding
            )
            or not any(embedding)
        ):

            raise ValueError(
                f"Invalid baseline embedding: {query_id}"
            )

    logger.info(
        "All %s query definitions match the baseline.",
        len(queries),
    )


def compare_retrieval_results(
    original: list[dict],
    migrated: list[dict],
) -> dict:

    original_ids = [
        product["id"]
        for product in original
    ]

    migrated_ids = [
        product["id"]
        for product in migrated
    ]

    common_ids = (
        set(original_ids)
        & set(migrated_ids)
    )

    denominator = max(
        len(original_ids),
        len(migrated_ids),
    )

    overlap = (
        len(common_ids) / denominator
        if denominator
        else None
    )

    exact_ranking_match = (
        original_ids == migrated_ids
    )

    top_1_match = (
        original_ids[0] == migrated_ids[0]
        if original_ids and migrated_ids
        else False if denominator else None
    )

    original_scores = {
        product["id"]: product["score"]
        for product in original
    }

    migrated_scores = {
        product["id"]: product["score"]
        for product in migrated
    }

    score_differences = [
        abs(
            original_scores[product_id]
            - migrated_scores[product_id]
        )
        for product_id in sorted(common_ids)
    ]

    mean_score_difference = (
        sum(score_differences)
        / len(score_differences)
        if score_differences
        else None
    )

    max_score_difference = (
        max(score_differences)
        if score_differences
        else None
    )

    score_consistency = (
        all(
            difference <= SCORE_TOLERANCE
            for difference in score_differences
        )
        if score_differences
        else None
    )

    return {
        "baseline_product_ids": original_ids,
        "qdrant_product_ids": migrated_ids,
        "common_product_ids": sorted(common_ids),
        "missing_product_ids": sorted(
            set(original_ids) - set(migrated_ids)
        ),
        "unexpected_product_ids": sorted(
            set(migrated_ids) - set(original_ids)
        ),
        "retrieved_count_match": (
            len(original_ids) == len(migrated_ids)
        ),
        "top_k_overlap": overlap,
        "exact_ranking_match": exact_ranking_match,
        "top_1_match": top_1_match,
        "compared_scores": len(score_differences),
        "score_differences": score_differences,
        "mean_absolute_score_difference": (
            mean_score_difference
        ),
        "max_absolute_score_difference": (
            max_score_difference
        ),
        "score_consistency": score_consistency,
    }


async def evaluate_qdrant(
    baseline: dict,
) -> dict:

    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        grpc_port=6334,
        prefer_grpc=True,
        timeout=60,
    )

    results = []

    try:

        logger.info(
            "Connecting to collection: %s",
            settings.qdrant_collection,
        )

        collection = await client.get_collection(
            collection_name=settings.qdrant_collection,
        )

        logger.info(
            "Collection status: %s",
            collection.status,
        )

        store = QdrantStore(client=client)

        logger.info(
            "Reusing query embeddings from the baseline."
        )

        for original in baseline["results"]:

            query_id = original["query_id"]
            scenario = original["scenario"]
            question = original["question"]
            top_k = original["top_k"]

            query_embedding = original["query_embedding"]

            filters = ProductFilters(
                **original["filters"]
            )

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

            expected_empty = original["expected_empty"]

            empty_result = len(products) == 0

            scores = [
                product["score"]
                for product in retrieved_products
            ]

            valid_scores = all(
                math.isfinite(score)
                and -1.000001 <= score <= 1.000001
                for score in scores
            )

            passed = (
                filter_compliance
                and len(products) <= top_k
                and empty_result == expected_empty
                and len({
                    product["id"]
                    for product in products
                }) == len(products)
                and valid_scores
                and scores == sorted(
                    scores,
                    reverse=True,
                )
            )

            if not valid_scores:
                raise ValueError(
                    f"Invalid similarity scores: {query_id}"
                )

            comparison = compare_retrieval_results(
                original=original["products"],
                migrated=retrieved_products,
            )

            consistency_passed = (
                comparison["retrieved_count_match"]
                and comparison["exact_ranking_match"]
                and (
                    (
                        expected_empty
                        and empty_result
                    )
                    or (
                        comparison["top_k_overlap"] == 1.0
                        and comparison["score_consistency"]
                        is True
                    )
                )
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
                "retrieved_count": len(products),
                "filter_compliance": filter_compliance,
                "expected_empty": expected_empty,
                "empty_result": empty_result,
                "passed": passed,
                "consistency_passed": consistency_passed,
                "products": retrieved_products,
                "comparison": comparison,
            })

            overlap = comparison["top_k_overlap"]

            overlap_display = (
                f"{overlap:.1%}"
                if overlap is not None
                else "N/A"
            )

            logger.info(
                "%s | %s | Retrieved: %s | "
                "Overlap: %s | Functional: %s | "
                "Consistency: %s",
                query_id,
                scenario,
                len(products),
                overlap_display,
                "PASS" if passed else "FAIL",
                "PASS" if consistency_passed else "DIFF",
            )

    finally:

        await client.close()

        logger.info("Qdrant client closed.")

    passed_queries = sum(
        result["passed"]
        for result in results
    )

    return {
        "database": "qdrant",
        "collection": settings.qdrant_collection,
        "baseline_captured_at": baseline["captured_at"],
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "embedding_model": baseline["embedding_model"],
        "embedding_dimension": (
            baseline["embedding_dimension"]
        ),
        "summary": {
            "total_queries": len(results),
            "passed_queries": passed_queries,
            "failed_queries": (
                len(results) - passed_queries
            ),
            "unique_query_embeddings": len({
                tuple(result["query_embedding"])
                for result in baseline["results"]
            }),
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


def summarize_comparison(
    results: list[dict],
) -> dict:

    non_empty_results = [
        result
        for result in results
        if not result["expected_empty"]
    ]

    comparisons = [
        result["comparison"]
        for result in non_empty_results
    ]

    overlaps = [
        comparison["top_k_overlap"]
        if comparison["top_k_overlap"] is not None
        else 0.0
        for comparison in comparisons
    ]

    score_differences = [
        difference
        for comparison in comparisons
        for difference in comparison["score_differences"]
    ]

    return {
        "total_queries": len(results),
        "non_empty_queries": len(comparisons),
        "consistent_queries": sum(
            result["consistency_passed"]
            for result in results
        ),
        "retrieved_count_matches": sum(
            result["comparison"]["retrieved_count_match"]
            for result in results
        ),
        "mean_top_k_overlap": (
            sum(overlaps) / len(overlaps)
            if overlaps
            else None
        ),
        "minimum_top_k_overlap": (
            min(overlaps)
            if overlaps
            else None
        ),
        "exact_ranking_matches": sum(
            comparison["exact_ranking_match"]
            for comparison in comparisons
        ),
        "top_1_matches": sum(
            comparison["top_1_match"] is True
            for comparison in comparisons
        ),
        "compared_scores": len(score_differences),
        "score_tolerance": SCORE_TOLERANCE,
        "scores_within_tolerance": sum(
            difference <= SCORE_TOLERANCE
            for difference in score_differences
        ),
        "mean_absolute_score_difference": (
            sum(score_differences)
            / len(score_differences)
            if score_differences
            else None
        ),
        "max_absolute_score_difference": (
            max(score_differences)
            if score_differences
            else None
        ),
    }


def format_percentage(
    value: float | None,
) -> str:

    return (
        f"{value:.2%}"
        if value is not None
        else "N/A"
    )


def format_score_difference(
    value: float | None,
) -> str:

    return (
        f"{value:.12f}"
        if value is not None
        else "N/A"
    )


def print_comparison_report(
    report: dict,
) -> None:

    scenarios = defaultdict(list)

    for result in report["results"]:

        scenarios[result["scenario"]].append(
            result
        )

    table = Table(
        title="Retrieval Consistency by Scenario",
        header_style="bold cyan",
        border_style="dim",
        show_lines=True,
    )

    table.add_column("Scenario")
    table.add_column("Queries", justify="right")
    table.add_column("Mean overlap", justify="right")
    table.add_column("Exact ranking", justify="right")
    table.add_column("Top-1 match", justify="right")
    table.add_column("Consistent", justify="right")

    for scenario, results in scenarios.items():

        summary = summarize_comparison(results)

        non_empty = summary["non_empty_queries"]

        table.add_row(
            scenario.replace("_", " ").title(),
            str(len(results)),
            format_percentage(
                summary["mean_top_k_overlap"]
            ),
            (
                f"{summary['exact_ranking_matches']}/"
                f"{non_empty}"
                if non_empty
                else "N/A"
            ),
            (
                f"{summary['top_1_matches']}/"
                f"{non_empty}"
                if non_empty
                else "N/A"
            ),
            (
                f"{summary['consistent_queries']}/"
                f"{len(results)}"
            ),
        )

    console.print()
    console.print(table)

    summary = report["comparison_summary"]

    table = Table(
        title="Cross-Database Retrieval Consistency",
        header_style="bold cyan",
        border_style="dim",
        show_lines=True,
    )

    table.add_column("Metric")
    table.add_column("Result", justify="right")

    total = summary["total_queries"]
    non_empty = summary["non_empty_queries"]

    table.add_row(
        "Total queries",
        str(total),
    )

    table.add_row(
        "Expected non-empty queries",
        str(non_empty),
    )

    table.add_row(
        "Consistent queries",
        f"{summary['consistent_queries']}/{total}",
    )

    table.add_row(
        "Retrieved count matches",
        f"{summary['retrieved_count_matches']}/{total}",
    )

    table.add_row(
        "Mean Top-K overlap",
        format_percentage(
            summary["mean_top_k_overlap"]
        ),
    )

    table.add_row(
        "Minimum Top-K overlap",
        format_percentage(
            summary["minimum_top_k_overlap"]
        ),
    )

    table.add_row(
        "Exact ranking matches",
        f"{summary['exact_ranking_matches']}/{non_empty}",
    )

    table.add_row(
        "Top-1 matches",
        f"{summary['top_1_matches']}/{non_empty}",
    )

    table.add_row(
        "Compared scores",
        str(summary["compared_scores"]),
    )

    table.add_row(
        "Score tolerance",
        f"{SCORE_TOLERANCE:.9f}",
    )

    table.add_row(
        "Scores within tolerance",
        f"{summary['scores_within_tolerance']}/"
        f"{summary['compared_scores']}",
    )

    table.add_row(
        "Mean absolute score difference",
        format_score_difference(
            summary["mean_absolute_score_difference"]
        ),
    )

    table.add_row(
        "Maximum absolute score difference",
        format_score_difference(
            summary["max_absolute_score_difference"]
        ),
    )

    console.print()
    console.print(table)
    console.print()


def save_report(report: dict) -> None:

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )


async def main() -> None:

    print_header(
        title="Post-Migration Retrieval Evaluation",
        subtitle="PostgreSQL + pgvector vs Qdrant Cloud",
    )

    if OUTPUT_PATH.exists():

        raise FileExistsError(
            f"Evaluation report already exists: {OUTPUT_PATH}"
        )

    baseline = load_baseline()

    validate_query_definitions(baseline)

    report = await evaluate_qdrant(baseline)

    report["comparison_summary"] = (
        summarize_comparison(report["results"])
    )

    functional_passed = (
        report["summary"]["failed_queries"] == 0
    )

    consistency_passed = (
        report["comparison_summary"]["consistent_queries"]
        == report["summary"]["total_queries"]
    )

    report["functional_passed"] = functional_passed
    report["consistency_passed"] = consistency_passed

    print_retrieval_report(report)

    print_comparison_report(report)

    save_report(report)

    if not functional_passed:

        raise RuntimeError(
            "Post-migration functional validation failed. "
            f"See report: {OUTPUT_PATH}"
        )

    if not consistency_passed:

        logger.warning(
            "Functional validation passed, but retrieval "
            "differences were detected."
        )

        logger.warning(
            "Comparison report saved to: %s",
            OUTPUT_PATH.relative_to(BASE_DIR),
        )

        return

    print_success(
        message=(
            "Post-migration retrieval consistency "
            "successfully validated."
        ),
        output_path=OUTPUT_PATH.relative_to(BASE_DIR),
    )


if __name__ == "__main__":

    configure_logging()

    logging.getLogger().setLevel(logging.WARNING)

    asyncio.run(main())
