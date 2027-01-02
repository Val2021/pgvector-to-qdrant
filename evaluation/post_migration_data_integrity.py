import asyncio
import json
import logging

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

from qdrant_client import AsyncQdrantClient
from rich.table import Table

from app.config import settings

from evaluation.reporting import (
    configure_logging,
    console,
    print_header,
    print_data_integrity_report,
    print_success,
)


logger = logging.getLogger(__name__)


BASE_DIR = Path(__file__).resolve().parents[1]

BASELINE_PATH = (
    BASE_DIR
    / "results"
    / "baseline"
    / "data_integrity.json"
)

OUTPUT_PATH = (
    BASE_DIR
    / "results"
    / "post_migration"
    / "data_integrity.json"
)

BATCH_SIZE = 100

VECTOR_SIMILARITY_THRESHOLD = 0.999999


def load_baseline() -> dict:

    logger.info(
        "Loading pgvector baseline: %s",
        BASELINE_PATH.relative_to(BASE_DIR),
    )

    with BASELINE_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        baseline = json.load(file)

    products = baseline["products"]

    if not products:
        raise RuntimeError("Baseline is empty.")

    if len({product["id"] for product in products}) != len(products):
        raise RuntimeError("Baseline contains duplicate IDs.")

    if (
        baseline["summary"]["expected_dimension"]
        != settings.embedding_dimension
    ):
        raise RuntimeError("Baseline dimension mismatch.")

    logger.info(
        "Baseline loaded: %s products.",
        len(products),
    )

    return baseline


async def capture_qdrant_data() -> dict:

    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        grpc_port=6334,
        prefer_grpc=True,
        timeout=60,
    )

    products = []

    missing_embeddings = 0
    invalid_dimensions = 0
    invalid_vectors = 0
    invalid_product_ids = 0

    offset = None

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

        count_result = await client.count(
            collection_name=settings.qdrant_collection,
            exact=True,
        )

        expected_count = count_result.count

        logger.info(
            "Collection contains %s points.",
            expected_count,
        )

        while True:

            points, next_offset = await client.scroll(
                collection_name=settings.qdrant_collection,
                limit=BATCH_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=[settings.qdrant_vector_name],
            )

            for point in points:

                payload = point.payload or {}

                product_id = payload.get("id")

                if type(product_id) is not int:
                    invalid_product_ids += 1
                    product_id = None

                embedding = (
                    point.vector.get(
                        settings.qdrant_vector_name
                    )
                    if isinstance(point.vector, dict)
                    else None
                )

                vector = None
                dimension = None

                if embedding is None:

                    missing_embeddings += 1

                else:

                    array = np.asarray(
                        embedding,
                        dtype=np.float64,
                    )

                    dimension = (
                        len(array)
                        if array.ndim == 1
                        else None
                    )

                    if dimension != settings.embedding_dimension:
                        invalid_dimensions += 1

                    if (
                        array.ndim != 1
                        or not np.isfinite(array).all()
                        or np.linalg.norm(array) == 0
                    ):
                        invalid_vectors += 1

                    else:
                        vector = array.tolist()

                products.append({
                    "id": product_id,
                    "qdrant_point_id": str(point.id),
                    "name": payload.get("name"),
                    "description": payload.get("description"),
                    "category": payload.get("category"),
                    "price": payload.get("price"),
                    "embedding": vector,
                    "embedding_dimension": dimension,
                })

            logger.info(
                "Retrieved %s/%s products.",
                len(products),
                expected_count,
            )

            if next_offset is None:
                break

            offset = next_offset

    finally:

        await client.close()

        logger.info("Qdrant client closed.")

    products.sort(
        key=lambda product: (
            product["id"] is None,
            product["id"] or 0,
        )
    )

    return {
        "database": "qdrant",
        "collection": settings.qdrant_collection,
        "captured_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "summary": {
            "total_products": len(products),
            "collection_points": expected_count,
            "embedded_products": (
                len(products) - missing_embeddings
            ),
            "missing_embeddings": missing_embeddings,
            "expected_dimension": (
                settings.embedding_dimension
            ),
            "invalid_dimensions": invalid_dimensions,
            "invalid_vectors": invalid_vectors,
            "invalid_product_ids": invalid_product_ids,
            "unique_ids": len({
                product["id"]
                for product in products
                if product["id"] is not None
            }),
        },
        "products": products,
    }


def cosine_similarity(
    original: list[float],
    migrated: list[float],
) -> float:

    a = np.asarray(
        original,
        dtype=np.float64,
    )

    b = np.asarray(
        migrated,
        dtype=np.float64,
    )

    if (
        a.ndim != 1
        or b.ndim != 1
        or a.shape != b.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid vectors for comparison.")

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:
        raise ValueError("Cannot compare zero vectors.")

    similarity = np.dot(a, b) / denominator

    return float(
        np.clip(similarity, -1.0, 1.0)
    )


def compare_prices(
    original: str,
    migrated: object,
) -> bool:

    if type(migrated) not in (int, float):
        return False

    try:

        original_price = Decimal(original)
        migrated_price = Decimal(str(migrated))

        return (
            original_price.is_finite()
            and migrated_price.is_finite()
            and original_price == migrated_price
        )

    except (InvalidOperation, ValueError, TypeError):

        return False


def compare_datasets(
    baseline: dict,
    migrated: dict,
) -> dict:

    original_products = {
        product["id"]: product
        for product in baseline["products"]
    }

    migrated_products = {
        product["id"]: product
        for product in migrated["products"]
        if product["id"] is not None
    }

    original_ids = set(original_products)
    migrated_ids = set(migrated_products)

    missing_ids = sorted(
        original_ids - migrated_ids
    )

    unexpected_ids = sorted(
        migrated_ids - original_ids
    )

    common_ids = sorted(
        original_ids & migrated_ids
    )

    metadata_mismatches = []
    price_mismatches = []
    vector_mismatches = []

    similarities = []

    logger.info(
        "Comparing %s matching product IDs.",
        len(common_ids),
    )

    for product_id in common_ids:

        original = original_products[product_id]
        current = migrated_products[product_id]

        different_fields = []

        for field in (
            "name",
            "description",
            "category",
        ):

            if original[field] != current[field]:

                different_fields.append(field)

        if different_fields:

            metadata_mismatches.append({
                "id": product_id,
                "fields": different_fields,
            })

        if not compare_prices(
            original["price"],
            current["price"],
        ):

            price_mismatches.append({
                "id": product_id,
                "original": original["price"],
                "migrated": current["price"],
            })

        original_vector = original["embedding"]
        migrated_vector = current["embedding"]

        if (
            original_vector is None
            or migrated_vector is None
        ):

            vector_mismatches.append({
                "id": product_id,
                "reason": "Missing or invalid embedding",
            })

            continue

        try:

            similarity = cosine_similarity(
                original_vector,
                migrated_vector,
            )

        except ValueError as exc:

            vector_mismatches.append({
                "id": product_id,
                "reason": str(exc),
            })

            continue

        similarities.append(similarity)

        if similarity < VECTOR_SIMILARITY_THRESHOLD:

            vector_mismatches.append({
                "id": product_id,
                "cosine_similarity": similarity,
            })

    return {
        "baseline_products": len(original_products),
        "migrated_products": len(migrated["products"]),
        "matched_products": len(common_ids),
        "missing_product_ids": missing_ids,
        "unexpected_product_ids": unexpected_ids,
        "metadata_mismatches": metadata_mismatches,
        "price_mismatches": price_mismatches,
        "vector_mismatches": vector_mismatches,
        "compared_vectors": len(similarities),
        "vector_similarity_threshold": (
            VECTOR_SIMILARITY_THRESHOLD
        ),
        "minimum_cosine_similarity": (
            min(similarities)
            if similarities
            else None
        ),
        "mean_cosine_similarity": (
            float(np.mean(similarities))
            if similarities
            else None
        ),
    }


def print_comparison_report(
    comparison: dict,
) -> None:

    table = Table(
        title="Cross-Database Data Consistency",
        header_style="bold cyan",
        border_style="dim",
        show_lines=True,
    )

    table.add_column("Metric")

    table.add_column(
        "Result",
        justify="right",
    )

    table.add_row(
        "Baseline products",
        str(comparison["baseline_products"]),
    )

    table.add_row(
        "Migrated products",
        str(comparison["migrated_products"]),
    )

    table.add_row(
        "Matched product IDs",
        str(comparison["matched_products"]),
    )

    checks = {
        "Missing product IDs": "missing_product_ids",
        "Unexpected product IDs": "unexpected_product_ids",
        "Metadata mismatches": "metadata_mismatches",
        "Price mismatches": "price_mismatches",
        "Vector mismatches": "vector_mismatches",
    }

    for label, key in checks.items():

        count = len(comparison[key])

        color = "green" if count == 0 else "red"

        table.add_row(
            label,
            f"[{color}]{count}[/]",
        )

    table.add_row(
        "Compared vectors",
        str(comparison["compared_vectors"]),
    )

    table.add_row(
        "Vector similarity threshold",
        f"{VECTOR_SIMILARITY_THRESHOLD:.9f}",
    )

    for label, key in (
        (
            "Minimum cosine similarity",
            "minimum_cosine_similarity",
        ),
        (
            "Mean cosine similarity",
            "mean_cosine_similarity",
        ),
    ):

        value = comparison[key]

        table.add_row(
            label,
            f"{value:.12f}"
            if value is not None
            else "N/A",
        )

    console.print()
    console.print(table)
    console.print()


def validate_results(
    migrated: dict,
    comparison: dict,
) -> bool:

    summary = migrated["summary"]

    internal_integrity = (
        summary["total_products"] > 0
        and summary["total_products"]
        == summary["collection_points"]
        and summary["missing_embeddings"] == 0
        and summary["invalid_dimensions"] == 0
        and summary["invalid_vectors"] == 0
        and summary["invalid_product_ids"] == 0
        and summary["unique_ids"]
        == summary["total_products"]
    )

    cross_database_consistency = (
        comparison["baseline_products"]
        == comparison["migrated_products"]
        == comparison["matched_products"]
        == comparison["compared_vectors"]
        and not comparison["missing_product_ids"]
        and not comparison["unexpected_product_ids"]
        and not comparison["metadata_mismatches"]
        and not comparison["price_mismatches"]
        and not comparison["vector_mismatches"]
    )

    return (
        internal_integrity
        and cross_database_consistency
    )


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
        title="Post-Migration Data Integrity Evaluation",
        subtitle="PostgreSQL + pgvector vs Qdrant Cloud",
    )

    if OUTPUT_PATH.exists():

        raise FileExistsError(
            f"Evaluation report already exists: {OUTPUT_PATH}"
        )

    baseline = load_baseline()

    migrated = await capture_qdrant_data()

    print_data_integrity_report(migrated)

    comparison = compare_datasets(
        baseline=baseline,
        migrated=migrated,
    )

    print_comparison_report(comparison)

    passed = validate_results(
        migrated=migrated,
        comparison=comparison,
    )

    report = {
        "baseline_captured_at": baseline["captured_at"],
        "evaluated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "database": migrated["database"],
        "collection": migrated["collection"],
        "summary": migrated["summary"],
        "comparison": comparison,
        "passed": passed,
    }

    save_report(report)

    if not passed:

        raise RuntimeError(
            "Post-migration data integrity validation failed. "
            f"See report: {OUTPUT_PATH}"
        )

    print_success(
        message=(
            "Post-migration data integrity "
            "successfully validated."
        ),
        output_path=OUTPUT_PATH.relative_to(BASE_DIR),
    )


if __name__ == "__main__":

    configure_logging()

    asyncio.run(main())
