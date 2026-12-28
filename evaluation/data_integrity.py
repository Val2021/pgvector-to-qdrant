import asyncio
import json

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psycopg

from psycopg.rows import dict_row
from pgvector.psycopg import register_vector_async
from evaluation.reporting import (
    configure_logging,
    print_header,
    print_data_integrity_report,
    print_success,
)

from app.config import settings


BASE_DIR = Path(__file__).resolve().parents[1]

BASELINE_PATH = (
    BASE_DIR
    / "results"
    / "baseline"
    / "data_integrity.json"
)


async def capture_pgvector_baseline() -> dict:

    async with await psycopg.AsyncConnection.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        password=settings.postgres_password,
        dbname=settings.postgres_db,
        row_factory=dict_row,
    ) as conn:

        await register_vector_async(conn)

        async with conn.cursor() as cursor:

            await cursor.execute("""
                SELECT
                    id,
                    name,
                    description,
                    category,
                    price,
                    embedding
                FROM products
                ORDER BY id
            """)

            rows = await cursor.fetchall()

    products = []
    missing_embeddings = 0
    invalid_dimensions = 0
    invalid_vectors = 0

    for row in rows:

        embedding = row["embedding"]

        if embedding is None:

            missing_embeddings += 1
            vector = None
            dimension = None

        else:

            embedding_array = np.asarray(
                embedding.to_numpy(),
                dtype=np.float32,
            )

            vector = embedding_array.tolist()
            dimension = len(vector)

            if dimension != settings.embedding_dimension:
                invalid_dimensions += 1

            if (
                not np.isfinite(embedding_array).all()
                or np.linalg.norm(embedding_array) == 0
            ):
                invalid_vectors += 1

        products.append({
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "category": row["category"],
            "price": str(row["price"]),
            "embedding": vector,
            "embedding_dimension": dimension,
        })

    return {
        "database": "pgvector",
        "captured_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "summary": {
            "total_products": len(products),
            "embedded_products": (
                len(products) - missing_embeddings
            ),
            "missing_embeddings": missing_embeddings,
            "expected_dimension": (
                settings.embedding_dimension
            ),
            "invalid_dimensions": invalid_dimensions,
            "invalid_vectors": invalid_vectors,
            "unique_ids": len({
                product["id"]
                for product in products
            }),
        },
        "products": products,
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

async def main() -> None:

    print_header(
        title="Data Integrity Evaluation",
        subtitle="PostgreSQL + pgvector",
    )

    baseline = await capture_pgvector_baseline()

    summary = baseline["summary"]

    print_data_integrity_report(baseline)

    if (
        summary["total_products"] == 0
        or summary["missing_embeddings"] > 0
        or summary["invalid_dimensions"] > 0
        or summary["invalid_vectors"] > 0
        or summary["unique_ids"] != summary["total_products"]
    ):
        raise RuntimeError(
            "Data integrity validation failed."
        )

    save_baseline(baseline)

    print_success(
        message="Pgvector data integrity baseline successfully captured.",
        output_path=BASELINE_PATH.relative_to(BASE_DIR),
    )

if __name__ == "__main__":

    configure_logging()

    asyncio.run(main())
