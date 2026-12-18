import asyncio
import logging

import httpx
import psycopg
import numpy as np

from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row

from app.config import settings
from app.embeddings import EmbeddingService


logger = logging.getLogger(__name__)

BATCH_SIZE = 32


async def embed_products() -> None:
    async with await psycopg.AsyncConnection.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        password=settings.postgres_password,
        dbname=settings.postgres_db,
        row_factory=dict_row,
        autocommit=True,
    ) as conn:

        await register_vector_async(conn)

        async with httpx.AsyncClient() as client:

            embedding_service = EmbeddingService(
                client=client,
                batch_size=BATCH_SIZE,
            )

            total_processed = 0

            while True:
                async with conn.cursor() as cursor:
                    await cursor.execute(
                        """
                        SELECT id, name, description
                        FROM products
                        WHERE embedding IS NULL
                        ORDER BY id
                        LIMIT %s
                        """,
                        (BATCH_SIZE,),
                    )

                    products = await cursor.fetchall()

                if not products:
                    break

                texts = [
                    f"{product['name']}. "
                    f"{product['description']}"
                    for product in products
                ]

                embeddings = (
                    await embedding_service.embed_documents(texts)
                )

                records = [
                    (
                        np.asarray(embedding, dtype=np.float32),
                        product["id"],
                    )
                    for product, embedding in zip(
                        products,
                        embeddings,
                        strict=True,
                    )
                ]

                async with conn.transaction():
                    async with conn.cursor() as cursor:
                        await cursor.executemany(
                            """
                            UPDATE products
                            SET embedding = %s
                            WHERE id = %s
                              AND embedding IS NULL
                            """,
                            records,
                        )

                        total_processed += cursor.rowcount

                logger.info(
                    "Processed products: %d",
                    total_processed,
                )

            logger.info(
                "Embedding generation completed. "
                "Total products processed: %d",
                total_processed,
            )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    asyncio.run(embed_products())
