from typing import Any
from decimal import Decimal

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pgvector.psycopg import register_vector_async
from psycopg.conninfo import make_conninfo

from app.config import settings

async def configure_connection(
    conn: psycopg.AsyncConnection,
) -> None:

    await register_vector_async(conn)
    await conn.commit()


async def create_pool() -> AsyncConnectionPool:

    conninfo = make_conninfo(
        host=settings.postgres_host,
        port=settings.postgres_port,
        user=settings.postgres_user,
        password=settings.postgres_password,
        dbname=settings.postgres_db,
    )

    return AsyncConnectionPool(
        conninfo=conninfo,
        min_size=2,
        max_size=10,
        timeout=30.0,
        kwargs={"row_factory": dict_row},
        configure=configure_connection,
        open=False,
    )

class PgvectorStore:
    def __init__(self,pool: AsyncConnectionPool,) -> None:
        self.pool = pool
        self.embedding_dimension = settings.embedding_dimension

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = settings.retrieval_top_k,
        *,
        category: str | None = None,
        min_price: Decimal | None = None,
        max_price: Decimal | None = None,
    ) -> list[dict[str, Any]]:

        if len(query_embedding) != self.embedding_dimension:
            raise ValueError(
                "Invalid query embedding dimension."
            )

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if min_price is not None and min_price < 0:
            raise ValueError("min_price cannot be negative.")

        if max_price is not None and max_price < 0:
            raise ValueError("max_price cannot be negative.")

        if (
            min_price is not None
            and max_price is not None
            and min_price > max_price
        ):
            raise ValueError(
                "min_price cannot be greater than max_price."
            )

        conditions = [
            sql.SQL("embedding IS NOT NULL")
        ]

        params: list[Any] = [query_embedding]

        if min_price is not None:
            conditions.append(
                sql.SQL("price >= %s")
            )
            params.append(min_price)

        if max_price is not None:
            conditions.append(
                sql.SQL("price <= %s")
            )
            params.append(max_price)

        if category is not None:
            conditions.append(
                sql.SQL("category = %s")
            )
            params.append(category)

        query = sql.SQL("""
            SELECT
                id,
                name,
                description,
                category,
                price,
                1 - (
                    embedding <=> %s::vector
                ) AS score
            FROM products
            WHERE {conditions}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """).format(
            conditions=sql.SQL(" AND ").join(
                conditions
            )
        )

        params.extend([
            query_embedding,
            top_k,
        ])

        async with self.pool.connection() as conn:

            async with conn.cursor() as cursor:

                await cursor.execute(
                    query,
                    params,
                )

                return await cursor.fetchall()

    async def count(self) -> int:

        async with self.pool.connection() as conn:

            cursor = await conn.execute("""
                SELECT COUNT(*) AS total
                FROM products
                WHERE embedding IS NOT NULL
            """)

            result = await cursor.fetchone()

            return result["total"]
