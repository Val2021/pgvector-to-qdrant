from typing import Any
from uuid import uuid5, NAMESPACE_URL

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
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

    # Ensure the extension exists before configuring the pool.
    async with await psycopg.AsyncConnection.connect(
        conninfo,
        autocommit=True,
    ) as conn:

        await conn.execute(
            "CREATE EXTENSION IF NOT EXISTS vector"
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

    async def initialize(self) -> None:

        async with self.pool.connection() as conn:

            await conn.execute(
                sql.SQL("""
                    CREATE TABLE IF NOT EXISTS documents (
                        id UUID PRIMARY KEY,
                        content TEXT NOT NULL,
                        embedding VECTOR({dimension}) NOT NULL,
                        metadata JSONB NOT NULL
                    )
                """).format(
                    dimension=sql.Literal(
                        self.embedding_dimension
                    )
                )
            )

            await conn.execute("""
                CREATE INDEX IF NOT EXISTS
                    documents_embedding_hnsw_idx
                ON documents
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 100)
            """)

            await conn.execute("""
                CREATE INDEX IF NOT EXISTS
                    documents_source_idx
                ON documents ((metadata->>'source'))
            """)

    async def insert_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> int:

        if len(documents) != len(embeddings):
            raise ValueError(
                "Documents and embeddings must have the same length."
            )

        records = []

        for document, embedding in zip(
            documents,
            embeddings,
        ):

            if len(embedding) != self.embedding_dimension:
                raise ValueError(
                    "Invalid embedding dimension."
                )

            metadata = document["metadata"]

            document_id = uuid5(
                NAMESPACE_URL,
                f"{metadata['source']}:{metadata['chunk_id']}",
            )

            records.append(
                (
                    document_id,
                    document["text"],
                    embedding,
                    Jsonb(metadata),
                )
            )

        async with self.pool.connection() as conn:

            async with conn.cursor() as cursor:

                await cursor.executemany("""
                    INSERT INTO documents (
                        id,
                        content,
                        embedding,
                        metadata
                    )
                    VALUES (%s, %s, %s::vector, %s)

                    ON CONFLICT (id)
                    DO UPDATE SET
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding,
                        metadata = EXCLUDED.metadata
                """, records)

        return len(records)

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = settings.retrieval_top_k,
    ) -> list[dict[str, Any]]:

        if len(query_embedding) != self.embedding_dimension:
            raise ValueError(
                "Invalid query embedding dimension."
            )

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        async with self.pool.connection() as conn:

            async with conn.cursor() as cursor:

                await cursor.execute("""
                    SELECT
                        id,
                        content,
                        metadata,
                        1 - (
                            embedding <=> %s::vector
                        ) AS score
                    FROM documents
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """, (
                    query_embedding,
                    query_embedding,
                    top_k,
                ))

                return await cursor.fetchall()

    async def count(self) -> int:

        async with self.pool.connection() as conn:

            cursor = await conn.execute("""
                SELECT COUNT(*) AS total
                FROM documents
            """)

            result = await cursor.fetchone()

            return result["total"]

    async def get_existing_chunk_ids(
        self,
        source: str,
    ) -> set[int]:

        async with self.pool.connection() as conn:

            cursor = await conn.execute("""
                SELECT
                    (metadata->>'chunk_id')::int AS chunk_id
                FROM documents
                WHERE metadata->>'source' = %s
            """, (source,))

            results = await cursor.fetchall()

            return {
                row["chunk_id"]
                for row in results
            }
