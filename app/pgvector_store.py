from typing import Any
from uuid import uuid5, NAMESPACE_URL

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pgvector.psycopg import register_vector

from app.config import settings


class PgvectorStore:
    def __init__(self) -> None:
        self.embedding_dimension = settings.embedding_dimension

    def _connect(self):
        return psycopg.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            user=settings.postgres_user,
            password=settings.postgres_password,
            dbname=settings.postgres_db,
            row_factory=dict_row,
        )

    def initialize(self) -> None:

        with self._connect() as conn:

            conn.execute(
                "CREATE EXTENSION IF NOT EXISTS vector"
            )

            conn.execute(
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

            conn.execute("""
                CREATE INDEX IF NOT EXISTS
                    documents_embedding_hnsw_idx
                ON documents
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 100)
            """)

    def insert_documents(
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

        with self._connect() as conn:

            register_vector(conn)

            with conn.cursor() as cursor:

                cursor.executemany("""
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

    def search(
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

        with self._connect() as conn:

            register_vector(conn)

            with conn.cursor() as cursor:

                cursor.execute("""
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

                return cursor.fetchall()

    def count(self) -> int:

        with self._connect() as conn:

            result = conn.execute("""
                SELECT COUNT(*) AS total
                FROM documents
            """).fetchone()

            return result["total"]

    def get_existing_chunk_ids(
        self,
        source: str,
    ) -> set[int]:

        with self._connect() as conn:

            results = conn.execute("""
                SELECT
                    (metadata->>'chunk_id')::int AS chunk_id
                FROM documents
                WHERE metadata->>'source' = %s
            """, (source,)).fetchall()

            return {
                row["chunk_id"]
                for row in results
            }

if __name__ == "__main__":

    from app.embeddings import EmbeddingService

    embedding_service = EmbeddingService()
    store = PgvectorStore()

    store.initialize()

    print("Database initialized.")

    documents = [
        {
            "text": (
                "Uma região da AWS possui múltiplas "
                "zonas de disponibilidade."
            ),
            "metadata": {
                "source": "test_document",
                "chunk_id": 0,
            },
        },
        {
            "text": (
                "O Amazon S3 é um serviço "
                "de armazenamento de objetos."
            ),
            "metadata": {
                "source": "test_document",
                "chunk_id": 1,
            },
        },
        {
            "text": (
                "O AWS Lambda permite executar código "
                "sem gerenciar servidores."
            ),
            "metadata": {
                "source": "test_document",
                "chunk_id": 2,
            },
        },
    ]

    texts = [
        document["text"]
        for document in documents
    ]

    embeddings = embedding_service.embed_documents(texts)

    inserted = store.insert_documents(
        documents=documents,
        embeddings=embeddings,
    )

    print(f"Documents upserted: {inserted}")
    print(f"Total documents: {store.count()}")

    query = "O que são zonas de disponibilidade?"

    query_embedding = embedding_service.embed_query(query)

    results = store.search(
        query_embedding=query_embedding,
        top_k=3,
    )

    print(f"\nQuery: {query}")

    for result in results:

        print(f"\nScore: {result['score']:.4f}")
        print(f"Content: {result['content']}")
        print(f"Metadata: {result['metadata']}")
