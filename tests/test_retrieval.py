import asyncio
from time import perf_counter

import httpx

from app.embeddings import EmbeddingService
from app.pgvector_store import PgvectorStore, create_pool
from app.retriever import Retriever


async def main() -> None:

    pool = await create_pool()

    async with pool, httpx.AsyncClient() as client:

        await pool.wait()

        retriever = Retriever(
            store=PgvectorStore(pool=pool),
            embedding_service=EmbeddingService(
                client=client
            ),
        )

        queries = [
            "Quais são os princípios de segurança da AWS?",
            "Como reduzir os custos na AWS?",
            "Como garantir a alta disponibilidade de uma aplicação?",
        ]

        for query in queries:

            start = perf_counter()

            results = await retriever.retrieve(
                query=query,
                top_k=5,
            )

            elapsed = (perf_counter() - start) * 1000

            print("\n" + "=" * 80)
            print(f"Query: {query}")
            print(f"Retrieval time: {elapsed:.2f} ms")
            print(f"Results: {len(results)}")

            for rank, result in enumerate(
                results,
                start=1,
            ):

                metadata = result["metadata"]

                print(f"\nRank: {rank}")
                print(f"Score: {result['score']:.4f}")
                print(f"Source: {metadata['source']}")
                print(f"Pages: {metadata['page_numbers']}")
                print(f"Chunk ID: {metadata['chunk_id']}")
                print(f"Content: {result['content'][:300]}")


if __name__ == "__main__":
    asyncio.run(main())
