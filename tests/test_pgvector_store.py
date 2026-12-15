import asyncio
from time import perf_counter

import httpx

from app.embeddings import EmbeddingService
from app.pgvector_store import PgvectorStore, create_pool


async def main() -> None:

    pool = await create_pool()

    async with pool:

        await pool.wait()

        store = PgvectorStore(pool=pool)

        total = await store.count()

        print(f"Total documents: {total}")

        async with httpx.AsyncClient() as client:

            embedding_service = EmbeddingService(
                client=client
            )

            query = (
                "Quais são os princípios de segurança da AWS?"
            )

            start = perf_counter()

            query_embedding = await (
                embedding_service.embed_query(query)
            )

            embedding_time = (
                perf_counter() - start
            ) * 1000

            start = perf_counter()

            results = await store.search(
                query_embedding=query_embedding,
                top_k=5,
            )

            search_time = (
                perf_counter() - start
            ) * 1000

            print(f"\nQuery: {query}")
            print(f"Embedding time: {embedding_time:.2f} ms")
            print(f"Search time: {search_time:.2f} ms")
            print(f"Results: {len(results)}")

            for rank, result in enumerate(
                results,
                start=1,
            ):

                print(f"\nRank: {rank}")
                print(f"Score: {result['score']:.4f}")
                print(f"Source: {result['metadata']['source']}")
                print(f"Content: {result['content'][:300]}")


if __name__ == "__main__":
    asyncio.run(main())
