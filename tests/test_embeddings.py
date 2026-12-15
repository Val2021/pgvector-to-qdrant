import asyncio
from time import perf_counter

import httpx

from app.embeddings import EmbeddingService


async def main() -> None:

    async with httpx.AsyncClient() as client:

        service = EmbeddingService(client=client)

        documents = [
            "O Amazon S3 é um serviço de armazenamento.",
            "O AWS Lambda permite executar código sem servidores.",
        ]

        start = perf_counter()

        embeddings = await service.embed_documents(
            documents
        )

        print("Documents:", len(embeddings))
        print("Dimensions:", len(embeddings[0]))

        query = "Como funciona o Amazon S3?"

        query_embedding = await service.embed_query(query)

        print("Query dimensions:", len(query_embedding))

        elapsed = perf_counter() - start

        print(f"Execution time: {elapsed:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
