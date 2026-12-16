import asyncio
import logging

import httpx

from openai import AsyncOpenAI

from app.config import settings
from app.embeddings import EmbeddingService
from app.pgvector_store import PgvectorStore, create_pool
from app.retriever import Retriever
from app.llm import LLMService
from app.rag import RAGService


async def main() -> None:

    pool = await create_pool()

    async with (
        pool,
        httpx.AsyncClient() as embedding_client,
        AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            max_retries=0,
            timeout=60.0,
        ) as llm_client,
    ):

        await pool.wait()

        store = PgvectorStore(pool=pool)

        embedding_service = EmbeddingService(
            client=embedding_client,
        )

        retriever = Retriever(
            store=store,
            embedding_service=embedding_service,
        )

        llm_service = LLMService(
            client=llm_client,
        )

        rag_service = RAGService(
            retriever=retriever,
            llm_service=llm_service,
        )

        questions = [
            "Quais são os princípios de segurança da AWS?",
            "Como reduzir os custos na AWS?",
            "Como garantir a alta disponibilidade de uma aplicação?",
            "Qual é a receita tradicional de um bolo de cenoura?",
        ]

        for question in questions:

            response = await rag_service.answer(
                question=question,
                top_k=5,
            )

            print("\n" + "=" * 80)

            print(
                response.model_dump_json(
                    indent=2
                )
            )


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    asyncio.run(main())
