import logging

from contextlib import asynccontextmanager
from typing import Annotated, AsyncIterator

import httpx

from fastapi import Depends, FastAPI, HTTPException, Request
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from app.config import settings
from app.embeddings import EmbeddingService
from app.llm import LLMService
from app.qdrant_store import QdrantStore
from app.rag import RAGService
from app.retriever import Retriever
from app.schemas import RAGRequest, RAGResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:

    logger.info("Starting application.")

    qdrant_client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        grpc_port=6334,
        prefer_grpc=True,
        timeout=60,
    )

    try:

        async with (
            httpx.AsyncClient() as embedding_client,
            AsyncOpenAI(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                max_retries=0,
                timeout=60.0,
            ) as llm_client,
        ):

            logger.info(
                "Connecting to Qdrant Cloud via gRPC. Collection: %s",
                settings.qdrant_collection,
            )

            await qdrant_client.get_collection(
                collection_name=settings.qdrant_collection,
            )

            logger.info(
                "Connected to Qdrant collection: %s",
                settings.qdrant_collection,
            )

            store = QdrantStore(client=qdrant_client)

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

            app.state.rag_service = RAGService(
                retriever=retriever,
                llm_service=llm_service,
            )

            logger.info("Application resources initialized.")

            try:
                yield
            finally:
                logger.info("Shutting down application.")

    finally:

        await qdrant_client.close()

        logger.info("Application resources released.")


app = FastAPI(
    title=settings.api_title,
    description=settings.api_description,
    version=settings.api_version,
    lifespan=lifespan,
)


async def get_rag_service(
    request: Request,
) -> RAGService:

    return request.app.state.rag_service


RAGDependency = Annotated[
    RAGService,
    Depends(get_rag_service),
]


@app.get(
    "/health",
    tags=["Health"],
)
async def health_check() -> dict[str, str]:

    return {"status": "ok"}


@app.post(
    "/rag",
    response_model=RAGResponse,
    tags=["RAG"],
)
async def rag_endpoint(
    payload: RAGRequest,
    rag_service: RAGDependency,
) -> RAGResponse:

    try:

        return await rag_service.answer(
            question=payload.question,
            top_k=payload.top_k,
            filters=payload.filters,
        )

    except Exception as exc:

        logger.exception("RAG pipeline execution failed.")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the request.",
        ) from exc
