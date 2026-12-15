import httpx

from app.config import settings

import logging

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

logger = logging.getLogger(__name__)


def is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True

    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {
            429, 500, 502, 503, 504
        }

    return False

class EmbeddingService:
    def __init__(
        self,
        client: httpx.AsyncClient,
        batch_size: int = 32,
        timeout: float = 60.0,
    ) -> None:

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        self.client = client
        self.embedding_url = settings.embedding_url
        self.embedding_dimension = settings.embedding_dimension
        self.batch_size = batch_size
        self.timeout = timeout

    @retry(
    retry=retry_if_exception(is_retryable_error),
    stop=stop_after_attempt(5),
    wait=wait_exponential(
        multiplier=2,
        min=2,
        max=30,
    ),
    before_sleep=before_sleep_log(
        logger,
        logging.WARNING,
    ),
    reraise=True,

    )

    async def _embed(
        self,
        texts: list[str],
        input_type: str,
    ) -> list[list[float]]:

        payload = {
            "input": texts,
            "input_type": input_type,
        }

        response = await self.client.post(
            self.embedding_url,
            json=payload,
            timeout=self.timeout,
        )

        response.raise_for_status()

        result = response.json()

        items = sorted(
            result["data"],
            key=lambda item: item["index"],
        )

        embeddings = [
            item["embedding"]
            for item in items
        ]

        if len(embeddings) != len(texts):
            raise ValueError(
                "Unexpected number of embeddings."
            )

        for embedding in embeddings:
            if len(embedding) != self.embedding_dimension:
                raise ValueError(
                    f"Expected {self.embedding_dimension} dimensions, "
                    f"received {len(embedding)}."
                )

        return embeddings

    async def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        all_embeddings = []

        for start in range(0, len(texts), self.batch_size):

            batch = texts[start:start + self.batch_size]

            embeddings = await self._embed(
                texts=batch,
                input_type="search_document",
            )

            all_embeddings.extend(embeddings)

        return all_embeddings

    async def embed_query(
        self,
        text: str,
    ) -> list[float]:

        embeddings = await self._embed(
            texts=[text],
            input_type="search_query",
        )

        return embeddings[0]
