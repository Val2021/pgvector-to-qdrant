import httpx

from app.config import settings


class EmbeddingService:
    def __init__(
        self,
        batch_size: int = 32,
        timeout: float = 60.0,
    ) -> None:

        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")

        self.embedding_url = settings.embedding_url
        self.embedding_dimension = settings.embedding_dimension
        self.batch_size = batch_size
        self.timeout = timeout

    def _embed(
        self,
        texts: list[str],
        input_type: str,
    ) -> list[list[float]]:

        payload = {
            "input": texts,
            "input_type": input_type,
        }

        response = httpx.post(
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

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        all_embeddings = []

        for start in range(0, len(texts), self.batch_size):

            batch = texts[start:start + self.batch_size]

            embeddings = self._embed(
                texts=batch,
                input_type="search_document",
            )

            all_embeddings.extend(embeddings)

        return all_embeddings

    def embed_query(
        self,
        text: str,
    ) -> list[float]:

        embeddings = self._embed(
            texts=[text],
            input_type="search_query",
        )

        return embeddings[0]

