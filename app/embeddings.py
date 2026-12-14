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

if __name__ == "__main__":

    service = EmbeddingService()

    documents = [
        "Uma região da AWS possui múltiplas zonas de disponibilidade.",
        "O Amazon S3 é um serviço de armazenamento de objetos.",
        "O AWS Lambda permite executar código sem gerenciar servidores.",
    ]

    document_embeddings = service.embed_documents(documents)

    print("Document embeddings:", len(document_embeddings))
    print("Document dimensions:", len(document_embeddings[0]))

    query = "O que são zonas de disponibilidade?"

    query_embedding = service.embed_query(query)

    print("Query dimensions:", len(query_embedding))

    print("First 5 values:", query_embedding[:5])
