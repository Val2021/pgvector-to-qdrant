from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # API
    api_title: str = "Vector Database Migration Lab"
    api_description: str = (
        "FastAPI RAG application for pgvector to Qdrant migration"
    )
    api_version: str = "0.1.0"

    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5433
    postgres_user: str = "postgres"
    postgres_password: str
    postgres_db: str = "rag_db"

    # Document processing
    tokenizer_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_max_tokens: int = 500

    # Embeddings
    embedding_model: str = "rag-embeddings"
    embedding_url: str
    embedding_dimension: int = 1536

    # Retrieval
    retrieval_top_k: int = 5

    # LLM provider
    llm_base_url: str
    llm_api_key: str

    # Available models
    llm_default_model: str = "rag-chat"

    llm_temperature: float = 0.2
    llm_max_tokens: int = 1024

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
