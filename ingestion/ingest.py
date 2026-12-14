import logging
from pathlib import Path
from time import perf_counter

from app.config import settings
from app.embeddings import EmbeddingService
from app.pgvector_store import PgvectorStore
from ingestion.parser import DocumentIngestionService


logger = logging.getLogger(__name__)


def run_ingestion(
    directory: Path = Path("data/pdfs"),
    batch_size: int = 32,
) -> None:

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if not directory.is_dir():
        raise FileNotFoundError(directory)

    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        logger.warning("No PDF files found.")
        return

    parser = DocumentIngestionService(
        tokenizer_model=settings.tokenizer_model,
        max_tokens=settings.chunk_max_tokens,
    )

    embedding_service = EmbeddingService(
        batch_size=batch_size,
    )

    store = PgvectorStore()
    store.initialize()

    total_chunks = 0
    total_inserted = 0

    start_time = perf_counter()

    logger.info("Found %d PDF files.", len(pdf_files))

    for file_number, pdf_file in enumerate(pdf_files, start=1):

        file_start = perf_counter()

        logger.info(
            "Processing PDF %d/%d: %s",
            file_number,
            len(pdf_files),
            pdf_file.name,
        )

        # 1. Parse and chunk the document
        chunks = parser.process_file(pdf_file)

        if not chunks:
            logger.warning(
                "No chunks generated for %s",
                pdf_file.name,
            )
            continue

        total_chunks += len(chunks)

        logger.info("Chunks generated: %d", len(chunks))

        # Resume ingestion
        existing_chunk_ids = store.get_existing_chunk_ids(
            source=pdf_file.name,
        )

        pending_chunks = [
            chunk
            for chunk in chunks
            if chunk["metadata"]["chunk_id"]
            not in existing_chunk_ids
        ]

        skipped = len(chunks) - len(pending_chunks)

        logger.info(
            "Existing chunks: %d | Pending chunks: %d",
            skipped,
            len(pending_chunks),
        )

        if not pending_chunks:
            logger.info(
                "PDF already ingested. Skipping."
            )
            continue

        # 2. Process chunks in batches
        for start in range(0, len(pending_chunks), batch_size):

            batch = pending_chunks[start:start + batch_size]

            texts = [
                chunk["text"]
                for chunk in batch
            ]

            # 3. Generate embeddings
            embeddings = embedding_service.embed_documents(
                texts
            )

            # 4. Store documents and embeddings
            inserted = store.insert_documents(
                documents=batch,
                embeddings=embeddings,
            )

            total_inserted += inserted

            logger.info(
                "Processed chunks: %d/%d",
                skipped + start + len(batch),
                len(chunks),
            )

        logger.info(
            "PDF completed in %.2f seconds.",
            perf_counter() - file_start,
        )

    logger.info("Ingestion completed.")
    logger.info("Total chunks generated: %d", total_chunks)
    logger.info("Total chunks upserted: %d", total_inserted)
    logger.info("Total records in database: %d", store.count())
    logger.info(
        "Total ingestion time: %.2f seconds.",
        perf_counter() - start_time,
    )


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    run_ingestion()
