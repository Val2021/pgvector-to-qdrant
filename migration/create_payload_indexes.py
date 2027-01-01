import asyncio
import logging

from qdrant_client import AsyncQdrantClient, models

from app.config import settings


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


async def main():
    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        grpc_port=6334,
        prefer_grpc=True,
    )

    try:
        indexes = {
            "category": models.PayloadSchemaType.KEYWORD,
            "price": models.PayloadSchemaType.FLOAT,
        }

        for field_name, field_schema in indexes.items():
            logger.info(
                "Creating payload index: %s (%s)",
                field_name,
                field_schema.value,
            )

            result = await client.create_payload_index(
                collection_name=settings.qdrant_collection,
                field_name=field_name,
                field_schema=field_schema,
                wait=True,
            )

            logger.info("Index operation status: %s", result.status)

        info = await client.get_collection(
            collection_name=settings.qdrant_collection,
        )

        logger.info("Collection: %s", settings.qdrant_collection)
        logger.info("Points: %s", info.points_count)

        for field, schema in info.payload_schema.items():
            logger.info(
                "Payload index: %s | Type: %s | Points: %s",
                field,
                schema.data_type,
                schema.points,
            )

    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
