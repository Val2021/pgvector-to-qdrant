#!/usr/bin/env bash

docker run --net=host --rm \
    registry.cloud.qdrant.io/library/qdrant-migration \
    pg \
    --pg.url "${PG_URL:?PG_URL is required}" \
    --pg.table "products" \
    --pg.key-column "id" \
    --qdrant.url "${QDRANT_URL:?QDRANT_URL is required}" \
    --qdrant.api-key "${QDRANT_API_KEY:?QDRANT_API_KEY is required}" \
    --qdrant.collection "products" \
    --qdrant.distance-metric "embedding=cosine" \
    --migration.create-collection \
    --migration.batch-size 64 \
    --migration.num-workers 1
