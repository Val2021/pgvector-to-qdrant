# From pgvector to Qdrant: Migrating the Vector Storage Layer of a RAG Application

For this hands-on lab, I built a RAG application that simulates an e-commerce environment, using PostgreSQL with pgvector as its initial vector storage layer.

The goal is to explore how an existing RAG application can evolve by migrating its vector storage layer to Qdrant Cloud, without regenerating embeddings or replacing the entire database infrastructure.

To perform this migration, we will use the official open-source [Qdrant Migration Tool](https://github.com/qdrant/migration), which supports migration from PostgreSQL with pgvector.

Throughout this lab, we will explore how a loosely coupled architecture can simplify this transition, address technical challenges during the migration, and evaluate data integrity and retrieval consistency before and after the process.

We will also explore how PostgreSQL and Qdrant can coexist within the same architecture, each handling different responsibilities.

Before diving into the migration, let's take a closer look at the existing application.

## The Application Before Migration

The application uses a synthetic e-commerce dataset stored in PostgreSQL, with four main tables:

- `customers`: 5,000 records.
- `products`: 1,000 records.
- `invoices`: 30,000 records.
- `invoice_items`: 89,594 records.

For this lab, we will focus on the `products` table, where relational data and vector embeddings are stored together using the pgvector extension.

![PostgreSQL products and embeddings](images/01-postgresql-embeddings.png)

*Figure 1 — PostgreSQL database structure and product embeddings, visualized in DBeaver.*

Each product has a 1,536-dimensional embedding generated from its `name` and `description` fields.

The embedding generation process is implemented in [`ingestion/embed_products.py`](ingestion/embed_products.py).

The following code snippet illustrates how the two fields are combined before being sent to the embedding service:

```python
texts = [
    f"{product['name']}. "
    f"{product['description']}"
    for product in products
]

embeddings = (
    await embedding_service.embed_documents(texts)
)
```

While `name` and `description` provide the semantic representation of each product, `category` and `price` are used as metadata for filtering during retrieval.

This distinction will become particularly important during the migration, as we need to transfer not only the existing vectors but also their associated metadata to Qdrant.

For vector retrieval, the application uses an HNSW (Hierarchical Navigable Small World) index with cosine distance, configured with `m = 16` and `ef_construction = 100`.

A B-tree index is also defined on the `category` column to support relational filtering.

The index definitions are available in [`database/vector_indexes.sql`](database/vector_indexes.sql).

```sql
CREATE INDEX IF NOT EXISTS idx_products_embedding_hnsw
ON products
USING hnsw (embedding vector_cosine_ops)
WITH (
    m = 16,
    ef_construction = 100
);
ANALYZE products;
```
## Managing Embeddings and LLMs with MLflow AI Gateway

To manage access to AI models, the application uses [MLflow AI Gateway](https://mlflow.org/), which provides a centralized interface for interacting with different model providers.

For this lab, two endpoints were configured:

| Endpoint | Provider | Model | Purpose |
|---|---|---|---|
| `rag-embeddings` | Cohere | `embed-v4.0` | Embedding generation |
| `rag-chat` | Google Gemini | `gemini-3.5-flash-lite` | Response generation |

![MLflow AI Gateway endpoints](images/02-mlflow-ai-gateway.png)

*Figure 2 — Embedding and chat endpoints configured in MLflow AI Gateway.*

The application references these endpoints through its configuration layer, defined in [`app/config.py`](app/config.py), using Pydantic Settings.

The main parameters configured for this lab are:

| Parameter | Value |
|---|---|
| Embedding endpoint | `rag-embeddings` |
| Embedding dimension | 1536 |
| Default retrieval Top-K | 5 |
| Chat endpoint | `rag-chat` |
| LLM temperature | 0.2 |
| LLM max tokens | 1024 |

Environment-specific settings and credentials are managed through a `.env` file.

By referencing gateway endpoints rather than specific model providers, the application gains an additional layer of abstraction, making model management more flexible.

During the vector database migration, we will keep the embedding model and its configuration unchanged. This allows us to focus on the vector storage layer without introducing additional variables into our evaluation.

## Let's See the Application in Action

Before diving into the migration, let's see how the application behaves using PostgreSQL with pgvector.

The application exposes a `/rag` endpoint through FastAPI, which can be accessed and tested using Swagger UI.

The retrieval layer supports semantic search combined with optional metadata filters:

| Parameter | Description |
|---|---|
| `question` | Natural language query |
| `top_k` | Maximum number of products to retrieve |
| `category` | Product category |
| `min_price` | Minimum product price |
| `max_price` | Maximum product price |

To illustrate how these filters affect retrieval, let's execute the same question in two different scenarios.

### Semantic Search Without Filters

Let's start with a natural language query without applying any metadata filters.

**Request:**

```json
{
  "question": "Which laptops have at least 16 GB of RAM?",
  "top_k": 5,
  "filters": {}
}
```

The application retrieves the five products with the highest similarity scores returned by the vector search.

**Retrieved products:**

| Rank | Product ID | Product | RAM | Price | Similarity Score |
|---|---:|---|---|---:|---:|
| 1 | 961 | NovaCore Laptop 00961 | 16 GB | 1124.40 | 0.5991 |
| 2 | 281 | SilverOak Laptop 00281 | 16 GB | 1817.33 | 0.5817 |
| 3 | 901 | ClearWave Laptop 00901 | 16 GB | 2055.66 | 0.5655 |
| 4 | 881 | BrightStone Laptop 00881 | 16 GB | 1353.29 | 0.5633 |
| 5 | 561 | Summit Laptop 00561 | 16 GB | 2272.72 | 0.5613 |

**Generated response:**

> Based on the provided product context, all of the listed laptops have 16 GB of RAM:
>
> - **NovaCore Laptop 00961** [1]
> - **SilverOak Laptop 00281** [2]
> - **ClearWave Laptop 00901** [3]
> - **BrightStone Laptop 00881** [4]
> - **Summit Laptop 00561** [5]

In this example, all five retrieved products satisfy the RAM requirement expressed in the natural language query. Since no price filter was applied, products from different price ranges were retrieved.

### Semantic Search With Metadata Filters

Now, let's execute the same query, but restrict the retrieval to products in the `electronics` category with prices between 1000 and 1500.

**Request:**

```json
{
  "question": "Which laptops have at least 16 GB of RAM?",
  "top_k": 5,
  "filters": {
    "category": "electronics",
    "min_price": 1000,
    "max_price": 1500
  }
}
```

**Retrieved products:**

| Rank | Product ID | Product | RAM | Price | Similarity Score |
|---|---:|---|---|---:|---:|
| 1 | 961 | NovaCore Laptop 00961 | 16 GB | 1124.40 | 0.5991 |
| 2 | 881 | BrightStone Laptop 00881 | 16 GB | 1353.29 | 0.5633 |
| 3 | 161 | SilverOak Laptop 00161 | 8 GB | 1215.09 | 0.5462 |
| 4 | 361 | SilverOak Laptop 00361 | 8 GB | 1387.76 | 0.5278 |
| 5 | 261 | BrightStone Laptop 00261 | 32 GB | 1092.86 | 0.5254 |

**Generated response:**

> Based on the provided context, the following laptops have at least 16 GB of RAM:
>
> - **NovaCore Laptop 00961** - 16 GB RAM [1]
> - **BrightStone Laptop 00881** - 16 GB RAM [2]
> - **BrightStone Laptop 00261** - 32 GB RAM [5]

### What Can We Learn From These Results?

Remember that we generated our product embeddings using the `name` and `description` fields. Since technical specifications such as RAM capacity are explicitly mentioned in the product descriptions, this information is also represented in the embeddings.

In the first scenario, without metadata filters, all five products retrieved through vector similarity have 16 GB of RAM.

However, something interesting happens in the second scenario.

By applying category and price filters, we restrict the set of eligible products. Although all five retrieved products satisfy these filters, two of them have only 8 GB of RAM.

##### Why does this happen?

The RAM requirement is part of the natural language query, not an explicit metadata filter. Although RAM capacity is represented in the embeddings, vector similarity measures semantic relevance rather than enforcing numerical conditions.

The LLM then analyzes the original product descriptions provided in the retrieved context, correctly identifies the three products with at least 16 GB of RAM, and excludes the other two from its generated response.

This illustrates three different responsibilities within the RAG pipeline:

| Component | Responsibility |
|---|---|
| Vector search | Retrieve semantically relevant products based on their embeddings |
| Metadata filtering | Enforce explicit category and price constraints |
| LLM | Interpret the retrieved context and generate a grounded response |

If RAM capacity were stored as a structured metadata field, we could also apply a numerical filter to enforce this requirement directly during retrieval, rather than relying on semantic similarity and LLM interpretation.

This distinction is particularly important for our migration. We need to preserve not only the existing embeddings and similarity search capabilities but also the behavior of structured metadata filters when moving from pgvector to Qdrant.

## Establishing an Evaluation Baseline

Now that we have seen the application in action, let's evaluate two important aspects of our RAG application: data integrity and retrieval behavior.

### Data Integrity Evaluation

The first evaluation, implemented in [`evaluation/data_integrity.py`](../evaluation/data_integrity.py), validates the products and embeddings stored in PostgreSQL, checking for missing embeddings, inconsistent dimensions, invalid vectors, and duplicate product IDs.

The script also captures a complete snapshot of the products, including their metadata and embedding vectors, and stores it in `results/baseline/data_integrity.json`.

![Data Integrity Evaluation](images/03-baseline-data-integrity.png)

*Figure 3 — Data integrity evaluation using PostgreSQL with pgvector.*

The results confirm that all products have valid embeddings with the expected dimensionality and that no data integrity issues were identified by these checks.

### Retrieval Consistency Evaluation

Implemented in [`evaluation/retrieval_consistency.py`](../evaluation/retrieval_consistency.py), this evaluation uses a predefined set of queries available in [`evaluation/queries.jsonl`](../evaluation/queries.jsonl) to validate retrieval behavior across different search and filtering scenarios.

The script checks filter compliance, Top-K limits, duplicate results, and expected empty results. It also captures query embeddings, retrieved products, rankings, and similarity scores in `results/baseline/retrieval_results.json`.

![Retrieval Consistency Evaluation](images/04-baseline-retrieval-consistency.png)

*Figure 4 — Retrieval consistency evaluation using PostgreSQL with pgvector.*

All 20 queries passed the defined validation criteria. However, only 18 unique query embeddings were generated because some scenarios reuse the same question with different metadata filters. Since filters are not part of the embedding generation process, an in-memory cache allows us to reuse embeddings and avoid redundant calls to the embedding model.

The 100% success rate confirms the expected retrieval behavior under the defined validation criteria, rather than semantic retrieval accuracy.
