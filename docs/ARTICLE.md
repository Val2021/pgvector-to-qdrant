# From pgvector to Qdrant: Migrating the Vector Storage Layer of a RAG Application

For this hands-on lab, I built a RAG application that simulates an e-commerce environment, using PostgreSQL with pgvector as its initial vector storage layer.

The goal is to explore how an existing RAG application can evolve by migrating its vector storage layer to Qdrant Cloud, without regenerating embeddings or replacing the entire database infrastructure.

To perform this migration, we will use the official open-source [Qdrant Migration Tool](https://github.com/qdrant/migration), which supports migration from PostgreSQL with pgvector.

Throughout this lab, we will explore how a loosely coupled architecture can simplify this transition, address technical challenges during the migration, and evaluate data integrity and retrieval consistency before and after the process.

We will also explore how PostgreSQL and Qdrant can coexist within the same architecture, each handling different responsibilities.

It is important to clarify that this lab focuses on a **one-time migration** of an existing dataset. Continuous data synchronization between PostgreSQL and Qdrant, including handling new products, updates, and deletions, is outside the scope of this lab.

## Source Code and Reproducibility

The complete source code for this lab is available in the [GitHub repository](https://github.com/Val2021/pgvector-to-qdrant).

To make the migration process easier to follow and reproduce, both versions of the application are available:

- **[Before Migration — v1.1-pre-migration](https://github.com/Val2021/pgvector-to-qdrant/tree/v1.1-pre-migration):** the original RAG application using PostgreSQL with pgvector as its vector storage layer.
- **[After Migration — main](https://github.com/Val2021/pgvector-to-qdrant/tree/main):** the migrated application using Qdrant Cloud for vector retrieval, including migration scripts and post-migration evaluation tools.

This allows readers to explore both implementations, compare the architectural changes, and reproduce the migration process described throughout this article.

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

The embedding generation process is implemented in [`../ingestion/embed_products.py`](../ingestion/embed_products.py).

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

The index definitions are available in [`../database/vector_indexes.sql`](../database/vector_indexes.sql).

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

The application references these endpoints through its configuration layer, defined in [`app/config.py`](../app/config.py), using Pydantic Settings.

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

Remember that we generated our product embeddings using the `name` and `description` fields. Since technical specifications such as RAM capacity are explicitly mentioned in the product descriptions, they become part of the input used to generate the embeddings. However, semantic similarity does not guarantee that numerical requirements will be strictly enforced.

In the first scenario, without metadata filters, all five products retrieved through vector similarity have 16 GB of RAM.

However, something interesting happens in the second scenario.

By applying category and price filters, we restrict the set of eligible products. Although all five retrieved products satisfy these filters, two of them have only 8 GB of RAM.

##### Why does this happen?

Although RAM capacity is part of the information used to generate the embeddings, vector similarity measures semantic relevance rather than enforcing numerical conditions.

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

### Establishing a Functional Testing Baseline

In addition to evaluating data integrity and retrieval behavior, we also execute the existing automated test suite to establish a functional baseline before the migration.

```bash
uv run pytest tests/ -v --tb=short
```

![Automated tests before migration](images/05-tests-before-migration.png)

*Figure 5 — All 20 automated tests passing before the migration.*

All 20 automated tests passed successfully, including 11 API tests and 9 retrieval tests.

After integrating Qdrant, we will execute the same test scenarios and preserve their existing assertions to verify whether replacing the vector storage implementation introduces any functional regressions.

## Designing for Loose Coupling

Before diving into the migration, let's take a closer look at how the application is structured and how its architectural design can simplify the replacement of the vector storage layer.

The application separates RAG orchestration, embedding generation, retrieval, vector storage, and response generation into independent components.

```mermaid
flowchart TD
    API("FastAPI — POST /rag<br/>app/main.py<br/>API entry point")
    RAG("RAGService<br/>app/rag.py<br/>Orchestrates the RAG pipeline")
    RET("Retriever<br/>app/retriever.py<br/>Coordinates vector retrieval")
    LLM("LLMService<br/>app/llm.py<br/>Generates responses")
    EMB("EmbeddingService<br/>app/embeddings.py<br/>Generates embeddings")

    subgraph Storage["Vector Storage Layer"]
        VS("«Protocol» VectorStore<br/>app/retriever.py<br/>Defines the search contract")
        PG("PgvectorStore<br/>app/pgvector_store.py<br/>Implements vector search and filtering")
        DB[("PostgreSQL + pgvector<br/>Products and embeddings")]

        PG -. Structural conformance .-> VS
        PG --> DB
    end

    subgraph Gateway["MLflow AI Gateway"]
        E("rag-embeddings<br/>Cohere")
        C("rag-chat<br/>Gemini")
    end

    API --> RAG
    RAG --> RET
    RAG --> LLM
    RET --> EMB
    RET --> VS
    EMB --> E
    LLM --> C

    classDef application fill:#e8eef8,stroke:#7890b5,color:#20344e,stroke-width:1px
    classDef abstraction fill:#cffafe,stroke:#0891b2,color:#164e63,stroke-width:2px
    classDef implementation fill:#dbeafe,stroke:#3977a8,color:#1e3a5f
    classDef model fill:#f1f5f9,stroke:#94a3b8,color:#334155

    class API,RAG,RET,LLM,EMB application
    class VS abstraction
    class PG,DB implementation
    class E,C model

    style Storage fill:#eff6ff,stroke:#93b4d8,color:#1e3a5f,stroke-width:1px
    style Gateway fill:#f8fafc,stroke:#cbd5e1,color:#334155
```

*Figure 6 — RAG application architecture with an abstract vector storage layer.*

### Defining a Contract with Python Protocol

One of the key elements of this architecture is the `VectorStore` interface, defined in [`app/retriever.py`](../app/retriever.py) using Python's `Protocol`, introduced by [PEP 544](https://peps.python.org/pep-0544/).

```python
class VectorStore(Protocol):

    async def search(
        self,
        query_embedding: list[float],
        *,
        category: str | None = None,
        min_price: Decimal | None = None,
        max_price: Decimal | None = None,
        top_k: int,
    ) -> list[dict[str, Any]]:
        ...
```

Python's `Protocol` supports structural subtyping, which means that a class can satisfy an interface without explicitly inheriting from it. In our application, `VectorStore` defines what a vector storage implementation must provide, without specifying how the search should be performed.

The current implementation, [`PgvectorStore`](../app/pgvector_store.py), handles vector similarity search and metadata filtering using PostgreSQL with pgvector.

### Dependency Injection in Practice

The `Retriever` receives its dependencies through its constructor:

```python
class Retriever:

    def __init__(
        self,
        store: VectorStore,
        embedding_service: EmbeddingService,
    ) -> None:

        self.store = store
        self.embedding_service = embedding_service
```

Notice that the `Retriever` depends on the `VectorStore` abstraction rather than on a specific vector database implementation.

Its responsibility is to generate the query embedding and delegate the search to the injected vector store.

```python
query_embedding = await (
    self.embedding_service.embed_query(query)
)

results = await self.store.search(
    query_embedding=query_embedding,
    top_k=top_k,
    category=filters.category,
    min_price=filters.min_price,
    max_price=filters.max_price,
)
```

This separation allows us to introduce a different vector storage implementation without changing the retrieval orchestration itself.

### Connecting the Components

The concrete implementations are instantiated and connected in [`app/main.py`](../app/main.py), within FastAPI's `lifespan` function.

```python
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

app.state.rag_service = RAGService(
    retriever=retriever,
    llm_service=llm_service,
)
```

This part of the application acts as the Composition Root, where concrete dependencies are created and connected. The lifespan function also manages the lifecycle of asynchronous resources, such as database connections and HTTP clients.

By combining structural subtyping, dependency injection, and separation of concerns, we can reduce the impact of infrastructure changes on the application logic.

With this architecture in place, we can now move forward with the migration of our vector storage layer.

## What Are We Actually Migrating?

Before moving forward, it is important to clarify that we are not replacing PostgreSQL entirely. Instead, we are migrating a specific responsibility within our application: vector storage and retrieval.

PostgreSQL will continue to manage the relational data, including customers, products, invoices, and invoice items, while Qdrant will take over vector similarity search and metadata filtering.

```mermaid
%%{init: {"flowchart": {"padding": 20, "wrappingWidth": 240, "nodeSpacing": 35, "rankSpacing": 100}}}%%

flowchart LR
    subgraph PG["PostgreSQL — Relational Database"]
        direction TB
        C("Customers")
        P("Products")
        I("Invoices")
        II("Invoice Items")
    end

    subgraph QD["Qdrant — Vector Database"]
        direction TB
        ID("Product IDs")
        V("Embedding Vectors")
        M("Product Metadata")
    end

    P -->|"Vector and metadata<br/>migration"| QD

    classDef relational fill:#dbeafe,stroke:#3977a8,color:#1e3a5f
    classDef vector fill:#ffe4e6,stroke:#e11d48,color:#881337

    class C,P,I,II relational
    class ID,V,M vector

    style PG fill:#eff6ff,stroke:#93b4d8,color:#1e3a5f
    style QD fill:#fff1f2,stroke:#fda4af,color:#881337
```

*Figure 7 — Migration scope and complementary database responsibilities.*

The migration will include the following data from the `products` table:

| Field | Purpose in Qdrant |
|---|---|
| `id` | Original product identifier preserved in the payload |
| `embedding` | Existing 1536-dimensional vector |
| `name` | Product information |
| `description` | Context for response generation |
| `category` | Metadata filtering |
| `price` | Numeric range filtering |

By transferring the existing embeddings directly, we avoid the computational cost and API calls associated with regenerating document embeddings. We also preserve the embedding model and similarity metric used by the original application.

With the migration scope defined, let's explore the official tool provided by Qdrant to perform this transition.

## Introducing the Qdrant Migration Tool

Qdrant provides an official open-source [Migration Tool](https://github.com/qdrant/migration), implemented in Go, that supports data migration from different databases, including Pinecone, Milvus, Weaviate, Elasticsearch, MongoDB, and PostgreSQL with pgvector.

The tool is available as a standalone binary and a Docker container image, and supports resumable transfers in case of interruptions.

If we explore the repository, we can find the PostgreSQL migration implementation in [`cmd/migrate_from_pg.go`](https://github.com/qdrant/migration/blob/main/cmd/migrate_from_pg.go).

This implementation is responsible for:

- Establishing connections to PostgreSQL and Qdrant.
- Discovering vector columns and their dimensions.
- Preparing the target collection.
- Converting PostgreSQL rows into Qdrant points, vectors, and payloads.
- Processing and transferring data in batches.
- Managing migration checkpoints and verifying the final point count.

Fortunately, we don't need to implement this migration logic ourselves. Qdrant provides a CLI that allows us to configure and execute the migration directly.

The following example is available in the [official repository documentation](https://github.com/qdrant/migration#from-postgres):

```bash
docker run --net=host --rm -it \
    registry.cloud.qdrant.io/library/qdrant-migration pg \
    --pg.url 'postgres://user:password@source-hostname:5432/dbname' \
    --pg.table 'your_table' \
    --pg.key-column 'id' \
    --qdrant.url 'http://target-hostname:6334' \
    --qdrant.collection 'target-collection' \
    --migration.batch-size 64
```

For our lab, we will adapt this command into a reusable Bash script, using environment variables to manage connection settings and credentials.

Before running the migration, let's prepare our Qdrant environment.

## Preparing the Qdrant Environment

For this lab, we created a Free Tier cluster on [Qdrant Cloud](https://cloud.qdrant.io/), named `hybrid-lab`.

Once the cluster is available, we can access its endpoint, generate API keys, and explore collections through the Cluster UI.

![Qdrant Cloud Cluster](images/06-qdrant-cluster-hybrid-labs.png)

*Figure 8 — Qdrant Cloud Free Tier cluster overview.*

The cluster endpoint and an API key are the two connection settings we need to authenticate and interact with Qdrant Cloud during the migration and application integration.

## Creating the Migration Script

Instead of running the migration command directly from the terminal, we will create a reusable Bash script based on the CLI example provided by Qdrant.

### Configuring Environment Variables

To keep connection settings and credentials separate from the migration logic, we define the following environment variables in our `.env` file:

```dotenv
# Qdrant Cloud
QDRANT_URL=https://your-cluster-endpoint
QDRANT_API_KEY=your-api-key

# Migration
PG_URL=postgres://postgres:your-password@localhost:5434/ecommerce_db
```

The `PG_URL` variable defines the connection to our source PostgreSQL database, while `QDRANT_URL` and `QDRANT_API_KEY` provide the connection and authentication settings for the target Qdrant cluster.

For the migration CLI, we use port `6334` to establish the gRPC connection. We can provide this port when executing the migration script without changing the base URL stored in our `.env` file. Later, when integrating Qdrant into our Python application, we will configure the gRPC port directly through the Qdrant client.

Unlike our Python application, which uses Pydantic Settings to load environment variables from a `.env` file, Bash does not load this file automatically. We will address this when executing the migration script.

To make the lab easier to reproduce, we also provide a `.env.example` file with placeholder values. The actual `.env` file contains sensitive credentials and should never be committed to the repository.

### Building the Migration Script

Based on the CLI example provided by Qdrant, we created a reusable Bash script, available in [`migration/migrate.sh`](../migration/migrate.sh), adapted to our application's database configuration and migration requirements.

```bash
#!/usr/bin/env bash

set -euo pipefail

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
```

Let's take a closer look at the main configuration parameters:

| Parameter | Description |
|---|---|
| `--net=host` | Allows the container to access our local PostgreSQL instance through the host network. |
| `--rm` | Removes the container after execution. |
| `--pg.url` | Source PostgreSQL connection string. |
| `--pg.table` | Source table containing products and embeddings. |
| `--pg.key-column` | Column used to identify each source record. |
| `--qdrant.url` | Target Qdrant cluster endpoint. |
| `--qdrant.api-key` | Authentication key for Qdrant Cloud. |
| `--qdrant.collection` | Target collection name. |
| `--qdrant.distance-metric` | Configures cosine similarity for the named vector `embedding`. |
| `--migration.create-collection` | Enables automatic creation of the target collection. |
| `--migration.batch-size` | Processes records in batches of 64. |
| `--migration.num-workers` | Uses a single worker for the migration. |

The script also uses `set -euo pipefail` for stricter error handling and the `${VARIABLE:?message}` syntax to ensure that required environment variables are defined and not empty.

### Running the Migration

From the project root, we executed the migration script:

```bash
bash migration/migrate.sh
```

However, our first attempt failed because the environment variables defined in the `.env` file had not been exported to the shell environment.

![Missing Environment Variables](images/07-set-variables.png)

*Figure 9 — Migration script interrupted due to a missing environment variable.*

To resolve this, we explicitly loaded and exported the variables from our shell-compatible `.env` file:

```bash
set -a
source .env
set +a
```

The `set -a` command enables automatic variable exporting, `source .env` loads the configuration, and `set +a` disables automatic exporting.

With the environment variables available, we executed the migration script again:

```bash
bash migration/migrate.sh
```

![Running the Qdrant Migration CLI](images/08-running-migration-cli.png)

*Figure 10 — Successful migration from PostgreSQL to Qdrant Cloud.*

The migration tool automatically created the `products` collection and transferred all 1,000 records in approximately 16 seconds, without regenerating the existing embeddings.

However, a successful migration does not necessarily guarantee that all data types and metadata have been preserved correctly.

Let's take a closer look at the migrated data in Qdrant.

## Inspecting the Migrated Data

After running the migration script, we can access the Qdrant Cluster UI and inspect the newly created `products` collection.

![Qdrant Products Collection](images/09-qdrant-collection.png)

*Figure 11 — Products collection automatically created by the Qdrant Migration Tool.*

The collection contains 1,000 points, matching the number of products in our source PostgreSQL table. We can also confirm that the vector configuration matches our original setup:

| Property | Configuration |
|---|---|
| Collection | `products` |
| Points | 1,000 |
| Named vector | `embedding` |
| Vector dimensions | 1536 |
| Distance metric | Cosine |

Both the original embedding dimensionality and the cosine distance metric were preserved, without requiring us to regenerate the embeddings.

### Inspecting Points and Payloads

By opening the collection and navigating to the Points tab, we can inspect how individual PostgreSQL records were represented in Qdrant.

![Inspecting Qdrant Payload](images/10-qdrant-price.png)

*Figure 12 — Migrated point showing the payload, vector configuration, and an unexpected price representation.*

Each point contains three main components:

- **Point ID:** A UUID generated by the migration tool.
- **Vector:** The existing product embedding, stored as a named vector called `embedding`.
- **Payload:** Product metadata, including the original product ID, name, description, category, and price.

For example, the payload of product `142` is represented as follows:

```json
{
    "description": "Office Chair with adjustable headrest and armrests. Features reinforced steel base. Designed for extended computer work.",
    "category": "office",
    "name": "BlueRiver Office Chair 00142",
    "price": "{10700 -2 false finite true}",
    "id": 142
}
```

Notice that the original product ID is preserved in the payload, independently of the UUID used as the Qdrant Point ID.

### Identifying a Data Type Incompatibility

Although the migration completed successfully, inspecting the payload revealed an unexpected representation of the `price` field.

Instead of being stored as a numeric value such as `107.00`, the price was stored as a string:

```json
"price": "{10700 -2 false finite true}"
```

This is particularly important for our RAG application because price is used as a structured metadata filter. Storing it as a string prevents Qdrant from applying numeric range filters to this field as intended.

This finding highlights an important aspect of database migration: successfully transferring records does not necessarily mean that their data types and semantics have been preserved.

Before integrating Qdrant into our application, we need to understand why this conversion occurred and how to address it.

## Handling Data Type Incompatibilities

### Understanding the Source Data Type

To understand why the `price` field was stored as a string in Qdrant, let's first take a look at its original definition in PostgreSQL.

![PostgreSQL Price Column](images/11-price-column.png)

*Figure 13 — Original price column defined as NUMERIC(12,2) in PostgreSQL.*

The `price` column uses `NUMERIC(12,2)`, which provides exact decimal precision and is particularly suitable for monetary values in transactional databases.

However, PostgreSQL and Qdrant have different data type systems. To understand how this difference affected our migration, let's take a closer look at the source code of the migration tool.

### Investigating the Root Cause

In the Qdrant Migration Tool repository, the [`cmd/migrate_from_pg.go`](https://github.com/qdrant/migration/blob/main/cmd/migrate_from_pg.go) file contains a function called `sanitizeValue()`, responsible for adapting values received from PostgreSQL into types supported by the Qdrant Go Client.

Two parts of this function caught my attention:

```go
case nil, bool, int, int32, int64, uint, uint32, uint64, float32, float64, string, []byte:
    return v
```

```go
default:
    return fmt.Sprint(v)
```

The PostgreSQL `NUMERIC` type can be represented by the pgx driver as a `pgtype.Numeric` structure. Since this type is not explicitly handled by `sanitizeValue()`, it can fall into the default case, which converts the value into a string.

This behavior is consistent with the unexpected price representation observed in our migrated payload.


```json
"price": "{10700 -2 false finite true}"
```

The original numeric value can be reconstructed from its coefficient and decimal exponent:

```
10700 × 10⁻² = 107.00
```

To further investigate this behavior, I also explored the [`qdrant/value_map.go`](https://github.com/qdrant/go-client/blob/cf8426be6063135411fe063e062cfac5b57c2ceb/qdrant/value_map.go#L29-L44) file in the Qdrant Go Client repository.

The documentation of the `NewValueMap()` function describes how Go types are mapped to Qdrant's gRPC value types.

| Go Type | Qdrant gRPC Type |
|---|---|
| `int`, `int32`, `int64` | `IntegerValue` |
| `float32`, `float64` | `DoubleValue` |
| `string` | `StringValue` |

There is no direct mapping for `pgtype.Numeric`. However, both `float32` and `float64` are explicitly supported.

These findings suggest that we can address the incompatibility by adapting the source data type before it reaches the migration tool.

### Using a SQL View as a Data Adaptation Layer

One possible solution would be to change the original PostgreSQL column from `NUMERIC(12,2)` to `DOUBLE PRECISION`. However, this would introduce floating-point representation into a relational model designed to store monetary values with exact decimal precision.

Instead of modifying the original database schema or the source code of the migration tool, we decided to introduce a SQL View as a data adaptation layer.

We created the file [`migration/create_migration_view.sql`](../migration/create_migration_view.sql) with the following definition:

```sql
CREATE OR REPLACE VIEW products_migration_view AS
SELECT
    id,
    name,
    description,
    category,
    price::DOUBLE PRECISION AS price,
    embedding
FROM products;
```

The view exposes the original products, metadata, and embeddings while converting the `price` column to `DOUBLE PRECISION`. This allows the PostgreSQL driver to return a `float64` value, which is supported by both the migration tool and the Qdrant Go Client.

```mermaid
flowchart TD
    subgraph PG["PostgreSQL"]
        T("products<br/>price: NUMERIC(12,2)")
        V("products_migration_view<br/>price: DOUBLE PRECISION")
        T --> V
    end

    V --> G("Go PostgreSQL Driver<br/>float64")
    G --> S("sanitizeValue()<br/>Returns the numeric value")
    S --> C("Qdrant Go Client<br/>DoubleValue")
    C --> Q("Qdrant Payload<br/>price: 107.0")

    classDef source fill:#dbeafe,stroke:#7890b5,color:#20344e
    classDef adaptation fill:#fef3c7,stroke:#d97706,color:#92400e
    classDef migration fill:#e8eef8,stroke:#7890b5,color:#20344e
    classDef target fill:#ffe4e6,stroke:#db7093,color:#881337

    class T source
    class V adaptation
    class G,S,C migration
    class Q target

    style PG fill:#eff6ff,stroke:#93b4d8,color:#1e3a5f
```

*Figure 14 — Expected data type conversion using a SQL View as a data adaptation layer.*

This approach provides several advantages:

- Preserves the original relational database schema and exact decimal precision.
- Introduces an explicit data type conversion at the migration boundary.
- Reuses existing embeddings without physically duplicating the source data.
- Provides a numeric payload compatible with Qdrant's range filters.
- Requires no changes to the official migration tool.

Although floating-point values do not provide exact decimal precision, they are a practical choice for our retrieval and filtering use case. PostgreSQL remains the source of truth for monetary values and transactional operations, while Qdrant handles vector search and metadata filtering.

Let's now test this approach by running the migration again using the SQL View as our data source.

### Running the Migration Again

After creating the view in PostgreSQL, we updated two parameters in our [`migration/migrate.sh`](../migration/migrate.sh) script:

```bash
--pg.table "products_migration_view" \
```

```bash
--qdrant.collection "products_from_view" \
```

We decided to create a separate collection rather than overwrite the existing one, allowing us to compare the results of both migration strategies.

With these changes in place, we executed the migration script again.

![Qdrant Collections After Migration](images/14-migration-new-script.png)

*Figure 15 — Qdrant collections created through direct migration and migration using a SQL View.*

Both collections report 1,000 points and share the same vector configuration, including the named vector `embedding`, 1536 dimensions, and the cosine distance metric.

### Validating the New Price Representation

By inspecting the payloads in the `products_from_view` collection, we can confirm that the price is now represented as a numeric value rather than a string.

![Qdrant Numeric Price Representation](images/13-qdrant-new-price-format.png)

*Figure 16 — Product payloads showing the numeric price representation after migration through the SQL View.*

For example, let's compare the representation of product `142` before and after introducing the view:

| Property | Direct Migration | Migration Using SQL View |
|---|---|---|
| Source | `products` | `products_migration_view` |
| PostgreSQL price type | `NUMERIC(12,2)` | `DOUBLE PRECISION` |
| Qdrant collection | `products` | `products_from_view` |
| Price representation | `"{10700 -2 false finite true}"` | `107` |
| Payload value type | String | Numeric |
| Numeric range filtering compatibility | No | Yes |

The second product shown in Figure 16 also demonstrates that fractional prices, such as `54.91`, are now represented as numeric values.

By introducing a simple SQL View, we addressed the observed data type incompatibility without modifying the original database schema, regenerating embeddings, or changing the migration tool.

This approach also reinforces the complementary responsibilities of both databases: PostgreSQL remains the source of truth for transactional and monetary data, while Qdrant provides vector search and metadata filtering capabilities.

With the migrated data now available in a compatible format, we can move on to integrating Qdrant into our RAG application.


## Integrating Qdrant into the RAG Application

Now that our product data and embeddings have been migrated to Qdrant, it's time to integrate the new vector database into our RAG application.

This is where the benefits of the loosely coupled architecture discussed earlier become more evident. Instead of rewriting the RAG pipeline, our goal is to introduce a new vector storage implementation that conforms to the existing `VectorStore` protocol.

### Configuring the Qdrant Python Client

We first installed the official [Qdrant Python Client](https://github.com/qdrant/qdrant-client) using `uv`, our project's dependency manager:

```bash
uv add qdrant-client
```

This updates both `pyproject.toml` and `uv.lock`, ensuring that the dependency is registered and its resolved version is recorded.

Since our application already follows an asynchronous architecture, we will use `AsyncQdrantClient` to interact with Qdrant Cloud.

In addition to the connection settings introduced during the migration, we added two new environment variables:

```dotenv
QDRANT_COLLECTION=products_from_view
QDRANT_VECTOR_NAME=embedding
```

These variables allow us to configure the target collection and named vector without hardcoding them into the application. We also updated `.env.example` with the corresponding placeholders.

Next, we extended our existing `Settings` class in [`app/config.py`](../app/config.py):

```python
# Qdrant Cloud
qdrant_url: str
qdrant_api_key: str
qdrant_collection: str
qdrant_vector_name: str
```

By continuing to use Pydantic Settings, we preserve the application's centralized configuration approach.

### Validating the Connection to Qdrant Cloud

Before implementing the new vector storage layer, we performed an independent connection test using `AsyncQdrantClient`, with gRPC as the preferred communication protocol.

```python
client = AsyncQdrantClient(
    url=settings.qdrant_url,
    api_key=settings.qdrant_api_key,
    grpc_port=6334,
    prefer_grpc=True,
)

try:
    info = await client.get_collection(
        collection_name=settings.qdrant_collection,
    )
finally:
    await client.close()
```

The connection was successful, allowing us to retrieve and inspect the collection configuration.

| Property | Result |
|---|---|
| Connection | Successful |
| Collection | `products_from_view` |
| Collection status | Green |
| Points | 1,000 |
| Named vector | `embedding` |
| Vector dimensions | 1536 |
| Distance metric | Cosine |

With the connection established and the collection configuration verified, our next step is to prepare Qdrant for efficient metadata filtering.


### Creating Payload Indexes

Our RAG application combines semantic search with structured metadata filtering. While vector similarity helps us retrieve semantically relevant products, metadata filters allow us to restrict the results based on specific conditions, such as product category and price range.

Similar to the indexes used in PostgreSQL, Qdrant provides payload indexes to improve filtering efficiency. These indexes also help the query planner estimate filter cardinality and select an appropriate search strategy.

Based on the existing filtering requirements of our application, we created two payload indexes:

| Field | Index type | Purpose |
|---|---|---|
| `category` | `KEYWORD` | Exact-match filtering |
| `price` | `FLOAT` | Numeric range filtering |

This is also where our previous decision to convert the `price` field from `NUMERIC` to `DOUBLE PRECISION` through a PostgreSQL view becomes particularly important. By migrating the price as a numeric value rather than a string, we can correctly apply numeric range filters in Qdrant.

To keep infrastructure provisioning separate from application logic, we created a dedicated script, [`migration/create_payload_indexes.py`](../migration/create_payload_indexes.py), using the asynchronous Qdrant client.

The following code represents the core index creation logic:

```python
indexes = {
    "category": models.PayloadSchemaType.KEYWORD,
    "price": models.PayloadSchemaType.FLOAT,
}

for field_name, field_schema in indexes.items():
    result = await client.create_payload_index(
        collection_name=settings.qdrant_collection,
        field_name=field_name,
        field_schema=field_schema,
        wait=True,
    )
```

We executed the script from the project root:

```bash
uv run python -m migration.create_payload_indexes
```

Both index creation operations completed successfully. We then verified the collection configuration directly in the Qdrant Cloud dashboard.

![Payload indexes created in Qdrant Cloud](images/15-indexes-created.png)

*Figure 17 — Payload indexes for category and price, covering all 1,000 points in the collection.*

For our laboratory of 1,000 products, we do not expect a significant performance improvement. However, in larger collections, payload indexing can make a substantial difference, especially when dealing with highly selective filters.

The purpose of this step is not to demonstrate performance gains, but to prepare our collection for efficient metadata filtering and establish a configuration closer to a production environment.

With the payload indexes in place, we can now validate the filtering behavior directly in Qdrant before integrating it into our RAG application.

Before integrating Qdrant into our application, we performed a preliminary validation of metadata filtering using the [`migration/validate_payload_filters.py`](../migration/validate_payload_filters.py) script. Using Qdrant's `count()` and `scroll()` methods, we tested six scenarios covering category filters, price ranges, combined conditions, and empty results. All six scenarios passed.

Interestingly, combining the electronics category with a price range between $1,000 and $1,500 reduced the matching dataset to just 17 out of 1,000 products (1.7%), illustrating a highly selective filtering scenario. A more comprehensive comparison with PostgreSQL will be performed during the post-migration evaluation.



### Implementing the QdrantStore

With the Qdrant environment configured and metadata filtering validated, we can now introduce the new vector storage implementation.

Before the migration, [`PgvectorStore`](../app/pgvector_store.py) was responsible for executing vector similarity searches and metadata filtering in PostgreSQL. To replace this component, we created [`QdrantStore`](../app/qdrant_store.py), which provides the same functionality using Qdrant Cloud.

As both implementations conform to the `VectorStore` protocol introduced earlier, the existing `Retriever` does not require any modifications.

```mermaid
flowchart TD
    RET("Retriever<br/>app/retriever.py")
    VS("«Protocol» VectorStore<br/>app/retriever.py")

    PG("PgvectorStore<br/>app/pgvector_store.py")
    QS("QdrantStore<br/>app/qdrant_store.py")

    PDB[("PostgreSQL + pgvector")]
    QDB[("Qdrant Cloud")]

    RET --> VS

    PG -. Structural conformance .-> VS
    QS -. Structural conformance .-> VS

    PG --> PDB
    QS --> QDB

    PG == Planned replacement ==> QS

    classDef application fill:#e8eef8,stroke:#7890b5,color:#20344e
    classDef abstraction fill:#cffafe,stroke:#0891b2,color:#164e63,stroke-width:2px
    classDef relational fill:#dbeafe,stroke:#3977a8,color:#1e3a5f
    classDef vector fill:#ffe4e6,stroke:#e11d48,color:#881337

    class RET application
    class VS abstraction
    class PG,PDB relational
    class QS,QDB vector
```

*Figure 18 — Replacing the vector storage implementation while preserving the existing retrieval contract.*

#### Implementing Vector Search and Metadata Filtering

The new implementation receives an asynchronous Qdrant client through its constructor and retrieves the collection name, named vector, and embedding dimension from our centralized configuration.

```python
class QdrantStore:
    def __init__(self, client: AsyncQdrantClient):
        self.client = client
        self.collection_name = settings.qdrant_collection
        self.vector_name = settings.qdrant_vector_name
        self.dimension = settings.embedding_dimension
```

While both stores follow the same search contract, their internal implementations use different mechanisms.

| Operation | PgvectorStore | QdrantStore |
|---|---|---|
| Vector search | Cosine distance (`<=>`) | `query_points()` |
| Category filtering | SQL equality | `MatchValue` |
| Price filtering | SQL range conditions | `Range` |
| Combined filters | `AND` | `Filter(must=...)` |
| Result limit | `LIMIT` | `limit` |
| Similarity score | `1 - cosine distance` | `point.score` |

After building the metadata filters, the vector search is executed using the Qdrant Python client:

```python
response = await self.client.query_points(
    collection_name=self.collection_name,
    query=query_embedding,
    using=self.vector_name,
    query_filter=query_filter,
    limit=top_k,
    with_payload=True,
    with_vectors=False,
)
```

The `using` parameter identifies the named vector `embedding` created during the migration. We retrieve the product metadata and similarity scores without returning the stored vectors, since they are not required for response generation.

#### Adapting the Retrieved Results

To preserve compatibility with the existing RAG pipeline, `QdrantStore` returns the same product structure previously provided by `PgvectorStore`.

```python
results.append(
    {
        "id": payload["id"],
        "name": payload["name"],
        "description": payload["description"],
        "category": payload["category"],
        "price": Decimal(str(payload["price"])),
        "score": float(point.score),
    }
)
```

As observed during the migration, Qdrant points have UUIDs, while the original PostgreSQL product IDs are preserved in the payload. Therefore, we return `payload["id"]` instead of the Qdrant point ID.

We also convert the floating-point price to `Decimal` to maintain compatibility with the application's existing data types. This conversion preserves the expected application type but does not recover any precision potentially lost during migration.

By encapsulating these adaptations within `QdrantStore`, database-specific details remain isolated from the `Retriever` and `RAGService`.

#### Validating the QdrantStore in Isolation

Before replacing the existing vector store, we created a dedicated validation script, [`migration/validate_qdrant_store.py`](../migration/validate_qdrant_store.py), to verify the new implementation independently of the RAG pipeline.

For this validation, we reused an existing 1,536-dimensional query embedding from `results/baseline/retrieval_results.json`, avoiding additional calls to the embedding model or LLM.

The selected query was:

> Find a laptop suitable for remote work.

We executed the validation script from the project root:

```bash
uv run python -m migration.validate_qdrant_store
```

Using a `top_k` value of 5, we obtained the following results:

| Scenario | Retrieved products | Validation |
|---|---:|---|
| Dense search | 5 | Passed |
| Category filter | 5 | Passed |
| Minimum price | 5 | Passed |
| Maximum price | 5 | Passed |
| Combined filters | 5 | Passed |
| No matching products | 0 | Passed |

All six scenarios passed, with no filter violations, duplicate product IDs within individual result sets, or unexpected data types.

We also verified structural compatibility with the `VectorStore` protocol by explicitly typing the new implementation in our validation script:

```python
store: VectorStore = QdrantStore(client=client)
```

Static type checking was performed using mypy:

```bash
uv run mypy app/qdrant_store.py migration/validate_qdrant_store.py
```

```text
Success: no issues found in 2 source files
```

These results confirm that `QdrantStore` conforms to the existing search contract and satisfies the defined functional validation criteria. Retrieval equivalence between PostgreSQL and Qdrant will be assessed during the post-migration evaluation.

With the new implementation validated, we can now replace the concrete vector store dependency in our application's Composition Root, defined in `app/main.py`.

### Switching the Vector Store Implementation

With the new `QdrantStore` implemented and validated in isolation, we are now ready to integrate it into our RAG application.

Thanks to the architectural decisions introduced earlier, switching the vector store used by the existing RAG pipeline only requires changes to its Composition Root, defined in [`app/main.py`](../app/main.py). The core retrieval and generation components remain unchanged.

#### Updating the Imports and Vector Store Dependency

The first change is to update the imports in `app/main.py`. Since the RAG application no longer requires a PostgreSQL connection pool for vector retrieval, we remove the following import:

```python
from app.pgvector_store import PgvectorStore, create_pool
```

We then introduce the asynchronous Qdrant client and our new vector store implementation:

```python
from qdrant_client import AsyncQdrantClient
from app.qdrant_store import QdrantStore
```

All other application-specific imports remain unchanged, including `Retriever`, `EmbeddingService`, `LLMService`, and `RAGService`.

Previously, we instantiated `PgvectorStore` using a PostgreSQL connection pool:

```python
store = PgvectorStore(pool=pool)
```

We can now replace it with our new implementation:

```python
store = QdrantStore(client=qdrant_client)
```

The `Retriever` continues to receive its dependencies in exactly the same way:

```python
retriever = Retriever(
    store=store,
    embedding_service=embedding_service,
)
```

This is where the benefits of loose coupling become particularly clear. Although we are replacing the underlying vector database, the retrieval orchestration, embedding generation, response generation, and API endpoints remain unchanged.

#### Managing the Qdrant Client Lifecycle

Another important change in `app/main.py` is how we manage the database connection during the application's lifecycle.

Previously, the FastAPI `lifespan` function was responsible for initializing and managing the PostgreSQL connection pool. We now replace this resource with an asynchronous Qdrant client.

```python
qdrant_client = AsyncQdrantClient(
    url=settings.qdrant_url,
    api_key=settings.qdrant_api_key,
    grpc_port=6334,
    prefer_grpc=True,
    timeout=60,
)
```

During application startup, we verify that the target collection is accessible before initializing the RAG service:

```python
await qdrant_client.get_collection(
    collection_name=settings.qdrant_collection,
)
```

We also ensure that the Qdrant client is closed when the application shuts down or an exception occurs during initialization:

```python
finally:
    await qdrant_client.close()
```

The following diagram illustrates the changes introduced at the Composition Root level.

```mermaid
flowchart TB
    subgraph BEFORE["Before Migration"]
        direction TB
        M1("app/main.py")
        P("PostgreSQL Connection Pool")
        PG("PgvectorStore")
        M1 --> P --> PG
    end

    subgraph AFTER["After Migration"]
        direction TB
        M2("app/main.py")
        C("AsyncQdrantClient")
        Q("QdrantStore")
        M2 --> C --> Q
    end

    PG -. Structural conformance .-> VS
    Q -. Structural conformance .-> VS

    VS("«Protocol» VectorStore")
    RET("Retriever")
    RAG("RAGService")

    RET --> VS
    RAG --> RET

    classDef application fill:#e8eef8,stroke:#7890b5,color:#20344e
    classDef abstraction fill:#cffafe,stroke:#0891b2,color:#164e63,stroke-width:2px
    classDef relational fill:#dbeafe,stroke:#3977a8,color:#1e3a5f
    classDef vector fill:#ffe4e6,stroke:#e11d48,color:#881337

    class M1,M2,RET,RAG application
    class VS abstraction
    class P,PG relational
    class C,Q vector

    style BEFORE fill:#eff6ff,stroke:#93b4d8,color:#1e3a5f
    style AFTER fill:#fff1f2,stroke:#fda4af,color:#881337
```

*Figure 19 — Replacing the vector storage dependency at the Composition Root while preserving the existing application components.*

It is important to note that we are removing the PostgreSQL connection pool from the RAG application's runtime, not removing PostgreSQL from our overall architecture. PostgreSQL remains responsible for storing relational and transactional data.

#### Validating the Application After Migration

With the MLflow AI Gateway running, we start our FastAPI application:

```bash
uv run uvicorn app.main:app --reload --log-level info
```

The application successfully connects to the `products_from_view` collection in Qdrant Cloud and initializes the RAG pipeline.

Using Swagger, we reproduce the same two scenarios tested before the migration through the `POST /rag` endpoint.

**Scenario 1 — Semantic Search Without Filters**

```json
{
  "question": "Which laptops have at least 16 GB of RAM?",
  "top_k": 5,
  "filters": {}
}
```

This request retrieves the five most semantically similar products without applying metadata restrictions.

**Scenario 2 — Semantic Search With Metadata Filters**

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

This request combines vector similarity search with category and price filters.

Both requests use the same payloads as before the migration and return successful responses without requiring any changes to the existing API contract.

#### Comparing Retrieval Results

The following table summarizes the retrieval results obtained before and after the migration.

| Scenario | Metric | pgvector | Qdrant |
|---|---|---|---|
| Without filters | Retrieved products | 5 | 5 |
| Without filters | Ranked product IDs | 961, 281, 901, 881, 561 | 961, 281, 901, 881, 561 |
| Without filters | Highest similarity score | 0.599113 | 0.599113 |
| With filters | Retrieved products | 5 | 5 |
| With filters | Ranked product IDs | 961, 881, 161, 361, 261 | 961, 881, 161, 361, 261 |
| With filters | Highest similarity score | 0.599113 | 0.599113 |
| With filters | Filter compliance | 100% | 100% |

Both scenarios achieved a 100% Top-5 overlap, with all products retrieved in the same order. The similarity scores also matched across all retrieved products when compared to six decimal places.

Interestingly, we also reproduced the behavior observed earlier when combining semantic search with metadata filtering. Although two of the retrieved laptops had only 8 GB of RAM, the LLM correctly excluded them from the generated answer and recommended only the three products that satisfied the user's request.

This confirms that the responsibilities of vector retrieval, structured filtering, and response generation remain consistent across both tested scenarios.

These initial end-to-end tests provide encouraging evidence that the migration has preserved the expected application behavior without requiring changes to the core RAG pipeline.

However, two successful scenarios are not sufficient to establish overall retrieval equivalence. In the next stage, we will perform a more comprehensive post-migration evaluation using the baseline established earlier, comparing data integrity, retrieval consistency, and metadata filter compliance.

#### Running Regression Tests

To verify that the migration did not introduce functional regressions, we executed the existing automated test suite.

The API tests in [`tests/test_api.py`](../tests/test_api.py) required no modifications, as they instantiate the application through FastAPI's `TestClient`.

For the retrieval tests in [`tests/test_retrieval.py`](../tests/test_retrieval.py), we updated the imports and the pytest fixture to replace `PgvectorStore` with `QdrantStore`, preserving all existing test scenarios and assertions.

We then executed the complete test suite:

```bash
uv run pytest tests/ -v --tb=short
```

![Automated tests after migration](images/16-tests-after-migration.png)

*Figure 20 — All 20 automated tests passing after the migration to Qdrant.*

| Test suite | Before migration | After migration |
|---|---:|---:|
| API tests | 11/11 | 11/11 |
| Retrieval tests | 9/9 | 9/9 |
| Total | 20/20 | 20/20 |
| Success rate | 100% | 100% |

All 20 tests passed without modifying the existing test scenarios or acceptance criteria, providing further evidence of functional compatibility and the benefits of a loosely coupled architecture.

## Post-Migration Evaluation

With the application successfully integrated with Qdrant and all 20 automated regression tests passing, we can now move to the final evaluation stage.

Our goal is to determine whether the migration preserved both the integrity of the original dataset and the consistency of vector retrieval. To achieve this, we reuse the evaluation baselines established before the migration, allowing us to compare both database implementations under the same evaluation conditions.

### Post-Migration Data Integrity

The first step is to verify whether all products, metadata, and embeddings were successfully transferred from PostgreSQL to Qdrant.

For this purpose, we created the [`evaluation/post_migration_data_integrity.py`](../evaluation/post_migration_data_integrity.py) script, which performs two complementary validations:

- **Internal Data Integrity:** validates the completeness and integrity of the data stored in Qdrant.
- **Cross-Database Data Consistency:** compares the migrated dataset against the original pgvector baseline.

Instead of querying PostgreSQL again, we reuse the previously captured `results/baseline/data_integrity.json` file. This ensures that our comparison is based on the original dataset captured before the migration.

#### Validating the Migrated Dataset

To retrieve all products from Qdrant, we use the `scroll()` method with pagination, retrieving both payloads and named vectors in batches of 100 points.

```python
points, next_offset = await client.scroll(
    collection_name=settings.qdrant_collection,
    limit=BATCH_SIZE,
    offset=offset,
    with_payload=True,
    with_vectors=[settings.qdrant_vector_name],
)
```

Unlike a similarity search, the `scroll()` method allows us to iterate through the collection without ranking points by their relevance to a query.

We execute the evaluation using the following command:

```bash
uv run python -m evaluation.post_migration_data_integrity
```

![Post-migration data integrity evaluation](images/17-post-migration-data-integrity-evaluation.png)

*Figure 21 — Internal data integrity validation of the migrated Qdrant collection.*

All 1,000 products were successfully retrieved, with no missing embeddings, invalid dimensions, invalid vectors, or duplicate product IDs. The original embedding dimension of 1,536 was also preserved.

The results match all seven data integrity metrics recorded in our pre-migration baseline. However, matching these metrics alone does not guarantee that the content of each individual record was preserved.

#### Comparing Data Across Both Databases

After validating the internal integrity of the Qdrant collection, we compare each migrated product with its corresponding record in the pgvector baseline.

The comparison uses the original PostgreSQL product ID preserved in the Qdrant payload, rather than the Qdrant point identifier.

Product names, descriptions, and categories are compared directly. For prices, we use `Decimal` to compare numerical values independently of their representation.

```python
original_price = Decimal(original)
migrated_price = Decimal(str(migrated))

return original_price == migrated_price
```

This validation is particularly important because it allows us to verify whether the SQL view introduced earlier successfully resolved the price conversion issue across the entire dataset.

#### Validating Vector Consistency

Since Qdrant normalizes vectors when using the cosine distance metric, comparing individual vector components for exact equality would not be an appropriate validation strategy for our migration.

Instead, we calculate the cosine similarity between each original embedding and its migrated counterpart, using a similarity threshold of `0.999999` to account for floating-point precision.

This approach allows us to verify whether the original vector direction was preserved, regardless of normalization.

![Cross-database data consistency](images/18-cross-database-data-consistency.png)

*Figure 22 — Cross-database comparison of product IDs, metadata, prices, and embeddings.*

The results confirm that all 1,000 products were successfully matched against the original baseline, with no missing or unexpected product IDs and no metadata, price, or vector mismatches.

Both the minimum and mean cosine similarity were reported as `1.000000000000`, confirming that all migrated embeddings preserved their original direction within the numerical tolerance defined for this evaluation.

These results also validate the SQL view as an effective data adaptation layer for our dataset, as all migrated prices remained numerically consistent with their original PostgreSQL values.

Most importantly, the migration preserved the existing embeddings without requiring a new embedding generation process.

The evaluation results are saved in `results/post_migration/data_integrity.json`, providing a record of the validation.

### Post-Migration Retrieval Consistency

Preserving the original data and embeddings is essential, but it does not necessarily guarantee that both vector databases will return the same search results.

The next step is therefore to evaluate whether the migration preserved the behavior of our retrieval layer, including semantic search, metadata filtering, result ranking, and similarity scores.

For this purpose, we created the [`evaluation/post_migration_retrieval_consistency.py`](../evaluation/post_migration_retrieval_consistency.py) script.

#### Reusing the Original Evaluation Baseline

To ensure a consistent comparison, we reuse the `results/baseline/retrieval_results.json` file generated before the migration.

The evaluation uses the same 20 queries defined in [`evaluation/queries.jsonl`](../evaluation/queries.jsonl), distributed across four scenarios:

- **Dense Search:** semantic search without metadata filters.
- **Category Filter:** semantic search restricted to a specific product category.
- **Combined Filters:** semantic search combined with category and price restrictions.
- **No Matching Products:** queries with filters expected to return empty results.

Each scenario contains five queries, with `top_k` set to 5.

An important methodological decision is to reuse the original query embeddings stored in the baseline instead of generating new ones. This allows us to compare the retrieval behavior of both databases using exactly the same input vectors.

As a result, this evaluation does not require a running MLflow AI Gateway or new requests to the embedding model. It also does not require an active PostgreSQL connection, since the original retrieval results are already available in the baseline.

We execute the evaluation using the following command:

```bash
uv run python -m evaluation.post_migration_retrieval_consistency
```

#### Functional Retrieval Validation

The first part of the evaluation applies the same functional validation criteria established before the migration.

We verify whether the retrieved products respect the metadata filters, whether the number of results is within the requested limit, whether product IDs are unique, and whether queries without matching products correctly return empty results.

![Post-migration retrieval evaluation](images/19-post-migration-retrieval-consistency.png)

*Figure 23 — Functional retrieval evaluation across the four original search scenarios.*

All 20 queries passed successfully, achieving a 100% functional success rate, with no filter violations and all five expected empty results correctly handled.

These results match the functional evaluation obtained with pgvector before the migration.

However, functional success alone does not guarantee retrieval consistency. Two databases may return valid results while retrieving different products or ranking them differently.

For this reason, we introduce an additional comparative evaluation.

#### Cross-Database Retrieval Consistency

The second part of the evaluation compares the results returned by Qdrant against the original pgvector results for each query.

The following metrics are used to evaluate retrieval consistency:

| Metric | Purpose |
|---|---|
| Retrieved Count Match | Verifies whether both databases return the same number of products. |
| Top-K Overlap | Measures how many retrieved products are shared between both result sets. |
| Exact Ranking Match | Verifies whether the same products appear in the same order. |
| Top-1 Match | Verifies whether the highest-ranked product remains unchanged. |
| Absolute Score Difference | Measures numerical differences between the similarity scores of matching products. |
| Scores Within Tolerance | Verifies whether score differences remain within the defined numerical tolerance. |

While Top-K overlap measures the consistency of the retrieved products, exact ranking and Top-1 matches allow us to evaluate whether their relative ordering was preserved.

For similarity scores, we define an absolute numerical tolerance of `0.000001` to account for potential floating-point differences between the two database implementations.

![Cross-database retrieval consistency](images/20-post-migration-consistency-byCenario.png)

*Figure 24 — Retrieval consistency by scenario and consolidated cross-database comparison.*

The results demonstrate complete retrieval consistency across all 20 evaluated queries.

For the 15 non-empty queries, both databases achieved a mean and minimum Top-K overlap of 100%, with identical rankings and identical Top-1 results. The remaining five queries correctly returned empty results in both databases.

In total, 75 similarity scores were compared, and all of them remained within the defined numerical tolerance.

The mean absolute score difference was approximately `5.28 × 10⁻⁸`, while the maximum absolute difference was approximately `1.64 × 10⁻⁷`. Both values are well below the tolerance established for this evaluation.

These small numerical differences did not affect the retrieved products or their ranking in any of the evaluated scenarios.

The evaluation results are saved in `results/post_migration/retrieval_results.json`, allowing us to inspect and compare individual query results.

#### Interpreting the Evaluation Results

From a RAG perspective, retrieval consistency is particularly important because the retrieved products provide the context used by the LLM to generate its responses.

By preserving the retrieved products and their ranking across all evaluated non-empty queries, the migration also preserved the selection and ordering of the information available to the generation layer for these scenarios.

Combined with the data integrity evaluation and automated regression tests, these results provide evidence that the migration preserved the expected behavior of our RAG application without requiring changes to its core retrieval and generation logic.

It is important to highlight that this evaluation focuses on migration consistency rather than absolute retrieval quality or database performance. We use pgvector as our reference implementation, not as an independently established ground truth for semantic relevance.

The results are specific to our dataset of 1,000 products, 1,536-dimensional embeddings, 20 evaluation queries, and the configuration used in this laboratory. Larger datasets, different filtering conditions, and other indexing configurations may produce different results.

## Conclusion

In this hands-on lab, we successfully migrated the vector storage layer of an existing RAG application from pgvector to Qdrant Cloud without regenerating embeddings, modifying the original relational database schema, or rewriting the core RAG pipeline.

The combination of loose coupling, dependency injection, and a well-defined retrieval contract simplified the integration, while the SQL View provided an effective solution to the observed data type incompatibility. The post-migration evaluation confirmed data consistency across all 1,000 products, successful execution of all 20 regression tests, and 100% Top-K overlap with identical rankings across all 15 non-empty evaluation queries.

Beyond the migration itself, this lab demonstrates how architectural decisions and systematic evaluation can reduce the risks associated with infrastructure changes in AI applications. PostgreSQL and Qdrant can coexist as complementary technologies, each handling distinct responsibilities within the same architecture.
