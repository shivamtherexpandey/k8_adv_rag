# Kubernetes Advanced RAG PoC

This repository demonstrates an Advanced Retrieval-Augmented Generation pipeline over Kubernetes documentation.

The project is intentionally built as a proof of concept: source documents are processed and stored in MongoDB, while the search indexes used for retrieval are built in memory at runtime after reading the chunk data back from MongoDB.

## What This PoC Shows

- Markdown ingestion from the Kubernetes documentation source tree
- Kubernetes-aware document cleanup for Hugo frontmatter and shortcodes
- Structure-aware chunking based on markdown headings and paragraphs
- Dense embeddings using `BAAI/bge-small-en-v1.5`
- MongoDB-backed chunk and metadata storage
- In-memory FAISS vector search index
- In-memory BM25 keyword search index
- Hybrid retrieval by combining semantic and lexical results
- Query expansion using Gemini before retrieval
- Neighbor chunk expansion for additional local context
- Cross-encoder reranking using `BAAI/bge-reranker-base`
- Grounded answer generation using Gemini with strict context-only prompting

## Architecture

```text
Kubernetes Markdown Docs
        |
        v
load.py
        |
        |-- clean markdown
        |-- split into chunks
        |-- generate embeddings
        |-- attach metadata
        v
MongoDB: k8s_rag.chunks_v1
        |
        v
search.py startup
        |
        |-- load all chunks from MongoDB
        |-- build FAISS index in memory
        |-- build BM25 index in memory
        v
CLI Question
        |
        |-- query expansion
        |-- vector retrieval
        |-- keyword retrieval
        |-- result merge + deduplication
        |-- neighbor expansion
        |-- cross-encoder reranking
        |-- grounded LLM response
        v
Final Kubernetes Answer
```

## Files

### `load.py`

`load.py` prepares the knowledge base and stores it in MongoDB.

It reads markdown files from:

```python
knowledge_base/website/content/en/docs/concepts/
```

For each markdown file, it:

1. Removes markdown frontmatter.
2. Removes Hugo shortcodes such as `{{< ... >}}` and `{{% ... %}}`.
3. Normalizes whitespace.
4. Splits content into chunks using headings first, then paragraphs.
5. Adds metadata such as source path, chunk index, token count, tokenizer type, and code-block presence.
6. Generates normalized dense embeddings with `BAAI/bge-small-en-v1.5`.
7. Stores chunk documents in MongoDB using batched inserts.

Stored documents include:

```json
{
  "doc_path": "source markdown path",
  "chunk_index": 0,
  "content": "chunk text",
  "metadata": {
    "source": "source markdown path",
    "chunk_index": 0,
    "token_count": 123,
    "tokenizer": "word",
    "has_code": false
  },
  "embedding": [0.01, 0.02, "..."]
}
```

### `search.py`

`search.py` runs the interactive RAG CLI.

At startup, it loads all chunk documents from MongoDB and builds two runtime indexes:

- FAISS `IndexFlatIP` for dense vector similarity search
- BM25 index for keyword-based lexical search

These indexes are not persisted. They are rebuilt in memory every time the search process starts.

For each user question, the retrieval flow is:

1. Expand the query with Kubernetes-related terms using Gemini.
2. Retrieve semantic matches from FAISS.
3. Retrieve keyword matches from BM25.
4. Merge both result sets and remove duplicate chunks.
5. Add neighboring chunks from the same source document.
6. Rerank candidates with `BAAI/bge-reranker-base`.
7. Send only the top reranked chunks to Gemini.
8. Generate a grounded plain-text answer using the retrieved context.

## Advanced RAG Techniques Used

### Hybrid Search

The application combines two retrieval strategies:

- Dense vector search captures semantic similarity, even when the query and document use different wording.
- BM25 keyword search captures exact Kubernetes terms, resource names, API concepts, and command-oriented language.

This helps the system retrieve both conceptually relevant chunks and chunks containing precise Kubernetes terminology.

### Query Expansion

Before retrieval, the user question is expanded with related Kubernetes terms. For example, a question about pod placement may be expanded with terms like scheduling, node affinity, taints, tolerations, and topology spread constraints.

The expanded query is used for both vector and BM25 retrieval.

### Context Expansion

After initial retrieval, the system adds adjacent chunks from the same source document. This helps recover context that may have been split across chunk boundaries.

The current implementation uses a neighbor window of `1`, meaning one previous and one next chunk can be added for each retrieved chunk.

### Cross-Encoder Reranking

Initial hybrid retrieval may return a broad candidate set. The reranker scores each query/chunk pair directly and selects the best chunks for generation.

This improves final context quality before the LLM sees it.

### Grounded Generation

The generation prompt instructs the model to answer only from retrieved context. If the context is insufficient, the model is instructed to say:

```text
I don't have enough information in the provided context.
```

This keeps the final response tied to the retrieved Kubernetes documentation instead of relying on external model knowledge.

## Data Flow

### Ingestion

Run `load.py` to populate MongoDB:

```bash
python load.py
```

This will:

- scan the Kubernetes documentation folder
- build chunks
- generate embeddings
- store the chunk records in MongoDB

### Search

Run `search.py` to start the CLI:

```bash
python search.py
```

At startup, it will:

- load chunks from MongoDB
- build the FAISS index in memory
- build the BM25 index in memory
- wait for Kubernetes questions

Exit the CLI with:

```text
exit
```

## Configuration

The main configuration values are defined inside `load.py` and `search.py`.

```python
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"
MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "k8s_rag"
COLLECTION_NAME = "chunks_v1"
GENERATION_MODEL = "gemini-2.5-flash"
```

`load.py` also defines:

```python
ROOT_PATH = "knowledge_base/website/content/en/docs/concepts/"
BATCH_CHUNK_SIZE = 200
EMBED_BATCH_SIZE = 32
```

## Requirements

This PoC expects:

- Python 3
- MongoDB running locally on `mongodb://localhost:27017`
- Kubernetes documentation available under `knowledge_base/website`
- Python packages for:
  - `pymongo`
  - `sentence-transformers`
  - `faiss`
  - `numpy`
  - `rank-bm25`
  - `google-genai`

Install dependencies according to your environment. For example:

```bash
pip install pymongo sentence-transformers faiss-cpu numpy rank-bm25 google-genai
```

## Important Notes

- This is a PoC, not a production RAG service.
- MongoDB stores chunks, metadata, and embeddings.
- FAISS and BM25 indexes are built in memory at application startup.
- Indexes are not persisted to disk.
- Large document collections will increase startup time and memory usage.
- API keys should be moved to environment variables before using this outside local experimentation.

## Example Questions

```text
What is a Kubernetes Deployment?
```

```text
How do taints and tolerations affect pod scheduling?
```

```text
What is the difference between a ConfigMap and a Secret?
```

```text
How does Kubernetes handle node pressure?
```

## Summary

This project showcases an Advanced RAG retrieval pipeline for Kubernetes documentation. It goes beyond basic vector search by combining hybrid retrieval, query expansion, neighbor context expansion, reranking, and context-grounded generation.

The key design choice is that MongoDB acts as the persistent chunk store, while FAISS and BM25 are rebuilt in memory for each search session. This keeps the PoC simple and easy to inspect while still demonstrating the core retrieval techniques used in more mature RAG systems.
