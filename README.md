# Kubernetes Advanced RAG PoC

This project implements a retrieval-augmented generation (RAG) workflow over Kubernetes Markdown documentation. `load.py` prepares and stores searchable chunks; `search.py` retrieves relevant chunks and asks Gemini to produce an answer grounded in those chunks.

## Workflow diagram

The Mermaid source is also available as [`rag_workflow.mmd`](rag_workflow.mmd).

```mermaid
flowchart LR
  subgraph Ingestion[Offline ingestion — load.py]
    A[Raw Kubernetes website Markdown<br/>knowledge_base/website/content/en/docs/concepts] --> B[Clean frontmatter, Hugo shortcodes<br/>and excess whitespace]
    B --> C[Heading and paragraph chunking<br/>up to 600 whitespace-delimited words]
    C --> D[Attach source and chunk metadata]
    D --> E[BAAI/bge-small-en-v1.5<br/>normalized chunk embeddings]
    E --> F[(MongoDB<br/>k8s_rag.chunks_v1<br/>text + metadata + embedding)]
  end

  subgraph Retrieval[Per search process — search.py]
    F --> G[Load all stored chunks]
    G --> H[Build in-memory FAISS<br/>IndexFlatIP]
    G --> I[Build in-memory BM25<br/>keyword index]
    Q[User question] --> X[Gemini 2.5 Flash<br/>query expansion]
    X --> J[Expanded query]
    J --> K[FAISS dense search<br/>top 15, score at least 0.70]
    J --> L[BM25 lexical search<br/>top 15 positive scores]
    H --> K
    I --> L
    K --> M[Merge and deduplicate]
    L --> M
    G --> N[Neighbor lookup by source<br/>one chunk either side]
    M --> O[Add adjacent chunks]
    N --> O
    O --> P[BAAI/bge-reranker-base<br/>cross-encoder reranking, top 10]
    P --> R[Gemini 2.5 Flash<br/>context-grounded answer]
    J --> R
    R --> S[Answer in CLI]
  end
```

## 1. Ingestion and load strategy

Run `load.py` after placing the Kubernetes website Markdown tree at the configured path:

```text
knowledge_base/website/content/en/docs/concepts/
```

The loader walks this directory recursively and reads `.md` files as UTF-8. For each file it:

1. Removes YAML-style frontmatter delimited by `---`.
2. Removes Hugo shortcodes in `{{< ... >}}` and `{{% ... %}}` forms. This strips the shortcode markup and its enclosed text, if any.
3. Collapses runs of three or more newline characters and trims the result.
4. Splits content at Markdown headings of level two or deeper (`## ` and `### ` etc.). This keeps many topic sections together instead of cutting at arbitrary positions.
5. Keeps a section of up to 600 whitespace-delimited words as one chunk. Larger sections are split at blank-line paragraph boundaries, packing paragraphs into chunks up to the same limit.
6. Adds `doc_path`, a per-file `chunk_index`, and metadata for source path, index, whitespace-delimited word count, tokenizer label (`word`), and whether a triple-backtick code fence occurs.
7. Encodes chunk text with `BAAI/bge-small-en-v1.5` from Sentence Transformers, with `normalize_embeddings=True`.
8. Writes chunk records to MongoDB in bulk batches.

The 600 limit is a word-count heuristic, not the model's tokenizer token count. A single paragraph longer than the limit is not split further and can therefore produce an oversized chunk. The heading boundary also only recognizes level-two-or-deeper headings. These are practical properties of the current implementation.

### Why these ingestion choices?

- Removing frontmatter and Hugo shortcodes reduces website publishing artifacts in the text that is embedded and searched.
- Heading-first, paragraph-second splitting preserves document structure and aims to keep related explanation together. Smaller passages are easier to match to a focused question and constrain the amount of context sent to generation.
- Source and chunk identifiers allow search results to be traced to their originating file, and let retrieval add adjacent chunks.
- `bge-small-en-v1.5` creates compact dense vectors for semantic matching. Normalizing vectors lets FAISS inner product scores act as cosine-similarity scores for these embeddings.
- Batch embedding (32 texts per model call) and database writes (up to 200 chunks per flush) reduce per-item overhead.

Each MongoDB document has this general shape:

```json
{
  "doc_path": "knowledge_base/.../some-page.md",
  "chunk_index": 0,
  "content": "Text from one chunk...",
  "metadata": {
    "source": "knowledge_base/.../some-page.md",
    "chunk_index": 0,
    "token_count": 123,
    "tokenizer": "word",
    "has_code": false
  },
  "embedding": [0.01, -0.02]
}
```

Despite the `token_count` field name, the value is `len(chunk.split())`, a whitespace-delimited word count.

## 2. Storage and search startup

MongoDB is the persistent store for chunk text, metadata, and vectors. The configured location is `mongodb://localhost:27017`, database `k8s_rag`, collection `chunks_v1`.

When `search.py` starts, it reads every chunk document into process memory and builds two indexes from that same list:

- **FAISS `IndexFlatIP`** stores the vectors in an exact inner-product index. Since ingestion and query vectors are both normalized, the inner product corresponds to cosine similarity. The flat index compares against all stored vectors; it is simple and exact, but its search cost grows with corpus size.
- **BM25Okapi** indexes lowercased text split on whitespace. BM25 is a lexical relevance method that rewards query terms found in a document while accounting for term frequency and document length. It can match exact Kubernetes names and terms even when semantic similarity is weak.

These indexes are built in memory each time the search process starts. MongoDB does not run vector search here, and the FAISS/BM25 indexes are not persisted. Startup therefore reads the whole collection and rebuilds both indexes.

## 3. Query, retrieval, and generation

The CLI processes each non-empty question through these steps:

1. **Query expansion — Gemini 2.5 Flash.** Gemini is prompted to retain the user's intent and add concise Kubernetes synonyms and related terminology. The original and expanded text are combined and used as the retrieval query. This can help bridge vocabulary differences between a question and documentation.
2. **Dense retrieval — BGE + FAISS.** The combined query is embedded with the same normalized `BAAI/bge-small-en-v1.5` model. FAISS returns up to 15 nearest chunks, and results below the configured score threshold of `0.70` are dropped. Dense retrieval helps find related meaning when phrasing differs.
3. **Lexical retrieval — BM25.** BM25 scores all indexed chunks against the combined query and returns up to 15 highest-scoring chunks, discarding zero or negative scores. This helps with exact names, acronyms, and terminology.
4. **Hybrid merge.** The vector and BM25 lists are concatenated in that order and deduplicated by `(doc_path, chunk_index)`. The implementation does not combine or normalize the two score types; merge order is not itself a unified relevance ranking.
5. **Neighbor expansion.** For each candidate, the code adds the preceding and following chunk from the same file when present. This can restore context cut by chunk boundaries. Added neighbors are also candidates for the reranker.
6. **Cross-encoder reranking — `BAAI/bge-reranker-base`.** Each candidate is scored together with the combined query as a query/passage pair. Unlike the embedding model's independent query and document vectors, the cross-encoder evaluates the pair jointly, allowing more detailed relevance comparisons. Candidates are sorted by this score and capped at 10.
7. **Grounded generation — Gemini 2.5 Flash.** The top chunks are assembled into a prompt with the question. The prompt directs Gemini to answer only from the supplied context and to say `I don't have enough information in the provided context.` when the context does not contain the answer. The generated text is printed in the CLI.

## 4. Run it

Requirements include Python 3, MongoDB running at the configured URI, the Kubernetes documentation at the configured source path, and the libraries imported by the scripts: `pymongo`, `sentence-transformers`, `faiss` (commonly installed as `faiss-cpu`), `numpy`, `rank-bm25`, and `google-genai`.

Install the packages in your Python environment, for example:

```bash
pip install pymongo sentence-transformers faiss-cpu numpy rank-bm25 google-genai
```

Set a Gemini API key for query expansion and answer generation:

```bash
export GEMINI_API_KEY="your-api-key"
```

Then ingest the documents and launch the interactive search CLI:

```bash
python load.py
python search.py
```

Type a Kubernetes question at the prompt. Enter `exit`, `quit`, or `q` to leave.

## 5. Configuration

The current settings are constants in the scripts:

| Setting | Value | Used for |
| --- | --- | --- |
| `ROOT_PATH` | `knowledge_base/website/content/en/docs/concepts/` | Markdown input to `load.py` |
| `BATCH_CHUNK_SIZE` | `200` | Chunk buffer size before embedding and storage |
| `EMBED_BATCH_SIZE` | `32` | Texts encoded per embedding batch |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Chunk and query embeddings |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Query/chunk cross-encoder scoring |
| `MONGO_URI` | `mongodb://localhost:27017` | MongoDB connection |
| `DB_NAME` / `COLLECTION_NAME` | `k8s_rag` / `chunks_v1` | Chunk collection |
| `GENERATION_MODEL` | `gemini-2.5-flash` | Query expansion and final response |
| Vector retrieval | top 15, threshold `0.70` | FAISS candidates |
| Keyword retrieval | top 15, score greater than 0 | BM25 candidates |
| Neighbor window | `1` | One preceding and following chunk |
| Reranked output | top 10 | Context passed to Gemini |

## Current implementation notes

- `load.py` uses `InsertOne` bulk writes and does not clear or upsert existing records. Running it repeatedly can insert duplicate chunks; the loader has no ingestion versioning or replacement logic.
- `search.py` expects the MongoDB collection to contain chunks with embeddings. An empty collection cannot produce a usable FAISS vector dimension.
- Query expansion and answer generation both call Gemini, so each question makes two model requests in addition to local embedding, retrieval, and reranking.
- The source documents provide the knowledge base; retrieved passages are included as context, while the system prompt asks the generation model to stay within that context.
- This repository is a proof of concept: all chunks and both retrieval indexes are loaded into memory, and no index persistence, access control, or operational service layer is implemented.
