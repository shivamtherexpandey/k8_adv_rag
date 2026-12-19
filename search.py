import os
import faiss
import numpy as np
from google.genai import Client
from rank_bm25 import BM25Okapi
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder

# Configurations
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

RERANKER_MODEL = "BAAI/bge-reranker-base"

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "k8s_rag"
COLLECTION_NAME = "chunks_v1"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GENERATION_MODEL = "gemini-2.5-flash"
model_client = Client(api_key=GEMINI_API_KEY)

# Embeddings
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

# Re-Ranking Model
reranker = CrossEncoder(RERANKER_MODEL)

client = MongoClient(MONGO_URI)
collection = client[DB_NAME][COLLECTION_NAME]

# Load Data from DB
def load_chunks_from_mongodb():
    """
    Load all chunk documents into memory.
    """

    documents = list(
        collection.find(
            {},
            {
                "_id": 0,
                "content": 1,
                "embedding": 1,
                "metadata": 1,
                "doc_path": 1,
                "chunk_index": 1
            }
        )
    )

    print(f"[INFO] Loaded {len(documents)} chunks from MongoDB")

    return documents

# Form Vector Indices and BM25 Indices
def build_faiss_index(documents):
    """
    Build FAISS vector index.
    """

    embeddings = np.array(
        [doc["embedding"] for doc in documents],
        dtype=np.float32
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print(
        f"[INFO] FAISS index created "
        f"with {index.ntotal} vectors"
    )

    return index

def build_bm25_index(documents):
    """
    Build BM25 index from chunk text.
    """

    corpus = [
        doc["content"].lower().split()
        for doc in documents
    ]

    bm25 = BM25Okapi(corpus)

    print(
        f"[INFO] BM25 index created "
        f"with {len(corpus)} documents"
    )

    return bm25

# Retrieve Vector Search -> 15 Chunks
def retrieve_top_k_faiss(
    query,
    faiss_index,
    documents,
    k: int = 15,
    threshold: float = 0.70
):
    """
    Retrieve top-k FAISS results with similarity threshold filtering.
    """

    # STEP 1: Embed query
    query_embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    )

    query_vector = np.array([query_embedding], dtype=np.float32)

    # STEP 2: FAISS search
    scores, indices = faiss_index.search(query_vector, k)

    indices = indices[0]
    scores = scores[0]

    results = []

    # STEP 3: Filter by threshold
    for idx, score in zip(indices, scores):

        if idx == -1:
            continue

        if score < threshold:
            continue

        doc = documents[idx]

        results.append({
            "score": float(score),
            "content": doc["content"],
            "metadata": doc.get("metadata", {}),
            "doc_path": doc.get("doc_path"),
            "chunk_index": doc.get("chunk_index")
        })

    return results

# Retrieve Keyword Search -> 15 Chunks
def retrieve_top_k_bm25(
    query: str,
    bm25_index,
    documents,
    k: int = 15
):
    """
    Retrieve top-k relevant chunks using BM25.
    """

    # STEP 1: tokenize query
    tokenized_query = query.lower().split()

    # STEP 2: get BM25 scores for all docs
    scores = bm25_index.get_scores(tokenized_query)

    # STEP 3: rank documents by score
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    # STEP 4: build results
    results = []

    for idx in ranked_indices:

        score = scores[idx]
        doc = documents[idx]

        # optional safety filter (avoid noise)
        if score <= 0:
            continue

        results.append({
            "score": float(score),
            "content": doc["content"],
            "metadata": doc.get("metadata", {}),
            "doc_path": doc.get("doc_path"),
            "chunk_index": doc.get("chunk_index")
        })

    return results

# Re-Ranking Chunks -> 10 Chunks
def rerank_chunks(query, chunks, top_k: int = 10):
    """
    Cross-encoder reranking over retrieved chunks.
    """

    if not chunks:
        return []

    # STEP 1: Build model inputs
    pairs = [
        (query, chunk["content"])
        for chunk in chunks
    ]

    # STEP 2: Predict relevance scores
    scores = reranker.predict(pairs)

    # STEP 3: Attach scores
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    # STEP 4: Sort by reranker score
    chunks = sorted(
        chunks,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return chunks[:top_k]

def merge_results(vector_results, keyword_results):
    """
    Merge FAISS + BM25 results and remove duplicates.
    """

    seen = set()
    merged = []

    for r in vector_results + keyword_results:

        key = (r["doc_path"], r["chunk_index"])

        if key in seen:
            continue

        seen.add(key)
        merged.append(r)

    return merged

# Add Adjacent Neighbhors
def expand_with_neighbors(chunks, doc_map, window: int = 1):
    """
    Add adjacent chunks before reranking.
    """

    expanded = {}
    
    for chunk in chunks:

        key = (chunk["doc_path"], chunk["chunk_index"])

        # include current chunk
        expanded[key] = chunk

        # add neighbors
        for i in range(1, window + 1):

            prev_key = (chunk["doc_path"], chunk["chunk_index"] - i)
            next_key = (chunk["doc_path"], chunk["chunk_index"] + i)

            if prev_key in doc_map:
                expanded[prev_key] = {
                    "content": doc_map[prev_key]["content"],
                    "metadata": doc_map[prev_key]["metadata"],
                    "doc_path": doc_map[prev_key]["doc_path"],
                    "chunk_index": doc_map[prev_key]["chunk_index"],
                }

            if next_key in doc_map:
                expanded[next_key] = {
                    "content": doc_map[next_key]["content"],
                    "metadata": doc_map[next_key]["metadata"],
                    "doc_path": doc_map[next_key]["doc_path"],
                    "chunk_index": doc_map[next_key]["chunk_index"],
                }

    return list(expanded.values())

# Generate Context Rich Response
def build_prompt(query, chunks):
    """
    Creates grounded prompt using retrieved context only.
    """

    context = "\n\n".join(
        [
            f"[Chunk {i+1}]\n{c['content']}"
            for i, c in enumerate(chunks)
        ]
    )

    prompt = f"""
        You are a senior Kubernetes expert assistant.

        RULES:
        - Answer ONLY using the provided context.
        - Do NOT use external knowledge.
        - If the answer is not in the context, say:
        "I don't have enough information in the provided context."
        - Do NOT hallucinate or assume anything.
        - Stay strictly within Kubernetes domain.
        - Be precise and technical.
        - Response needs to be in plain text.
        - Use Separators to show results in points.

        CONTEXT:
        {context}

        QUESTION:
        {query}

        FINAL ANSWER:
    """

    return prompt

def generate_response(query, chunks):
    """
    Generates Kubernetes-grounded response using Gemini 2.5 Flash.
    """

    prompt = build_prompt(query, chunks)
    response = model_client.models.generate_content(
        contents=prompt,
        model=GENERATION_MODEL,
    )
    return response.text

def expand_query(query: str):
    """
    Expand user query with Kubernetes-related keywords
    to improve retrieval quality.
    """

    prompt = f"""
        You are a Kubernetes search query optimizer.

        Your task is to enrich the user's query with related Kubernetes terminology.

        RULES:
        - Keep the original intent unchanged.
        - Add synonyms and closely related Kubernetes concepts.
        - Do NOT answer the question.
        - Do NOT explain anything.
        - Return only the expanded search query.
        - Keep the result concise (1-2 lines).

        USER QUERY:
        {query}

        EXPANDED QUERY:
    """

    response = model_client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    return response.text.strip()

# Script Content
if __name__ == "__main__":

    print("\n==============================")
    print(" Kubernetes RAG CLI ")
    print(" Type 'exit' to quit ")
    print("==============================\n")

    # STEP 1: Load system once
    documents = load_chunks_from_mongodb()

    faiss_index = build_faiss_index(documents)
    bm25_index = build_bm25_index(documents)

    print("[INFO] Search indices ready\n")

    # STEP 2: CLI loop
    while True:

        user_query = input("\nEnter your Kubernetes question: ").strip()

        if user_query.lower() in ["exit", "quit", "q"]:
            print("\n[INFO] Exiting RAG system. Goodbye!\n")
            break

        if not user_query:
            print("[WARN] Empty query. Please try again.")
            continue

        print("\n[INFO] Processing query...\n")

        combined_query = f"""
            Original Query:
            {user_query}

            Expanded Search Terms:
            {expand_query(user_query)}
        """

        # VECTOR SEARCH
        vector_search_results = retrieve_top_k_faiss(
            combined_query,
            faiss_index,
            documents
        )

        print(f'[INFO] Vector Search Results: {len(vector_search_results)} chunks')

        # BM25 SEARCH
        keyword_search_results = retrieve_top_k_bm25(
            combined_query,
            bm25_index,
            documents
        )
        print(f'[INFO] Keyword Search Results: {len(keyword_search_results)} chunks')

        # MERGE
        merged_chunks = merge_results(vector_search_results, keyword_search_results)

        # EXPAND CONTEXT
        doc_map = {
            (doc["doc_path"], doc["chunk_index"]): doc
            for doc in documents
        }

        expanded_chunks = expand_with_neighbors(
            merged_chunks,
            doc_map,
            window=1
        )

        print(f"[INFO] Expanded Chunks: {len(expanded_chunks)}")

        # RERANK
        top_k_chunks = rerank_chunks(combined_query, expanded_chunks)

        print(f"[INFO] Re-Ranked Chunks: {len(top_k_chunks)}")

        # Debugging Logs
        # from pprint import pprint
        # pprint(top_k_chunks)

        # GENERATE RESPONSE
        final_response = generate_response(combined_query, top_k_chunks)

        print("\n================ RESPONSE ================\n")
        print(final_response)
        print("\n=========================================\n")