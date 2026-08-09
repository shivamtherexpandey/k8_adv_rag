import os
import re
import time
from typing import Generator, Tuple
from sentence_transformers import SentenceTransformer
from pymongo import MongoClient, InsertOne

BATCH_CHUNK_SIZE = 200
EMBED_BATCH_SIZE = 32
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "k8s_rag"
COLLECTION_NAME = "chunks_v1"
ROOT_PATH = "knowledge_base/website/content/en/docs/concepts/"

# DB Connection
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

# Embedding: BAAI BGE -> Technical Document Embedding.
model = SentenceTransformer(EMBEDDING_MODEL)

# Load All Files
def load_markdown_files(root_path: str) -> Generator[Tuple[str, str], None, None]:
    """
    Recursively reads .md files, cleans Kubernetes-specific noise,
    and yields (file_path, cleaned_text).
    """

    for dirpath, _, filenames in os.walk(root_path):
        for file in filenames:

            if not file.endswith(".md"):
                continue

            full_path = os.path.join(dirpath, file)

            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    text = f.read()

                # Remove frontmatter
                text = re.sub(r"---[\s\S]*?---", "", text)

                # Remove Hugo shortcodes {{< ... >}}, {{% ... %}}
                text = re.sub(r"\{\{<[\s\S]*?>\}\}", "", text)
                text = re.sub(r"\{\{%[\s\S]*?%\}\}", "", text)

                # Normalize whitespace
                text = re.sub(r"\n{3,}", "\n\n", text).strip()

                yield full_path, text

            except Exception as e:
                print(f"[ERROR] {full_path}: {e}")

# Prepare Chunks
def build_chunks(file_path: str, content: str, max_tokens: int = 600):
    """
    Recursive chunking + metadata preparation for MongoDB + vector DB.
    """

    # Step 1: split by headings first (Kubernetes docs are structure-heavy)
    sections = re.split(r"\n(?=##+ )", content)

    chunks = []

    for section in sections:

        words = section.split()

        # If small enough, keep as single chunk
        if len(words) <= max_tokens:
            chunks.append(section.strip())
            continue

        # Otherwise split by paragraphs
        paragraphs = section.split("\n\n")

        buffer = []

        for para in paragraphs:
            if len(" ".join(buffer + [para]).split()) > max_tokens:
                if buffer:
                    chunks.append("\n\n".join(buffer).strip())
                buffer = [para]
            else:
                buffer.append(para)

        if buffer:
            chunks.append("\n\n".join(buffer).strip())

    # Step 2: attach metadata
    output = []

    for i, chunk in enumerate(chunks):
        if chunk:
            output.append({
                "doc_path": file_path,
                "chunk_index": i,
                "content": chunk,
                "metadata": {
                    "source": file_path,
                    "chunk_index": i,
                    "token_count": len(chunk.split()),
                    "tokenizer": "word",
                    "has_code": "```" in chunk
                }
            })

    return output

# Prepare Embeddings of Chunks
def embed_chunk(chunk_data: dict):
    """
    Adds embedding to a processed chunk.
    """

    text = chunk_data["content"]

    # Generate embedding
    embedding = model.encode(text, normalize_embeddings=True)

    # Attach embedding
    chunk_data["embedding"] = embedding.tolist()

    return chunk_data

def embed_batch(chunks: list[dict], batch_size: int = 32):
    """
    Takes chunks and returns chunks with embeddings added.
    """

    enriched = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        texts = [c["content"] for c in batch]

        embeddings = model.encode(
            texts,
            normalize_embeddings=True
        )

        for chunk, emb in zip(batch, embeddings):
            chunk["embedding"] = emb.tolist()
            enriched.append(chunk)

    return enriched
# Prepare MetaData for Hybrid Search

# Save Chunk + MetaData into MongoDB
def store_chunks(chunks: list[dict]):
    """
    Bulk inserts chunks into MongoDB.
    """

    operations = []

    for chunk in chunks:
        operations.append(InsertOne(chunk))

    if operations:
        collection.bulk_write(operations)

    return len(operations)

if __name__ == "__main__":

    buffer = []
    counter = 0
    file_counter = 0
    start = time.time()

    for file_path, content in load_markdown_files(ROOT_PATH):

        file_counter += 1
        print(f"\n[FILE] Processing: {file_path}")

        chunks = build_chunks(file_path, content)
        print(f"[FILE] Chunks generated: {len(chunks)}")

        for i, chunk in enumerate(chunks):
            print(f"[CHUNK] File {file_counter} | Chunk {i+1}/{len(chunks)}")

            buffer.append(chunk)

            # Flush when batch is ready
            if len(buffer) >= BATCH_CHUNK_SIZE:

                print(f"\n[BATCH] Embedding + Storing {len(buffer)} chunks...")

                enriched_chunks = embed_batch(
                    buffer,
                    batch_size=EMBED_BATCH_SIZE
                )

                store_chunks(enriched_chunks)

                counter += len(buffer)
                print(f"[BATCH] Completed | Total stored: {counter}\n")

                buffer = []

    # Flush remaining chunks
    if buffer:

        print(f"\n[FINAL BATCH] Processing remaining {len(buffer)} chunks...")

        enriched_chunks = embed_batch(
            buffer,
            batch_size=EMBED_BATCH_SIZE
        )

        store_chunks(enriched_chunks)

        counter += len(buffer)

    print("\n==============================")
    print(f"Files processed   : {file_counter}")
    print(f"Chunks processed  : {counter}")
    print(f"Time taken        : {time.time() - start:.2f}s")
    print("==============================")