"""
vector_store.py
Reads chunks from JSON, generates embeddings via Ollama,
and stores everything in ChromaDB with metadata.

Design choice: Option B — single collection with metadata filtering.
Reason: Simpler architecture, and comparison queries (e.g. "Compare
Einstein and the Eiffel Tower") work naturally without joining two stores.
"""

import json
import requests
import chromadb
import os

# ── Configuration ─────────────────────────────────────────────────────────────
CHUNKS_FILE     = "data/chunks.json"
CHROMA_DB_PATH  = "db/chroma"
COLLECTION_NAME = "wikipedia"
EMBED_MODEL     = "nomic-embed-text"
OLLAMA_URL      = "http://127.0.0.1:11434/api/embeddings"
BATCH_SIZE      = 10   # How many chunks to embed at once before saving

# ── Embedding ─────────────────────────────────────────────────────────────────

def get_embedding(text: str) -> list[float]:
    response = requests.post(OLLAMA_URL, json={
        "model": EMBED_MODEL,
        "prompt": f"search_document: {text}"
    })
    response.raise_for_status()
    return response.json()["embedding"]


# ── Main ──────────────────────────────────────────────────────────────────────

def build_vector_store() -> None:
    """
    Loads all chunks, embeds them with nomic-embed-text,
    and upserts them into ChromaDB.
    """
    # Load chunks
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Loaded {len(chunks)} chunks from {CHUNKS_FILE}")

    # Set up ChromaDB (persistent on disk)
    os.makedirs(CHROMA_DB_PATH, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    # Get or create the collection
    # We use cosine similarity — better for text embeddings than Euclidean
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    already_stored = collection.count()
    print(f"Collection already has {already_stored} documents")

    # Build sets of already-stored IDs to skip duplicates
    existing_ids = set()
    if already_stored > 0:
        existing_ids = set(collection.get()["ids"])

    # Process in batches
    batch_ids        = []
    batch_embeddings = []
    batch_documents  = []
    batch_metadatas  = []

    total   = len(chunks)
    skipped = 0
    added   = 0

    for i, chunk in enumerate(chunks):
        chunk_id = chunk["id"]

        # Skip if already in the store
        if chunk_id in existing_ids:
            skipped += 1
            continue

        print(f"  [{i+1}/{total}] Embedding: {chunk['entity']} (chunk {chunk['chunk_index']})")

        embedding = get_embedding(chunk["text"])

        batch_ids.append(chunk_id)
        batch_embeddings.append(embedding)
        batch_documents.append(chunk["text"])
        batch_metadatas.append({
            "entity":      chunk["entity"],
            "type":        chunk["type"],      # "person" or "place"
            "chunk_index": chunk["chunk_index"]
        })

        # Flush batch to ChromaDB
        if len(batch_ids) >= BATCH_SIZE:
            collection.upsert(
                ids=batch_ids,
                embeddings=batch_embeddings,
                documents=batch_documents,
                metadatas=batch_metadatas
            )
            added += len(batch_ids)
            print(f"  >>> Saved batch of {len(batch_ids)} — total added so far: {added}")
            batch_ids, batch_embeddings, batch_documents, batch_metadatas = [], [], [], []

    # Flush remaining
    if batch_ids:
        collection.upsert(
            ids=batch_ids,
            embeddings=batch_embeddings,
            documents=batch_documents,
            metadatas=batch_metadatas
        )
        added += len(batch_ids)

    print(f"\n{'='*50}")
    print(f"  DONE!")
    print(f"  Added   : {added}")
    print(f"  Skipped : {skipped} (already in store)")
    print(f"  Total in collection: {collection.count()}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    build_vector_store()