# Wikipedia RAG — Local ChatGPT for Famous People & Places

A fully local Retrieval-Augmented Generation (RAG) system that answers questions about famous people and places using Wikipedia data, a local embedding model, ChromaDB, and a local LLM via Ollama.

## Demo Video

🎥 [Watch the demo on Youtube](https://youtu.be/vnc1B5HU_LU)

---

## System Overview

```
Wikipedia → ingest.py → chunks.json → vector_store.py → ChromaDB
                                                              ↓
User Query → retriever.py (classify + expand + search) → generator.py → Ollama LLM → Answer
                                                              ↑
                                                         app.py (Streamlit UI)
```

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com/download) installed and running
- ~4GB free disk space (for models)

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd wikipedia-rag
```

### 2. Create and activate conda environment

```bash
conda create -n wikipedia-rag python=3.11
conda activate wikipedia-rag
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start Ollama and pull models

In a separate terminal, start the Ollama server:

```bash
ollama serve
```

Then pull the required models:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

## Running the System

### Step 1 — Ingest Wikipedia data

```bash
python ingest.py
```

This fetches 40 Wikipedia pages (20 people + 20 places), cleans the text, and saves ~775 chunks to `data/chunks.json`. Takes ~5 minutes.

### Step 2 — Build the vector store

```bash
python vector_store.py
```

Generates embeddings using `nomic-embed-text` and stores them in ChromaDB at `db/chroma/`. Takes ~15 minutes.

### Step 3 — Start the application

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Example Queries

**People**
- Who was Albert Einstein and what is he known for?
- What did Marie Curie discover?
- Why is Nikola Tesla famous?
- Compare Lionel Messi and Cristiano Ronaldo
- What is Frida Kahlo known for?

**Places**
- Where is the Eiffel Tower located?
- What was the Colosseum used for?
- What is Machu Picchu?
- Which famous place is located in Turkey?

**Mixed**
- Compare Albert Einstein and Nikola Tesla
- Which person is associated with electricity?
- Compare the Eiffel Tower and the Statue of Liberty

**Failure cases (expected "I don't know")**
- Who is the president of Mars?
- Tell me about John Doe

## Project Structure

```
wikipedia-rag/
├── app.py              # Streamlit chat interface
├── ingest.py           # Wikipedia data fetching and chunking
├── vector_store.py     # ChromaDB embedding and storage
├── retriever.py        # Query classification, expansion, and retrieval
├── generator.py        # LLM answer generation
├── requirements.txt    # Python dependencies
├── README.md
├── product_prd.md
├── recommendation.md
├── data/
│   └── chunks.json     # Ingested Wikipedia chunks
├── db/
│   └── chroma/         # ChromaDB vector store
└── .streamlit/
    └── config.toml     # UI theme
```

## Design Decisions

### Option B: Single vector store with metadata
We use one ChromaDB collection with `type: "person"` or `type: "place"` metadata instead of two separate collections. This enables comparison queries across types and simplifies the architecture.

### Chunking strategy
Fixed-size word-based chunks of 500 words with 50-word overlap. The overlap prevents losing context at chunk boundaries.

### Hybrid retrieval
Combines semantic vector search with targeted keyword-based metadata filtering. When the LLM query expansion mentions a specific entity name, that entity's chunks are fetched directly, improving recall for indirect queries.

### Query expansion
The LLM expands the user query with related keywords before embedding. This improves recall for indirect queries like "Which place is in Turkey?" → expanded to include "Hagia Sophia Istanbul Ottoman landmark".

### Streaming Responses (Bonus Extension)
The application utilizes Ollama's streaming API (`stream=True`) and Streamlit's `st.write_stream` to output the generated answer token-by-token. This drastically reduces perceived latency and creates a ChatGPT-like user experience.