# PRD: Local Wikipedia RAG

## 1. Project Vision
Build a privacy-first, fully local AI assistant that can answer questions about a curated set of world-famous entities using Wikipedia as its knowledge base.

## 2. Target Audience
Users who need offline access to information or prefer not to share their queries with cloud-based LLM providers.

## 3. Core Features
### 3.1 Data Ingestion
- Support for scraping Wikipedia content.
- Automated cleaning and chunking of long articles.
- Overlapping chunk strategy to preserve context at boundaries.

### 3.2 Intelligent Retrieval
- Classification of user intent (Person vs. Place).
- LLM-powered query expansion to handle semantic gaps.
- Hybrid search combining vector similarity with metadata-based entity boosting.

### 3.3 Grounded Generation
- Strict grounding in retrieved context.
- Hallucination prevention through system prompting.
- "I don't know" fallback for out-of-scope queries.

### 3.4 User Interface
- Modern Streamlit chat interface.
- Visibility into source chunks and retrieval confidence.
- Settings to adjust retrieval depth (top_k).

## 4. Technical Stack
- **Language**: Python 3.10+
- **Database**: ChromaDB (Vector) + Local Filesystem (JSON)
- **Models**: llama3.2 (3B) and nomic-embed-text (via Ollama)
- **UI**: Streamlit

## 5. Success Metrics
- **Retrieval Accuracy**: System should return correct entity chunks for all example queries (including "Turkey -> Hagia Sophia").
- **Grounding**: Answers must only contain information found in the Wikipedia text.
- **Latency**: Local inference should complete in under 5-10 seconds on consumer hardware.

## 6. Future Enhancements
- Support for PDF/Local doc ingestion.
- Multi-modal support (images of places).
- Persistent chat memory across sessions.
