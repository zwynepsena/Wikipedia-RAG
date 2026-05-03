"""
retriever.py
Classifies the user query, expands it with LLM, and retrieves
relevant chunks from ChromaDB.

Classification strategy: keyword-based (simple but effective for this scope).
Query expansion: LLM adds related keywords to improve semantic search recall.
"""

import requests
import chromadb

# ── Configuration ─────────────────────────────────────────────────────────────
CHROMA_DB_PATH  = "db/chroma"
COLLECTION_NAME = "wikipedia"
EMBED_MODEL     = "nomic-embed-text"
OLLAMA_EMBED    = "http://127.0.0.1:11434/api/embeddings"
OLLAMA_GENERATE = "http://127.0.0.1:11434/api/generate"
LLM_MODEL       = "llama3.2:3b"
TOP_K           = 5

# ── Mapping to original Wikipedia titles (for filtering) ──────────────────────
# These MUST match the names in ingest.py exactly.
PEOPLE_TITLES = [
    "Albert Einstein", "Marie Curie", "Leonardo da Vinci",
    "William Shakespeare", "Ada Lovelace", "Nikola Tesla",
    "Lionel Messi", "Cristiano Ronaldo", "Taylor Swift", "Frida Kahlo",
    "Isaac Newton", "Charles Darwin", "Galileo Galilei", "Mozart",
    "Napoleon Bonaparte", "Cleopatra", "Nelson Mandela", "Mahatma Gandhi",
    "Stephen Hawking", "Elon Musk"
]

PLACES_TITLES = [
    "Eiffel Tower", "Great Wall of China", "Taj Mahal", "Grand Canyon",
    "Machu Picchu", "Colosseum", "Hagia Sophia", "Statue of Liberty",
    "Pyramids of Giza", "Mount Everest",
    "Stonehenge", "Acropolis of Athens", "Angkor Wat", "Petra",
    "Chichen Itza", "Venice", "Niagara Falls", "Amazon River",
    "Sahara Desert", "Antarctica"
]

# Lowercase versions for keyword matching
PERSON_NAMES = {name.lower() for name in PEOPLE_TITLES} | {
    "einstein", "curie", "da vinci", "shakespeare", "lovelace", "tesla",
    "messi", "ronaldo", "swift", "kahlo", "newton", "darwin", "galilei",
    "mozart", "napoleon", "cleopatra", "mandela", "gandhi", "hawking", "musk",
    "marie", "nikola", "frida", "taylor", "lionel", "cristiano", "ada",
    "leonardo", "william", "albert", "isaac", "charles", "stephen", "elon"
}

PLACE_NAMES = {name.lower() for name in PLACES_TITLES} | {
    "eiffel", "great wall", "taj mahal", "grand canyon",
    "machu picchu", "colosseum", "hagia sophia", "statue of liberty",
    "pyramids", "giza", "everest", "stonehenge", "acropolis", "angkor",
    "petra", "chichen itza", "venice", "niagara", "amazon", "sahara",
    "antarctica", "tower", "wall", "turkey", "istanbul"
}

PERSON_KEYWORDS = {
    "who", "person", "people", "scientist", "artist", "athlete", "musician",
    "politician", "inventor", "writer", "born", "died", "biography", "life",
    "discovery", "discovered", "invented", "wrote", "painted", "played",
    "famous person", "known for", "career", "achievement"
}

PLACE_KEYWORDS = {
    "where", "place", "location", "country", "city", "building", "monument",
    "tower", "mountain", "river", "desert", "located", "built", "construction",
    "architecture", "visit", "travel", "landmark", "height", "size", "area"
}


# ── Classifier ────────────────────────────────────────────────────────────────

def classify_query(query: str) -> str:
    """
    Returns 'person', 'place', or 'both'.
    Checks entity names first, then falls back to category keywords.
    Defaults to 'both' when uncertain.
    """
    q = query.lower()

    found_person = any(name in q for name in PERSON_NAMES)
    found_place  = any(name in q for name in PLACE_NAMES)

    if found_person and found_place:
        return "both"
    if found_person:
        return "person"
    if found_place:
        return "place"

    has_person_kw = any(kw in q for kw in PERSON_KEYWORDS)
    has_place_kw  = any(kw in q for kw in PLACE_KEYWORDS)

    if has_person_kw and has_place_kw:
        return "both"
    if has_person_kw:
        return "person"
    if has_place_kw:
        return "place"

    return "both"


# ── Query expansion ───────────────────────────────────────────────────────────

def expand_query(query: str) -> str:
    try:
        response = requests.post(OLLAMA_GENERATE, json={
            "model": LLM_MODEL,
            "prompt": (
                "You are a search query expander for a Wikipedia knowledge base about famous people and places.\n"
                "Expand the query with specific entity names, locations, and keywords that would appear in Wikipedia articles.\n"
                "If the query mentions a country or city, include the most famous landmarks or people from that place.\n"
                "Return ONLY the expanded query on a single line, nothing else.\n\n"
                f"Original query: {query}\n"
                "Expanded query:"
            ),
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 80}
        })
        expanded = response.json()["response"].strip().split("\n")[0]
        return f"{query} {expanded}"
    except Exception:
        return query


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_query(text: str) -> list[float]:
    """Embeds the query using the same model used during ingestion."""
    response = requests.post(OLLAMA_EMBED, json={
        "model": EMBED_MODEL,
        "prompt": f"search_query: {text}"
    })
    response.raise_for_status()
    return response.json()["embedding"]


# ── Retriever ─────────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = TOP_K) -> dict:
    """
    Main retrieval function.
    1. Classifies the query (person / place / both).
    2. Expands the query with LLM for better recall.
    3. Embeds the expanded query.
    4. Queries ChromaDB with optional metadata filter.
    5. Applies keyword bonus for mentioned entity names.
    Returns a dict with query type and retrieved chunks.
    """
    query_type = classify_query(query)
    q_lower    = query.lower()

    expanded  = expand_query(query)
    print(f"  [Expanded] {expanded[:120]}")
    embedding = embed_query(expanded)

    client     = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    if query_type == "person":
        where = {"type": {"$eq": "person"}}
    elif query_type == "place":
        where = {"type": {"$eq": "place"}}
    else:
        where = None

    expanded_lower = expanded.lower()
    mentioned = []
    for name in PERSON_NAMES | PLACE_NAMES:
        if name in q_lower or name in expanded_lower:
            mentioned.append(name)

    
    # 1. Semantic search (vector-based)
    # We query more than needed because we will filter and re-rank
    vector_results = collection.query(
        query_embeddings=[embedding],
        n_results=top_k * 10,
        where=where,
        include=["documents", "metadatas", "distances"]
    )

    # 2. Targeted search (keyword-based metadata filter)
    # If LLM expansion or user query mentions specific entities, fetch them explicitly.
    # This solves the "Turkey -> Hagia Sophia" embedding distance issue.
    targeted_results = {"documents": [[]], "metadatas": [[]], "distances": [[]]}
    
    # Identify which of our canonical titles were mentioned
    mentioned_titles = []
    for title in PEOPLE_TITLES + PLACES_TITLES:
        if title.lower() in q_lower or title.lower() in expanded_lower:
            mentioned_titles.append(title)
    
    if mentioned_titles:
        print(f"  [Targeted] Fetching chunks for: {mentioned_titles}")
        targeted_results = collection.query(
            query_embeddings=[embedding],
            n_results=top_k * 4,
            where={"entity": {"$in": mentioned_titles}},
            include=["documents", "metadatas", "distances"]
        )

    # Merge results
    seen_entities: dict[str, dict] = {}

    def process_results(res):
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            entity_lower = meta["entity"].lower()
            bonus = 0.0
            # Apply bonus if the entity name is mentioned anywhere in the expanded query
            for m in mentioned:
                if m in entity_lower or entity_lower in m:
                    bonus = 0.25  # Slightly increased bonus
                    break

            score = round(dist - bonus, 4)
            ent   = meta["entity"]

            if ent not in seen_entities or score < seen_entities[ent]["distance"]:
                seen_entities[ent] = {
                    "text":     doc,
                    "entity":   ent,
                    "type":     meta["type"],
                    "distance": score
                }

    process_results(vector_results)
    process_results(targeted_results)

    chunks = sorted(seen_entities.values(), key=lambda x: x["distance"])[:top_k]

    return {
        "query":      query,
        "query_type": query_type,
        "chunks":     chunks
    }


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_queries = [
        "What did Marie Curie discover?",
        "Where is the Eiffel Tower located?",
        "Compare Einstein and Tesla",
        "Which famous place is located in Turkey?",
        "Who is the president of Mars?",
    ]

    for q in test_queries:
        print(f"\nQuery     : {q}")
        result = retrieve(q)
        print(f"Type      : {result['query_type']}")
        print(f"Top result: {result['chunks'][0]['entity']} "
              f"(distance: {result['chunks'][0]['distance']})")
        print(f"Sources   : {[c['entity'] for c in result['chunks']]}")