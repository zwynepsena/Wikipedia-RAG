"""
ingest.py
Fetches data from Wikipedia, cleans it, and splits it into chunks.
No external RAG library is used — everything is implemented from scratch.
"""

import wikipedia
import json
import os
import re
import time

# ── Configuration ─────────────────────────────────────────────────────────────
CHUNK_SIZE    = 500   # Approximate number of words per chunk
CHUNK_OVERLAP = 50    # Number of words repeated between consecutive chunks
OUTPUT_FILE   = "data/chunks.json"  # All chunks are saved here

# ── Dataset ───────────────────────────────────────────────────────────────────
PEOPLE = [
    "Albert Einstein", "Marie Curie", "Leonardo da Vinci",
    "William Shakespeare", "Ada Lovelace", "Nikola Tesla",
    "Lionel Messi", "Cristiano Ronaldo", "Taylor Swift", "Frida Kahlo",
    # Extra entries to reach 20
    "Isaac Newton", "Charles Darwin", "Galileo Galilei", "Mozart",
    "Napoleon Bonaparte", "Cleopatra", "Nelson Mandela", "Mahatma Gandhi",
    "Stephen Hawking", "Elon Musk"
]

PLACES = [
    "Eiffel Tower", "Great Wall of China", "Taj Mahal", "Grand Canyon",
    "Machu Picchu", "Colosseum", "Hagia Sophia", "Statue of Liberty",
    "Pyramids of Giza", "Mount Everest",
    # Extra entries to reach 20
    "Stonehenge", "Acropolis of Athens", "Angkor Wat", "Petra",
    "Chichen Itza", "Venice", "Niagara Falls", "Amazon River",
    "Sahara Desert", "Antarctica"
]

# ── Helper functions ──────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Removes noise from raw Wikipedia text."""
    # Collapse multiple whitespace characters into a single space
    text = re.sub(r'\s+', ' ', text)
    # Remove wiki-style section headings like == History ==
    text = re.sub(r'==+[^=]+=+', '', text)
    # Remove short parenthetical references like (see also ...)
    text = re.sub(r'\([^)]{0,30}\)', '', text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Splits text into word-based chunks with overlap.

    Example with chunk_size=5, overlap=2:
    "A B C D E F G H" -> ["A B C D E", "D E F G H"]
                                ^^ overlapping words repeated
    Overlap prevents losing context at chunk boundaries.
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        # Next chunk starts overlap words before the end of this one
        start += chunk_size - overlap

    return chunks


def fetch_page(title: str) -> str | None:
    """
    Fetches the full text of a Wikipedia page.
    Returns None if the page cannot be found or is ambiguous.
    """
    try:
        wikipedia.set_lang("en")
        page = wikipedia.page(title, auto_suggest=False)
        return page.content
    except wikipedia.exceptions.DisambiguationError as e:
        # If multiple results exist, try the first suggestion
        try:
            page = wikipedia.page(e.options[0], auto_suggest=False)
            return page.content
        except Exception:
            print(f"  [SKIP] DisambiguationError: {title}")
            return None
    except wikipedia.exceptions.PageError:
        print(f"  [SKIP] Page not found: {title}")
        return None
    except Exception as ex:
        print(f"  [RETRY] Error ({title}): {ex} — retrying in 5s...")
        time.sleep(5)
        try:
            page = wikipedia.page(title, auto_suggest=False)
            return page.content
        except Exception as ex2:
            print(f"  [SKIP] Second attempt also failed ({title}): {ex2}")
            return None


# ── Main function ─────────────────────────────────────────────────────────────

def ingest_all() -> None:
    """
    Fetches all people and places from Wikipedia,
    splits them into chunks, and saves everything to a JSON file.
    """
    os.makedirs("data", exist_ok=True)
    all_chunks = []

    datasets = [
        (PEOPLE, "person"),
        (PLACES, "place"),
    ]

    for entity_list, entity_type in datasets:
        print(f"\n{'='*50}")
        print(f"  Processing {entity_type.upper()} dataset...")
        print(f"{'='*50}")

        for name in entity_list:
            print(f"\n-> Fetching: {name}")
            raw_text = fetch_page(name)

            if raw_text is None:
                continue

            clean = clean_text(raw_text)
            chunks = chunk_text(clean)

            print(f"  + {len(chunks)} chunks created")

            # Save each chunk together with its metadata
            for i, chunk_text_content in enumerate(chunks):
                all_chunks.append({
                    "id":          f"{name.replace(' ', '_')}_{i}",
                    "entity":      name,          # Which person or place
                    "type":        entity_type,   # "person" or "place"
                    "chunk_index": i,             # Position within the document
                    "text":        chunk_text_content
                })

            # Small delay to avoid hammering the Wikipedia API
            time.sleep(1.5)

    # Persist all chunks to disk
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*50}")
    print(f"  DONE!")
    print(f"  Total chunks : {len(all_chunks)}")
    print(f"  Saved to     : {OUTPUT_FILE}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    ingest_all()