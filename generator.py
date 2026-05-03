"""
generator.py
Takes a user query and retrieved context chunks,
then generates a grounded answer using a local Ollama LLM.
"""

import requests
import json

# ── Configuration ─────────────────────────────────────────────────────────────
LLM_MODEL  = "llama3.2:3b"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"


# ── Prompt builder ────────────────────────────────────────────────────────────

def build_prompt(query: str, chunks: list[dict]) -> str:
    """
    Builds the RAG prompt.
    Context comes first, then the question.
    The model is instructed to stay grounded and say "I don't know" if needed.
    """
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        context_parts.append(
            f"[Source {i} — {chunk['entity']}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""You are a knowledgeable assistant. Answer the user's question using ONLY the context provided below.

Rules:
- Base your answer strictly on the context.
- If the answer is not in the context, say exactly: "I don't know based on the available information."
- Do not hallucinate or add information not present in the context.
- Be concise but complete.
- If comparing two entities, address both clearly.

Context:
{context}

Question: {query}

Answer:"""
    return prompt


# ── Generator ─────────────────────────────────────────────────────────────────

def generate(query: str, chunks: list[dict]) -> str:
    """
    Calls the local Ollama LLM with the query and context.
    Returns the generated answer as a string.
    """
    prompt = build_prompt(query, chunks)

    response = requests.post(OLLAMA_URL, json={
        "model":  LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,   # Low temp = more factual, less creative
            "num_predict": 512,   # Max tokens in response
        }
    })
    response.raise_for_status()
    return response.json()["response"].strip()


def generate_stream(query: str, chunks: list[dict]):
    """
    Calls the local Ollama LLM with the query and context.
    Streams the response back token by token.
    """
    prompt = build_prompt(query, chunks)

    response = requests.post(OLLAMA_URL, json={
        "model":  LLM_MODEL,
        "prompt": prompt,
        "stream": True,       # SET TO TRUE FOR STREAMING
        "options": {
            "temperature": 0.1,
            "num_predict": 512,
        }
    }, stream=True)
    
    response.raise_for_status()
    
    for line in response.iter_lines():
        if line:
            data = json.loads(line)
            if "response" in data:
                yield data["response"]


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from retriever import retrieve

    test_queries = [
        "What did Marie Curie discover?",
        "Where is the Eiffel Tower located?",
        "Compare Einstein and Tesla",
        "Which famous place is located in Turkey?",
        "Who is the president of Mars?",
    ]

    for q in test_queries:
        print(f"\n{'='*60}")
        print(f"Question: {q}")
        print(f"{'='*60}")

        result  = retrieve(q)
        sources = [c["entity"] for c in result["chunks"]]
        answer  = generate(q, result["chunks"])

        print(f"Sources : {sources}")
        print(f"Answer  : {answer}")