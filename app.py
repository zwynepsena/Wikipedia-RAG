"""
app.py
Streamlit chat interface for the Wikipedia RAG system.
Run with: streamlit run app.py
"""

import streamlit as st
from retriever import retrieve
from generator import generate, generate_stream

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wikipedia RAG",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Wikipedia RAG")
st.caption("Ask questions about famous people and places. Powered by local LLM.")

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "show_sources" not in st.session_state:
    st.session_state.show_sources = False

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    st.session_state.show_sources = st.toggle(
        "Show source chunks", value=st.session_state.show_sources
    )

    top_k = st.slider("Number of chunks to retrieve", min_value=2, max_value=10, value=5)

    st.divider()
    st.markdown("**Example questions:**")
    examples = [
        "What did Marie Curie discover?",
        "Where is the Eiffel Tower located?",
        "Compare Einstein and Tesla",
        "Which famous place is located in Turkey?",
        "What is Machu Picchu?",
        "Why is Nikola Tesla famous?",
        "Compare Lionel Messi and Cristiano Ronaldo",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending_query = ex

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and st.session_state.show_sources:
            if "sources" in msg:
                with st.expander("📎 Sources"):
                    for chunk in msg["sources"]:
                        st.markdown(f"**{chunk['entity']}** (distance: {chunk['distance']})")
                        st.caption(chunk["text"][:300] + "...")
                        st.divider()

# ── Handle example button clicks ──────────────────────────────────────────────
if "pending_query" in st.session_state:
    query = st.session_state.pop("pending_query")
else:
    query = None

# ── Chat input ────────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask about a famous person or place...")
if user_input:
    query = user_input

# ── Process query ─────────────────────────────────────────────────────────────
if query:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching and reading context (this may take 10-20s)..."):
            result  = retrieve(query, top_k=top_k)
            sources = result["chunks"]

            # Stream the generation like ChatGPT
            answer = st.write_stream(generate_stream(query, sources))

        if st.session_state.show_sources:
            with st.expander("📎 Sources"):
                for chunk in sources:
                    st.markdown(f"**{chunk['entity']}** (distance: {chunk['distance']})")
                    st.caption(chunk["text"][:300] + "...")
                    st.divider()

    # Save to history
    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
        "sources": sources
    })