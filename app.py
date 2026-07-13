"""
Streamlit UI for the Chat-With-Documents RAG system.

Reuses the existing pipeline as-is:
- vector_store.VectorStoreManager for loading/indexing PDFs
- main.build_rag_chain for the LCEL retrieval chain

Run with:  streamlit run streamlit_app.py
"""

import gc
import os
import streamlit as st

from vector_store import VectorStoreManager
from main import build_rag_chain

DOCS_DIR = "./documents"

st.set_page_config(page_title="Chat With Your Documents", page_icon="", layout="wide")


# ---------------------------------------------------------------------------
# Chain building / caching
# ---------------------------------------------------------------------------

def load_chain(force_reindex: bool = False, score_threshold: float = None):
    """Builds (or rebuilds) the retriever + RAG chain."""
    manager = VectorStoreManager(docs_dir=DOCS_DIR)
    retriever = manager.get_retriever(force_reindex=force_reindex, score_threshold=score_threshold)
    return build_rag_chain(retriever)


def get_sources_for_display(context_docs, answer: str):
    """UI version of main.extract_and_display_sources — returns data instead
    of printing. Two independent checks, since the LLM can't be fully trusted
    to always use the [NOT_FOUND] tag: (1) no retrieved chunks at all, and
    (2) the tag is present."""
    if not context_docs:
        return []
    if "[not_found]" in answer.lower():
        return []

    seen = set()
    sources = []
    for doc in context_docs:
        source_path = doc.metadata.get("source", "Unknown Document")
        filename = os.path.basename(source_path)
        page = doc.metadata.get("page", 0) + 1
        key = (filename, page)
        if key not in seen:
            seen.add(key)
            sources.append({"filename": filename, "page": page})
    return sources


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {role, content, sources}

if "chain" not in st.session_state:
    st.session_state.chain = None


# ---------------------------------------------------------------------------
# Sidebar — document management
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header(" Documents")

    os.makedirs(DOCS_DIR, exist_ok=True)
    existing_pdfs = [f for f in os.listdir(DOCS_DIR) if f.lower().endswith(".pdf")]

    if existing_pdfs:
        st.caption(f"{len(existing_pdfs)} PDF(s) in `{DOCS_DIR}`:")
        for f in existing_pdfs:
            st.text(f"• {f}")
    else:
        st.caption(f"No PDFs in `{DOCS_DIR}` yet.")

    uploaded_files = st.file_uploader(
        "Add PDFs", type=["pdf"], accept_multiple_files=True
    )

    if "processed_uploads" not in st.session_state:
        st.session_state.processed_uploads = set()

    if uploaded_files:
        # file_uploader keeps returning the same files on every rerun until the
        # user removes them from the widget, so only act on ones we haven't
        # saved yet — otherwise st.rerun() below loops forever.
        new_files = [
            uf for uf in uploaded_files
            if uf.name not in st.session_state.processed_uploads
        ]
        if new_files:
            for uf in new_files:
                save_path = os.path.join(DOCS_DIR, uf.name)
                with open(save_path, "wb") as f:
                    f.write(uf.getbuffer())
                st.session_state.processed_uploads.add(uf.name)
            st.success(f"Saved {len(new_files)} file(s). Click 'Rebuild index' below.")
            st.rerun()

    st.divider()

    # The right cutoff depends on your embedding model — there's no universal
    # number. Start at 0.0 (off), ask a question you know your docs DON'T
    # cover, and if it still shows sources, raise this until it correctly
    # says "not found" without also cutting off genuinely relevant answers.
    use_threshold = st.checkbox("Filter irrelevant sources", value=False)
    score_threshold = st.slider(
        "Relevance cutoff", 0.0, 1.0, 0.5, 0.05,
        disabled=not use_threshold,
        help="Higher = stricter about what counts as relevant. Needs tuning per embedding model.",
    ) if use_threshold else None

    if st.button(" Rebuild index", use_container_width=True):
        with st.spinner("Re-indexing documents into ChromaDB..."):
            st.session_state.chain = None  # release the old client's handles first
            gc.collect()
            st.session_state.chain = load_chain(force_reindex=True, score_threshold=score_threshold)
        st.session_state.messages = []
        st.success("Index rebuilt.")

    if use_threshold and st.button("Apply threshold without reindexing", use_container_width=True):
        with st.spinner("Rebuilding retriever with new threshold..."):
            st.session_state.chain = load_chain(force_reindex=False, score_threshold=score_threshold)
        st.success("Threshold applied.")

    st.divider()
    st.caption(
        "First load reuses the existing ChromaDB index if one exists. "
        "Use 'Rebuild index' after adding or removing PDFs."
    )


# ---------------------------------------------------------------------------
# Load chain on first run
# ---------------------------------------------------------------------------

if st.session_state.chain is None:
    with st.spinner("Loading vector store and building RAG chain..."):
        try:
            st.session_state.chain = load_chain(force_reindex=False)
        except Exception as e:
            st.error(f"Failed to initialize RAG chain: {e}")
            st.stop()


# ---------------------------------------------------------------------------
# Main chat UI
# ---------------------------------------------------------------------------

st.title(" Chat With Your Documents")
st.caption("Local RAG chatbot powered by Ollama + ChromaDB + LangChain")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(" Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s['filename']}** (Page {s['page']})")

query = st.chat_input("Ask a question about your documents...")

if query:
    st.session_state.messages.append({"role": "user", "content": query, "sources": None})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = st.session_state.chain.invoke({"input": query})
                raw_answer = response["answer"]
                clean_answer = raw_answer.replace("[NOT_FOUND]", "").strip()
                sources = get_sources_for_display(response["context"], raw_answer)
            except Exception as e:
                clean_answer = f"An error occurred: {e}"
                sources = []

        st.markdown(clean_answer)
        if sources:
            with st.expander(" Sources"):
                for s in sources:
                    st.markdown(f"- **{s['filename']}** (Page {s['page']})")

    st.session_state.messages.append(
        {"role": "assistant", "content": clean_answer, "sources": sources}
    )