import os
import tempfile
from pathlib import Path
import streamlit as st

from chain.qa_chain import answer_query, format_citation
from config.settings import GROQ_MODELS, HF_EMBEDDING_MODEL, OPENAI_MODELS
from config.vectordb import add_documents, clear_collection, delete_source, list_indexed_sources
from ingestion.ingest import load_and_split


def render_sources(sources_list):
    if not sources_list:
        return
    with st.expander("Sources"):
        for idx, src in enumerate(sources_list, start=1):
            st.markdown(f"**{idx}. {src['citation']}**")
            st.caption(src["snippet"])


st.set_page_config(page_title="College Notes RAG", layout="wide")
st.title("College Notes & Textbook RAG")
st.caption("Upload lecture PDFs or PPTX slides to ask questions, create flashcards, or take quizzes.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Settings")
    provider_label = st.radio("LLM Provider", ["Groq", "OpenAI"])
    provider = provider_label.lower()

    models = GROQ_MODELS if provider == "groq" else OPENAI_MODELS
    model_name = st.selectbox("Model", models)

    env_var = "GROQ_API_KEY" if provider == "groq" else "OPENAI_API_KEY"
    has_env_key = bool((os.getenv(env_var) or "").strip())
    api_key = st.text_input(
        f"{provider_label} API Key",
        type="password",
        placeholder="Loaded from .env (optional override)" if has_env_key else f"Paste {env_var}",
    )

    st.caption(f"Embeddings: {HF_EMBEDDING_MODEL.split('/')[-1]} + BM25")
    retrieval_label = st.selectbox(
        "Retrieval Strategy",
        ["Hybrid (Chroma + BM25)", "Dense (Chroma only)", "Sparse (BM25 only)"],
    )
    retrieval_mode = retrieval_label.split()[0].lower()
    top_k = st.slider("Retrieved Chunks (top-k)", 2, 10, 5)

    study_label = st.radio("Study Mode", ["Ask Notes (Q&A)", "Flashcards", "Practice Quiz"])
    study_mode = {
        "Ask Notes (Q&A)": "qa",
        "Flashcards": "flashcards",
        "Practice Quiz": "quiz",
    }[study_label]

sources = list_indexed_sources()
source_names = [s["source"] for s in sources]

with st.expander("Upload & Manage Notes", expanded=not bool(sources)):
    col_up, col_mgr = st.columns([3, 2])
    with col_up:
        uploads = st.file_uploader("Upload PDFs or PPTX slides", type=["pdf", "pptx"], accept_multiple_files=True)
        if uploads and st.button("Index Uploaded Notes", type="primary", use_container_width=True):
            total = 0
            with st.spinner("Indexing notes..."):
                for up in uploads:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix) as tmp:
                        tmp.write(up.getvalue())
                        tmp_path = Path(tmp.name)
                    try:
                        total += add_documents(load_and_split(tmp_path, display_name=up.name))
                    finally:
                        tmp_path.unlink(missing_ok=True)
            st.success(f"Indexed {total} chunks across {len(uploads)} file(s).")
            st.rerun()

    with col_mgr:
        source_filter = st.selectbox("Filter by Document", ["All Notes", *source_names])
        if sources:
            st.caption(f"Indexed Files ({len(sources)})")
            for item in sources:
                c1, c2 = st.columns([4, 1])
                c1.write(f"**{item['source']}** ({item['chunks']} chunks)")
                if c2.button("Delete", key=f"del_{item['source']}"):
                    delete_source(item["source"])
                    st.rerun()
            if st.button("Clear All Notes", use_container_width=True):
                clear_collection()
                st.rerun()
        else:
            st.info("No notes indexed yet.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources"))

placeholders = {
    "qa": "Ask a question about your uploaded notes...",
    "flashcards": "Topic for flashcards (e.g. Deadlock, Paging)...",
    "quiz": "Topic for a 5-question practice quiz...",
}

if prompt_text := st.chat_input(placeholders[study_mode]):
    st.session_state.messages.append({"role": "user", "content": prompt_text})
    with st.chat_message("user"):
        st.markdown(prompt_text)

    with st.chat_message("assistant"):
        with st.spinner("Searching notes..."):
            try:
                answer, retrieved = answer_query(
                    question=prompt_text,
                    provider=provider,
                    model_name=model_name,
                    study_mode=study_mode,
                    retrieval_mode=retrieval_mode,
                    top_k=top_k,
                    source_filter=source_filter,
                    chat_history=st.session_state.messages[:-1],
                    api_key=api_key,
                )
            except Exception as exc:
                answer = f"Error: {exc}"
                retrieved = []

        st.markdown(answer)
        cited_items = [
            {
                "citation": format_citation(doc),
                "snippet": doc.page_content[:400] + ("..." if len(doc.page_content) > 400 else ""),
            }
            for doc in retrieved
        ]
        render_sources(cited_items)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": cited_items})
