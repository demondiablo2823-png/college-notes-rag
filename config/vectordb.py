from functools import lru_cache
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import CHROMA_DIR, COLLECTION_NAME, HF_EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=HF_EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(persist_dir=CHROMA_DIR):
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=persist_dir,
    )


def add_documents(docs, persist_dir=CHROMA_DIR):
    if not docs:
        return 0
    vs = get_vectorstore(persist_dir)
    for src in {d.metadata["source"] for d in docs if "source" in d.metadata}:
        vs.delete(where={"source": src})
    vs.add_documents(docs)
    return len(docs)


def list_indexed_sources(persist_dir=CHROMA_DIR):
    vs = get_vectorstore(persist_dir)
    raw = vs.get(include=["metadatas"])
    counts = {}
    for meta in raw.get("metadatas") or []:
        if not meta:
            continue
        src = meta.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return [{"source": s, "chunks": counts[s]} for s in sorted(counts, key=str.lower)]


def load_all_documents(source_filter=None, persist_dir=CHROMA_DIR):
    vs = get_vectorstore(persist_dir)
    where = {"source": source_filter} if source_filter and source_filter != "All Notes" else None
    raw = vs.get(where=where, include=["documents", "metadatas"])
    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(raw.get("documents") or [], raw.get("metadatas") or [])
        if text
    ]


def delete_source(source_name, persist_dir=CHROMA_DIR):
    get_vectorstore(persist_dir).delete(where={"source": source_name})


def clear_collection(persist_dir=CHROMA_DIR):
    vs = get_vectorstore(persist_dir)
    ids = vs.get().get("ids") or []
    if ids:
        vs.delete(ids=ids)
