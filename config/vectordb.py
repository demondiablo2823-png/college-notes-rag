from functools import lru_cache
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config.settings import CHROMA_DIR, COLLECTION_NAME, HF_EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=HF_EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(persist_dir: str = CHROMA_DIR) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=persist_dir,
    )


def add_documents(docs: list[Document], persist_dir: str = CHROMA_DIR) -> int:
    if not docs:
        return 0
    vs = get_vectorstore(persist_dir=persist_dir)
    sources = {d.metadata.get("source") for d in docs if d.metadata.get("source")}
    for src in sources:
        vs._collection.delete(where={"source": src})
    vs.add_documents(docs)
    return len(docs)


def list_indexed_sources(persist_dir: str = CHROMA_DIR) -> list[dict[str, object]]:
    vs = get_vectorstore(persist_dir=persist_dir)
    raw = vs._collection.get(include=["metadatas"])
    counts: dict[str, dict[str, object]] = {}
    for meta in raw.get("metadatas") or []:
        if not meta:
            continue
        src = str(meta.get("source", "unknown"))
        entry = counts.setdefault(
            src,
            {"source": src, "chunks": 0, "doc_type": meta.get("doc_type", "pdf")},
        )
        entry["chunks"] = int(entry["chunks"]) + 1
    return sorted(counts.values(), key=lambda x: str(x["source"]).lower())


def load_all_documents(source_filter: str | None = None, persist_dir: str = CHROMA_DIR) -> list[Document]:
    vs = get_vectorstore(persist_dir=persist_dir)
    where = {"source": source_filter} if source_filter and source_filter != "All Notes" else None
    raw = vs._collection.get(where=where, include=["documents", "metadatas"])
    docs = []
    for text, meta in zip(raw.get("documents") or [], raw.get("metadatas") or []):
        if text:
            docs.append(Document(page_content=text, metadata=meta or {}))
    return docs


def delete_source(source_name: str, persist_dir: str = CHROMA_DIR) -> None:
    vs = get_vectorstore(persist_dir=persist_dir)
    vs._collection.delete(where={"source": source_name})


def clear_collection(persist_dir: str = CHROMA_DIR) -> None:
    vs = get_vectorstore(persist_dir=persist_dir)
    ids = (vs._collection.get() or {}).get("ids") or []
    if ids:
        vs._collection.delete(ids=ids)
