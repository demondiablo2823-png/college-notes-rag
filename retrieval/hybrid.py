import hashlib
import re
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from config.settings import CHROMA_DIR
from config.vectordb import get_vectorstore, load_all_documents


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _doc_key(doc: Document) -> str:
    src = str(doc.metadata.get("source", ""))
    page = str(doc.metadata.get("page_label", ""))
    digest = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()[:12]
    return f"{src}:{page}:{digest}"


def _bm25_search(query: str, corpus_docs: list[Document], k: int) -> list[Document]:
    if not corpus_docs:
        return []
    tokenized_corpus = [_tokenize(d.page_content) for d in corpus_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(_tokenize(query))
    ranked_indices = sorted(range(len(corpus_docs)), key=lambda i: scores[i], reverse=True)
    return [corpus_docs[i] for i in ranked_indices[:k] if scores[i] > 0]


def retrieve_documents(
    query: str,
    k: int = 5,
    mode: str = "hybrid",
    source_filter: str | None = None,
    persist_dir: str = CHROMA_DIR,
) -> list[Document]:
    vs = get_vectorstore(persist_dir=persist_dir)
    where = {"source": source_filter} if source_filter and source_filter != "All Notes" else None
    fetch_k = max(k * 2, 8)

    retrieval_mode = mode.lower().strip()
    if retrieval_mode == "dense":
        return vs.similarity_search(query, k=k, filter=where)

    corpus_docs = load_all_documents(source_filter=source_filter, persist_dir=persist_dir)
    if retrieval_mode == "sparse":
        return _bm25_search(query, corpus_docs, k=k)

    dense_docs = vs.similarity_search(query, k=fetch_k, filter=where)
    sparse_docs = _bm25_search(query, corpus_docs, k=fetch_k)

    rrf_scores: dict[str, float] = {}
    by_key: dict[str, Document] = {}
    rrf_k = 60

    for rank, doc in enumerate(dense_docs):
        key = _doc_key(doc)
        by_key[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

    for rank, doc in enumerate(sparse_docs):
        key = _doc_key(doc)
        by_key.setdefault(key, doc)
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

    sorted_keys = sorted(rrf_scores, key=lambda item: rrf_scores[item], reverse=True)
    return [by_key[key] for key in sorted_keys[:k]]
