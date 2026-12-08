import hashlib
import re
from rank_bm25 import BM25Okapi

from config.settings import CHROMA_DIR
from config.vectordb import get_vectorstore, load_all_documents


def _tokenize(text):
    return re.findall(r"\w+", text.lower())


def _doc_key(doc):
    src = doc.metadata.get("source", "")
    page = doc.metadata.get("page_label", "")
    digest = hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()[:12]
    return f"{src}:{page}:{digest}"


def _bm25_search(query, corpus_docs, k):
    if not corpus_docs:
        return []
    bm25 = BM25Okapi([_tokenize(d.page_content) for d in corpus_docs])
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(corpus_docs)), key=lambda i: scores[i], reverse=True)
    return [corpus_docs[i] for i in ranked[:k] if scores[i] > 0]


def retrieve_documents(query, k=5, mode="hybrid", source_filter=None, persist_dir=CHROMA_DIR):
    vs = get_vectorstore(persist_dir)
    where = {"source": source_filter} if source_filter and source_filter != "All Notes" else None
    mode = mode.lower().strip()

    if mode == "dense":
        return vs.similarity_search(query, k=k, filter=where)

    corpus = load_all_documents(source_filter=source_filter, persist_dir=persist_dir)
    if mode == "sparse":
        return _bm25_search(query, corpus, k)

    fetch_k = max(k * 2, 8)
    dense_docs = vs.similarity_search(query, k=fetch_k, filter=where)
    sparse_docs = _bm25_search(query, corpus, fetch_k)

    scores = {}
    by_key = {}
    for results in (dense_docs, sparse_docs):
        for rank, doc in enumerate(results, start=1):
            key = _doc_key(doc)
            by_key.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)

    top_keys = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
    return [by_key[key] for key in top_keys]
