from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from config.llm import get_llm
from config.prompt import build_prompt
from config.settings import CHROMA_DIR
from retrieval.hybrid import retrieve_documents


def format_citation(doc):
    if doc.metadata.get("citation"):
        return doc.metadata["citation"]
    src = doc.metadata.get("source", "unknown")
    unit = doc.metadata.get("unit", "p.")
    page = doc.metadata.get("page_label", "?")
    return f"[{src}, {unit} {page}]"


def format_context(docs):
    return "\n\n---\n\n".join(
        f"Snippet {i} {format_citation(doc)}:\n{doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )


def _to_lc_history(chat_history, max_turns=6):
    if not chat_history:
        return []
    msgs = []
    for item in chat_history[-(max_turns * 2) :]:
        content = item.get("content", "")
        if item.get("role") == "user":
            msgs.append(HumanMessage(content=content))
        elif item.get("role") == "assistant":
            msgs.append(AIMessage(content=content))
    return msgs


def answer_query(
    question,
    provider,
    model_name,
    study_mode="qa",
    retrieval_mode="hybrid",
    top_k=5,
    source_filter=None,
    chat_history=None,
    api_key=None,
    persist_dir=CHROMA_DIR,
):
    docs = retrieve_documents(
        query=question,
        k=top_k,
        mode=retrieval_mode,
        source_filter=source_filter,
        persist_dir=persist_dir,
    )
    if not docs:
        return "No indexed notes found yet. Upload a PDF or PPTX above first.", []

    chain = build_prompt(study_mode) | get_llm(provider, model_name, api_key=api_key) | StrOutputParser()
    payload = {"context": format_context(docs), "question": question}
    if study_mode == "qa":
        payload["history"] = _to_lc_history(chat_history)

    return chain.invoke(payload), docs
