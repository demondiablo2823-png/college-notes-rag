from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from config.llm import get_llm
from config.prompt import build_prompt
from config.settings import CHROMA_DIR
from retrieval.hybrid import retrieve_documents


def format_context(docs: list[Document]) -> str:
    blocks = []
    for idx, doc in enumerate(docs, start=1):
        citation = doc.metadata.get("citation") or (
            f"({doc.metadata.get('source', 'unknown')}, "
            f"{doc.metadata.get('unit', 'Page')} {doc.metadata.get('page_label', '?')})"
        )
        blocks.append(f"Snippet {idx} {citation}:\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def _to_lc_history(chat_history: list[dict[str, str]] | None, max_turns: int = 6):
    if not chat_history:
        return []
    recent = chat_history[-(max_turns * 2) :]
    msgs = []
    for item in recent:
        role = item.get("role")
        content = item.get("content", "")
        if role == "user":
            msgs.append(HumanMessage(content=content))
        elif role == "assistant":
            msgs.append(AIMessage(content=content))
    return msgs


def answer_query(
    question: str,
    provider: str,
    model_name: str,
    study_mode: str = "qa",
    retrieval_mode: str = "hybrid",
    top_k: int = 5,
    source_filter: str | None = None,
    chat_history: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    persist_dir: str = CHROMA_DIR,
) -> tuple[str, list[Document]]:
    docs = retrieve_documents(
        query=question,
        k=top_k,
        mode=retrieval_mode,
        source_filter=source_filter,
        persist_dir=persist_dir,
    )
    if not docs:
        return "No indexed notes found yet. Upload a PDF or PPTX above first.", []

    prompt = build_prompt(study_mode)
    llm = get_llm(provider=provider, model_name=model_name, api_key=api_key)
    chain = prompt | llm | StrOutputParser()

    payload = {
        "context": format_context(docs),
        "question": question,
    }
    if study_mode == "qa":
        payload["history"] = _to_lc_history(chat_history)

    response = chain.invoke(payload)
    return response, docs
