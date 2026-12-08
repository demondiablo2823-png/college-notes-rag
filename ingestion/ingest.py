from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pptx import Presentation

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def _load_pdf(path: Path, display_name: str) -> list[Document]:
    raw_docs = PyMuPDFLoader(str(path)).load()
    docs: list[Document] = []
    for doc in raw_docs:
        page_idx = int(doc.metadata.get("page", 0))
        page_num = page_idx + 1
        text = (doc.page_content or "").strip()
        if not text:
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": display_name,
                    "doc_type": "pdf",
                    "page": page_idx,
                    "page_label": str(page_num),
                    "unit": "Page",
                    "citation": f"({display_name}, Page {page_num})",
                },
            )
        )
    return docs


def _load_pptx(path: Path, display_name: str) -> list[Document]:
    prs = Presentation(str(path))
    docs: list[Document] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = "\n".join(p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip())
                if txt:
                    parts.append(txt)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Speaker Notes: {notes}")
        content = "\n".join(parts).strip()
        if not content:
            continue
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source": display_name,
                    "doc_type": "pptx",
                    "page": idx - 1,
                    "page_label": str(idx),
                    "unit": "Slide",
                    "citation": f"({display_name}, Slide {idx})",
                },
            )
        )
    return docs


def load_and_split(
    file_path: str | Path,
    display_name: str | None = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    path = Path(file_path)
    name = display_name or path.name
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        raw_docs = _load_pdf(path, name)
    elif suffix == ".pptx":
        raw_docs = _load_pptx(path, name)
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Upload .pdf or .pptx files.")

    if not raw_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(raw_docs)
