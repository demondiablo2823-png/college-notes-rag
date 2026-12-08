from pathlib import Path
import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pptx import Presentation

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def _make_doc(text, source, page_num, unit):
    return Document(
        page_content=text,
        metadata={
            "source": source,
            "page": page_num - 1,
            "page_label": str(page_num),
            "unit": unit,
            "citation": f"[{source}, {unit} {page_num}]",
        },
    )


def _load_pdf(path, display_name):
    docs = []
    with pymupdf.open(path) as pdf:
        for idx, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if text:
                docs.append(_make_doc(text, display_name, idx, "p."))
    return docs


def _load_pptx(path, display_name):
    prs = Presentation(str(path))
    docs = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                lines = [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
                if lines:
                    parts.append("\n".join(lines))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Speaker Notes: {notes}")
        content = "\n".join(parts).strip()
        if content:
            docs.append(_make_doc(content, display_name, idx, "slide"))
    return docs


def load_and_split(file_path, display_name=None, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    path = Path(file_path)
    name = display_name or path.name
    ext = path.suffix.lower()

    if ext == ".pdf":
        raw_docs = _load_pdf(path, name)
    elif ext == ".pptx":
        raw_docs = _load_pptx(path, name)
    else:
        raise ValueError(f"Unsupported file type '{ext}'. Upload .pdf or .pptx files.")

    if not raw_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(raw_docs)
