# College Notes RAG

A lightweight study assistant for lecture PDFs and PowerPoint slides using ChromaDB, Hybrid Search (HuggingFace embeddings + BM25), and Streamlit.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/demondiablo2823-png/college-notes-rag/blob/main/LICENSE)

## Features

- Upload multiple `.pdf` and `.pptx` files stored persistently in [ChromaDB](https://www.trychroma.com/)
- Hybrid retrieval combining dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`) and sparse `BM25` via Reciprocal Rank Fusion
- Grounded answers with page and slide citations: `(filename.pdf, Page X)` and `(slides.pptx, Slide X)`
- Three study modes: Q&A with chat history, Flashcards, and Practice Quiz
- API-key support for Groq and OpenAI via `.env` or sidebar input
- Retrieval benchmark script (`eval.py`) for Recall@k, Precision@k, and MRR

## Project Structure

```text
college-notes-rag/
├── app.py                  # Streamlit interface
├── eval.py                 # Retrieval benchmark (Dense vs Sparse vs Hybrid)
├── chain/
│   └── qa_chain.py         # Retrieval + LLM prompt execution
├── config/
│   ├── llm.py              # Groq and OpenAI client setup
│   ├── prompt.py           # Q&A, Flashcards, and Quiz prompts
│   ├── settings.py         # Environment and model configuration
│   └── vectordb.py         # ChromaDB collection helpers
├── ingestion/
│   └── ingest.py           # PDF and PPTX loader + chunking
├── retrieval/
│   └── hybrid.py           # Dense + BM25 Reciprocal Rank Fusion
├── .env.example
├── requirements.txt
└── LICENSE
```

## Setup

```bash
git clone https://github.com/demondiablo2823-png/college-notes-rag.git
cd college-notes-rag
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your `GROQ_API_KEY` or `OPENAI_API_KEY` in `.env` (or paste it directly in the app sidebar).

## Run

```bash
streamlit run app.py
```

## Retrieval Benchmark

Create a JSON file with `[ {"question": "...", "expected_source": "notes.pdf", "expected_page": 2} ]` and run:

```bash
python eval.py --dataset eval_dataset.json --k 5
```

## License

[MIT](https://github.com/demondiablo2823-png/college-notes-rag/blob/main/LICENSE)
