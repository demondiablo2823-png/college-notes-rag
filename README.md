# College Notes RAG

A study assistant for lecture PDFs and PowerPoint slides using ChromaDB, hybrid search (HuggingFace embeddings + BM25), and Streamlit.

## Features

- Multi-file upload for `.pdf` and `.pptx` notes stored locally in [ChromaDB](https://www.trychroma.com/)
- Hybrid search combining `sentence-transformers/all-MiniLM-L6-v2` and `BM25` via Reciprocal Rank Fusion
- Grounded responses with inline page and slide citations (`[filename.pdf, p. X]` and `[slides.pptx, slide X]`)
- Three study modes: Q&A with chat history, Flashcards, and Practice Quiz
- Groq and OpenAI support via `.env` or sidebar key input
- Retrieval benchmark (`eval.py`) for Recall@k, Precision@k, and MRR

## Structure

- `app.py`: Streamlit interface
- `eval.py`: Retrieval benchmark script (Dense vs Sparse vs Hybrid)
- `chain/qa_chain.py`: Retrieval and prompt execution
- `config/`: Environment settings, LLM client, ChromaDB wrapper, and prompts
- `ingestion/ingest.py`: PDF and PPTX text extraction and chunking
- `retrieval/hybrid.py`: Dense + BM25 hybrid retriever

## Setup

```bash
git clone https://github.com/demondiablo2823-png/college-notes-rag.git
cd college-notes-rag
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add `GROQ_API_KEY` or `OPENAI_API_KEY` to `.env`, or paste it in the sidebar.

## Run

```bash
streamlit run app.py
```

## Benchmark

Provide a JSON dataset of `{ "question": "...", "expected_source": "notes.pdf", "expected_page": 2 }` entries:

```bash
python eval.py --dataset eval_dataset.json --k 5
```

## License

[MIT](https://github.com/demondiablo2823-png/college-notes-rag/blob/main/LICENSE)
