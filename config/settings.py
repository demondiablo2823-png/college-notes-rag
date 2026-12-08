import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

CHROMA_DIR = str(BASE_DIR / "chroma_db")
COLLECTION_NAME = "college_notes"

GROQ_LLM_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

OPENAI_LLM_MODELS = [
    "gpt-4o-mini",
    "gpt-4.1-mini",
]

HF_EMBEDDING_MODEL = os.getenv(
    "HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)


def get_api_key(provider: str, override: str | None = None) -> str:
    env_var = "GROQ_API_KEY" if provider.lower().strip() == "groq" else "OPENAI_API_KEY"
    key = (override or os.getenv(env_var) or "").strip()
    if not key:
        raise ValueError(f"{env_var} is missing. Add it to .env or paste it in the sidebar.")
    return key
