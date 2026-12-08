from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from config.settings import get_api_key


def get_llm(provider: str, model_name: str, api_key: str | None = None, temperature: float = 0.2):
    provider_key = provider.lower().strip()
    resolved_key = get_api_key(provider_key, override=api_key)
    if provider_key == "groq":
        return ChatGroq(api_key=resolved_key, model=model_name, temperature=temperature)
    if provider_key == "openai":
        return ChatOpenAI(api_key=resolved_key, model=model_name, temperature=temperature)
    raise ValueError(f"Unsupported provider: {provider}")
