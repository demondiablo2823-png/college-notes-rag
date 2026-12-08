from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from config.settings import get_api_key


def get_llm(provider, model_name, api_key=None, temperature=0.2):
    name = provider.lower().strip()
    key = get_api_key(name, override=api_key)
    if name == "groq":
        return ChatGroq(api_key=key, model=model_name, temperature=temperature)
    if name == "openai":
        return ChatOpenAI(api_key=key, model=model_name, temperature=temperature)
    raise ValueError(f"Unsupported provider: {provider}")
