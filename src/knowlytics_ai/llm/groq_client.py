"""
Groq LLM client.

This module is responsible for initialising and exposing the Groq chat model
through LangChain.

Other application modules should use get_groq_chat_model() rather than
creating their own ChatGroq instances.
"""

from functools import lru_cache

from langchain_groq import ChatGroq

from knowlytics_ai.config import get_settings

@lru_cache(maxsize=1)
def get_groq_chat_model() -> ChatGroq:
    """
    Create and return a configured Groq chat model.

    The model configuration is loaded from the application's central
    settings module.

    Returns:
        ChatGroq: A LangChain chat model connected to Groq.

    Notes:
        The returned model is cached to avoid repeatedly constructing
        the client during the application's lifetime.
    """

    settings = get_settings()

    llm = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0.2,
        max_tokens=1024,
    )

    return llm