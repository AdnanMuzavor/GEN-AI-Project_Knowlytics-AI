
"""
Document retrieval module.

This module creates and exposes a LangChain retriever
that searches the Knowlytics AI ChromaDB collection.
"""

import logging
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from knowlytics_ai.vectorstore.chroma_store import get_vector_store

logger = logging.getLogger(__name__)

# Number of document chunks to retrieve for each question.
RETRIEVAL_TOP_K = 4


@lru_cache(maxsize=1)
def get_retriever() -> BaseRetriever:
    """
    Create and cache the document retriever.

    The retriever uses similarity search over the
    persistent ChromaDB vector store.

    Returns:
        BaseRetriever: Configured LangChain retriever.
    """

    vector_store = get_vector_store()

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": RETRIEVAL_TOP_K,
        },
    )

    logger.info("Document retriever initialised.")

    return retriever


def retrieve_documents(query: str) -> list[Document]:
    """
    Retrieve relevant document chunks for a user query.

    Args:
        query: User's natural-language question.

    Returns:
        list[Document]: Retrieved document chunks.
    """

    if not query.strip():
        raise ValueError("Retrieval query cannot be empty.")

    retriever = get_retriever()

    documents = retriever.invoke(query.strip())

    logger.info(
        "Retrieved %d document chunks.",
        len(documents),
    )

    return documents
