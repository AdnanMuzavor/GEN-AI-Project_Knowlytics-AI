
"""
ChromaDB vector store integration.

This module provides functions to:
1. Initialise a persistent ChromaDB vector store.
2. Add document chunks with deterministic IDs.
3. Retrieve relevant document chunks using semantic similarity.
"""

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_chroma import Chroma

from knowlytics_ai.embeddings.embedding_model import get_embedding_model

logger = logging.getLogger(__name__)

# Resolve the project root from this module's location.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# ChromaDB data will be stored here.
CHROMA_PERSIST_DIRECTORY = PROJECT_ROOT / "data" / "chroma"

# Name of the collection inside ChromaDB.
COLLECTION_NAME = "knowlytics_documents"


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """
    Initialise and return the persistent ChromaDB vector store.

    The embedding model used here must be the same model used
    when converting user queries into vectors.

    Returns:
        Chroma: Persistent ChromaDB vector store instance.
    """

    CHROMA_PERSIST_DIRECTORY.mkdir(parents=True, exist_ok=True)

    embedding_model = get_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_PERSIST_DIRECTORY),
    )

    logger.info("ChromaDB vector store initialised.")

    return vector_store


def generate_chunk_id(document: Document) -> str:
    """
    Generate a deterministic ID for a document chunk.

    The ID is calculated using the document metadata and content.
    Therefore, the same chunk will generate the same ID when
    processed again.

    Args:
        document: Document chunk to identify.

    Returns:
        str: SHA-256 based chunk ID.
    """

    identifier_data = {
        "metadata": document.metadata,
        "content": document.page_content,
    }

    identifier_string = json.dumps(
        identifier_data,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )

    return hashlib.sha256(
        identifier_string.encode("utf-8")
    ).hexdigest()


def add_documents(documents: list[Document]) -> list[str]:
    """
    Add document chunks to ChromaDB.

    Each chunk receives a deterministic ID to avoid creating
    duplicate records when unchanged chunks are indexed again.

    Args:
        documents: List of document chunks.

    Returns:
        list[str]: IDs of the indexed chunks.
    """

    if not documents:
        logger.warning("No document chunks received for indexing.")
        return []

    vector_store = get_vector_store()

    document_ids = [
        generate_chunk_id(document)
        for document in documents
    ]

    vector_store.add_documents(
        documents=documents,
        ids=document_ids,
    )

    logger.info(
        "Indexed %d document chunks into ChromaDB.",
        len(documents),
    )

    return document_ids
def delete_documents_by_id(document_id: str) -> None:
    """
    Delete all chunks belonging to a document from ChromaDB.
    """

    if not document_id.strip():
        raise ValueError("Document ID cannot be empty.")

    vector_store = get_vector_store()

    vector_store.delete(
        where={"document_id": document_id}
    )

    logger.info(
        "Deleted chunks for document ID: %s",
        document_id,
    )


def similarity_search(
    query: str,
    k: int = 4,
) -> list[Document]:
    """
    Retrieve the most semantically relevant document chunks.

    Args:
        query: User's natural-language question.
        k: Maximum number of relevant chunks to retrieve.

    Returns:
        list[Document]: Retrieved document chunks with metadata.
    """

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    vector_store = get_vector_store()

    results = vector_store.similarity_search(
        query=query,
        k=k,
    )

    logger.info(
        "Retrieved %d chunks for the supplied query.",
        len(results),
    )

    return results
