
"""
Text splitting utilities.

This module converts large LangChain Documents into smaller,
overlapping chunks suitable for embedding and vector storage.
"""

import logging

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# Initial chunking configuration.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def split_documents(
    documents: list[Document],
) -> list[Document]:
    """
    Split a collection of documents into smaller chunks.

    Args:
        documents: Original LangChain Documents.

    Returns:
        A list of smaller Documents with their original metadata
        preserved.
    """

    if not documents:
        logger.warning("No documents provided for splitting.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
        add_start_index=True,
    )

    chunks = splitter.split_documents(documents)

    logger.info(
        "Split %s documents into %s chunks.",
        len(documents),
        len(chunks),
    )

    return chunks
