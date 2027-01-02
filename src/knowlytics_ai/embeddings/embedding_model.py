
"""
Embedding model configuration.

This module initialises and provides a reusable Hugging Face
embedding model for document and query embeddings.
"""

import logging
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

# Model identifier from Hugging Face.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Initialise and return the Hugging Face embedding model.

    The model is cached so that it is loaded only once during
    the application's lifetime.

    Returns:
        A configured HuggingFaceEmbeddings instance.
    """

    logger.info(
        "Loading embedding model: %s",
        EMBEDDING_MODEL_NAME,
    )

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={
            "device": "cpu",
        },
        encode_kwargs={
            "normalize_embeddings": True
        },
        show_progress=False,
    )

    logger.info("Embedding model loaded successfully.")

    return embeddings
