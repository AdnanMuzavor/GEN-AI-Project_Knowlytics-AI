
"""
Test ChromaDB vector storage and semantic retrieval.

This script:
1. Loads documents from data/documents.
2. Splits them into chunks.
3. Stores the chunks in ChromaDB.
4. Performs a semantic similarity search.
5. Prints the retrieved content and source metadata.
"""

import logging
from pathlib import Path

from knowlytics_ai.ingestion.document_loader import load_document
from knowlytics_ai.ingestion.text_splitter import split_documents
from knowlytics_ai.vectorstore.chroma_store import (
    add_documents,
    similarity_search,
)

logging.basicConfig(level=logging.INFO)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIRECTORY = PROJECT_ROOT / "data" / "documents"

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def main() -> None:
    """Run the ChromaDB integration test."""

    if not DOCUMENTS_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Document directory not found: {DOCUMENTS_DIRECTORY}"
        )

    document_paths = [
        path
        for path in DOCUMENTS_DIRECTORY.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not document_paths:
        print("No supported documents found in data/documents.")
        return

    # Step 1: Load documents.
    documents = []

    for path in document_paths:
        loaded_documents = load_document(path)
        documents.extend(loaded_documents)

    print(f"\nOriginal documents/pages loaded: {len(documents)}")

    # Step 2: Split documents into chunks.
    chunks = split_documents(documents)

    print(f"Document chunks generated: {len(chunks)}")

    # Step 3: Store chunks in ChromaDB.
    document_ids = add_documents(chunks)

    print(f"Chunks indexed: {len(document_ids)}")

    # Step 4: Perform semantic similarity search.
    query = "How to start wildfly server containers."

    results = similarity_search(query=query, k=4)

    print(f"\nSearch query: {query}")
    print(f"Retrieved chunks: {len(results)}")

    # Step 5: Display retrieved chunks and metadata.
    for index, result in enumerate(results, start=1):
        print(f"\n{'=' * 60}")
        print(f"RESULT {index}")
        print(f"{'=' * 60}")

        print("Metadata:", result.metadata)
        print("Content:")
        print(result.page_content)


if __name__ == "__main__":
    main()
