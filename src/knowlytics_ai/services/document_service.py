
"""
Document indexing service.

Coordinates the complete document ingestion workflow:
1. Validate and save the uploaded file.
2. Load its contents.
3. Split the contents into chunks.
4. Attach document-level metadata.
5. Store the chunks in ChromaDB.
"""

import hashlib
import logging
import re
from pathlib import Path

from langchain_core.documents import Document

from knowlytics_ai.ingestion.document_loader import load_document
from knowlytics_ai.ingestion.text_splitter import split_documents
from knowlytics_ai.vectorstore.chroma_store import add_documents

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS_DIRECTORY = PROJECT_ROOT / "data" / "documents"

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _calculate_file_hash(file_bytes: bytes) -> str:
    """Return the SHA-256 hash of the uploaded file."""

    return hashlib.sha256(file_bytes).hexdigest()


def _sanitize_filename(filename: str) -> str:
    """
    Extract and sanitize the uploaded filename.

    Prevents directory traversal and removes unsafe characters.
    """

    filename = filename.replace("\\", "/").split("/")[-1]
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)

    if not filename or filename in {".", ".."}:
        raise ValueError("Invalid filename.")

    return filename


def index_uploaded_document(
    filename: str,
    file_bytes: bytes,
) -> dict:
    """
    Save, process and index an uploaded document.

    Args:
        filename: Original uploaded filename.
        file_bytes: Binary contents of the uploaded file.

    Returns:
        dict containing document information and indexing statistics.
    """

    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    safe_filename = _sanitize_filename(filename)
    file_extension = Path(safe_filename).suffix.lower()

    if file_extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {file_extension}"
        )

    # Step 1: Generate a stable identifier from file contents.
    content_hash = _calculate_file_hash(file_bytes)

    document_id = hashlib.sha256(
        f"{safe_filename.casefold()}:{content_hash}".encode("utf-8")
    ).hexdigest()

    # Step 2: Create the document storage directory.
    DOCUMENTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Step 3: Save the uploaded file.
    stored_filename = f"{document_id[:12]}_{safe_filename}"
    file_path = DOCUMENTS_DIRECTORY / stored_filename

    if not file_path.exists():
        file_path.write_bytes(file_bytes)

    logger.info(
        "Saved uploaded document: %s",
        stored_filename,
    )

    # Step 4: Load the document.
    loaded_documents = load_document(file_path)

    if not loaded_documents:
        raise ValueError(
            "No readable content found in the uploaded document."
        )

    # Step 5: Split the document into chunks.
    chunks = split_documents(loaded_documents)

    if not chunks:
        raise ValueError(
            "Document processing did not produce any chunks."
        )

    # Step 6: Attach document-level metadata to every chunk.
    for chunk in chunks:
        chunk.metadata["document_id"] = document_id
        chunk.metadata["source"] = safe_filename
        chunk.metadata["content_hash"] = content_hash

    # Step 7: Store chunks in ChromaDB.
    indexed_chunk_ids = add_documents(chunks)

    logger.info(
        "Successfully indexed %d chunks from %s.",
        len(indexed_chunk_ids),
        safe_filename,
    )

    return {
        "document_id": document_id,
        "filename": safe_filename,
        "stored_path": str(file_path),
        "chunk_count": len(indexed_chunk_ids),
        "status": "indexed",
        "content_hash": content_hash,
    }


def delete_indexed_document(document: dict) -> None:
    """
    Delete a document's indexed chunks and stored file.
    """

    from knowlytics_ai.vectorstore.chroma_store import (
        delete_documents_by_id,
    )

    document_id = document["document_id"]
    stored_path = Path(document["stored_path"])
    filename = document.get("name") or document.get("filename", "Unknown")

    # Delete indexed chunks first.
    delete_documents_by_id(document_id)

    # Delete the physical file.
    if stored_path.exists():
        stored_path.unlink()

    logger.info(
        "Successfully deleted document: %s",
        filename,
    )


def get_document_id(filename: str, file_bytes: bytes) -> str:
    """
    Generate a deterministic ID from the filename and file contents.
    """

    safe_filename = _sanitize_filename(filename)
    content_hash = _calculate_file_hash(file_bytes)

    return hashlib.sha256(
        f"{safe_filename.casefold()}:{content_hash}".encode("utf-8")
    ).hexdigest()