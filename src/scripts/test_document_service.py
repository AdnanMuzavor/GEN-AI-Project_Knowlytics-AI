
"""
Test the document indexing service independently of Streamlit.
"""

import logging

from knowlytics_ai.services.document_service import (
    index_uploaded_document,
)

logging.basicConfig(level=logging.INFO)


def main() -> None:
    """Index a document supplied through the terminal."""

    file_path = input(
        "Enter the full path of a PDF, DOCX or TXT file: "
    ).strip().strip('"')

    if not file_path:
        print("Please provide a valid file path.")
        return

    from pathlib import Path

    path = Path(file_path)

    if not path.is_file():
        print("File does not exist.")
        return

    file_bytes = path.read_bytes()

    result = index_uploaded_document(
        filename=path.name,
        file_bytes=file_bytes,
    )

    print("\n========== INDEXING RESULT ==========")
    print(f"Filename: {result['filename']}")
    print(f"Document ID: {result['document_id']}")
    print(f"Chunks indexed: {result['chunk_count']}")
    print(f"Status: {result['status']}")
    print(f"Stored at: {result['stored_path']}")


if __name__ == "__main__":
    main()
