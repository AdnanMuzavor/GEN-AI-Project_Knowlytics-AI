
"""
Test document splitting functionality.
"""

import logging
from pathlib import Path

from knowlytics_ai.ingestion.document_loader import load_document
from knowlytics_ai.ingestion.text_splitter import split_documents


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIRECTORY = PROJECT_ROOT / "data" / "documents"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def main():

    files = [
        file
        for file in DOCUMENTS_DIRECTORY.iterdir()
        if file.is_file()
        and file.suffix.lower() in {".pdf", ".docx", ".txt"}
    ]

    if not files:
        print("No supported documents found.")
        return

    for file_path in files:

        print("\n" + "=" * 70)
        print(f"FILE: {file_path.name}")
        print("=" * 70)

        documents = load_document(file_path)

        chunks = split_documents(documents)

        print(f"Original documents: {len(documents)}")
        print(f"Generated chunks: {len(chunks)}")

        for index, chunk in enumerate(chunks, start=1):

            print(f"\nCHUNK {index}")
            print(f"Metadata: {chunk.metadata}")
            print(f"Character count: {len(chunk.page_content)}")
            print(f"Content preview:\n{chunk.page_content[:300]}")


if __name__ == "__main__":
    main()
