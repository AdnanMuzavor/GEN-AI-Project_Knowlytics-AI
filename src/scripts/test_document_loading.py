
"""
Test document loading functionality.

Place PDF, DOCX and TXT files inside data/documents
before executing this script.
"""

import logging
from pathlib import Path

from knowlytics_ai.ingestion.document_loader import load_document


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIRECTORY = PROJECT_ROOT / "data" / "documents"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def main():

    if not DOCUMENTS_DIRECTORY.exists():
        print("Documents directory does not exist.")
        return

    supported_extensions = {".pdf", ".docx", ".txt"}

    files = [
        file
        for file in DOCUMENTS_DIRECTORY.iterdir()
        if file.is_file()
        and file.suffix.lower() in supported_extensions
    ]

    if not files:
        print("No supported documents found.")
        print(f"Place test files inside: {DOCUMENTS_DIRECTORY}")
        return

    for file_path in files:

        print("\n" + "=" * 70)
        print(f"FILE: {file_path.name}")
        print("=" * 70)

        try:
            documents = load_document(file_path)

            print(f"Number of Documents: {len(documents)}")

            for index, document in enumerate(documents, start=1):

                print(f"\nDocument {index}")
                print(f"Metadata: {document.metadata}")
                print(f"Content length: {len(document.page_content)}")
                print(f"Content preview:\n{document.page_content[:500]}")

        except Exception:
            logging.exception(
                "Failed to load document: %s",
                file_path.name,
            )


if __name__ == "__main__":
    main()
