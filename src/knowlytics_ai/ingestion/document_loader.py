
"""
Document loading utilities.

This module supports extracting text from PDF, DOCX and TXT files
and converting them into LangChain Document objects.
"""

import logging
from pathlib import Path

from docx import Document as WordDocument
from langchain_core.documents import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)


def load_pdf(file_path: Path) -> list[Document]:
    """
    Extract text from a PDF file.

    Each PDF page becomes a separate LangChain Document.
    Page numbers are stored in metadata (starting from 1).
    """

    reader = PdfReader(file_path)
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if not text.strip():
            logger.warning(
                "No extractable text found on page %s of %s",
                page_number,
                file_path.name,
            )
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "file_type": "pdf",
                    "page": page_number,
                },
            )
        )

    return documents


def load_docx(file_path: Path) -> list[Document]:
    """
    Extract text from a DOCX file.

    Extracts both paragraphs and table contents.
    Initially, the entire file becomes one Document.
    """

    word_document = WordDocument(file_path)

    content = []

    # Extract paragraph text.
    for paragraph in word_document.paragraphs:
        if paragraph.text.strip():
            content.append(paragraph.text)

    # Extract table contents.
    for table in word_document.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells
            )

            if row_text.strip():
                content.append(row_text)

    extracted_text = "\n".join(content)

    if not extracted_text.strip():
        return []

    return [
        Document(
            page_content=extracted_text,
            metadata={
                "source": file_path.name,
                "file_type": "docx",
            },
        )
    ]


def load_txt(file_path: Path) -> list[Document]:
    """
    Extract text from a TXT file.

    The entire file becomes one LangChain Document.
    """

    extracted_text = file_path.read_text(encoding="utf-8-sig")

    if not extracted_text.strip():
        return []

    return [
        Document(
            page_content=extracted_text,
            metadata={
                "source": file_path.name,
                "file_type": "txt",
            },
        )
    ]


def load_document(file_path: str | Path) -> list[Document]:
    """
    Load a supported document and return LangChain Documents.

    Supported formats:
        - PDF
        - DOCX
        - TXT

    Args:
        file_path: Path to the document.

    Returns:
        A list of LangChain Document objects.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is unsupported.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received: {path}")

    extension = path.suffix.lower()

    logger.info("Loading document: %s", path.name)

    if extension == ".pdf":
        documents = load_pdf(path)

    elif extension == ".docx":
        documents = load_docx(path)

    elif extension == ".txt":
        documents = load_txt(path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    logger.info(
        "Successfully extracted %s document(s) from %s",
        len(documents),
        path.name,
    )

    return documents
