
"""
Test the Knowlytics AI RAG pipeline.

Accepts a user question, retrieves relevant document
chunks, generates an answer, and displays source details.
"""

import logging

from knowlytics_ai.services.rag_service import ask_documents

logging.basicConfig(level=logging.INFO)


def main() -> None:
    """Execute an interactive RAG test."""

    print("\n========== KNOWLYTICS AI RAG TEST ==========\n")

    question = input("Enter your question: ").strip()

    if not question:
        print("Please enter a valid question.")
        return

    result = ask_documents(question)

    print("\n========== GENERATED ANSWER ==========\n")
    print(result["answer"])

    print("\n========== RETRIEVED SOURCES ==========\n")

    for source in result["sources"]:

        print(f"Reference: [{source['label']}]")
        print(f"Document: {source['source']}")
        print(f"Page: {source['page']}")

        print("\nRetrieved content:")
        print(source["content"])

        print("\n" + "-" * 60)


if __name__ == "__main__":
    main()
