"""
Standalone test for the Knowlytics AI agent.

Run from the project root:

    uv run python src/scripts/test_groq_connection.py

This script verifies that:
    1. The application configuration is available.
    2. The Groq client can be initialized.
    3. The LangChain agent can be created.
    4. The agent can process a user question.
    5. A response can be extracted successfully.
"""

import logging

from knowlytics_ai.services.chat_service import ask_assistant


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def main() -> None:
    """Execute a basic end-to-end agent test."""

    question = "Explain Retrieval Augmented Generation in simple terms."

    print("\nTesting Knowlytics AI agent...")
    print(f"\nQuestion: {question}\n")

    try:
        response = ask_assistant(question)

        print("=" * 60)
        print("KNOWLYTICS AI RESPONSE")
        print("=" * 60)
        print(response)
        print("=" * 60)

        print("\nAgent test successful!")

    except Exception:
        logging.exception("Agent test failed.")
        raise


if __name__ == "__main__":
    main()