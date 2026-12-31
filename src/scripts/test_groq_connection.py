"""
Standalone Groq connection test.

Run from the project root:

    uv run python scripts/test_groq_connection.py

This script verifies that:
1. The .env file is loaded.
2. The Groq API key is available.
3. The LangChain Groq client can be initialised.
4. Groq can generate a response.
"""

import logging
import sys
from pathlib import Path

# Make the project root importable when this script is executed directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
parents=Path(__file__).resolve().parents
print(list(parents))

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowlytics_ai.services.chat_service import ask_assistant


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def main() -> None:
    """Run a simple end-to-end test of the Groq chat service."""

    question = "Explain Retrieval Augmented Generation (RAG) in simple terms."

    print("\nConnecting to Groq...")
    print(f"Question: {question}\n")

    # try:
    #     response = ask_assistant(question)

    #     print("=" * 60)
    #     print("KNOWLYTICS AI RESPONSE")
    #     print("=" * 60)
    #     print(response)
    #     print("=" * 60)

    #     print("\nGroq connection test successful!")

    # except Exception as error:
    #     print("\nGroq connection test failed.")
    #     print(f"Error: {error}")
    #     raise


if __name__ == "__main__":
    main()