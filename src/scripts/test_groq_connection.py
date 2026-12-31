
"""
Persistent conversation memory test.

Run from the project root:

    uv run python src/scripts/test_groq_connection.py seed

Then stop the process and run:

    uv run python src/scripts/test_groq_connection.py recall

Both executions use the same thread ID.

The recall test verifies that conversation state was persisted
in the SQLite checkpoint database.
"""

import logging
import sys

from knowlytics_ai.services.chat_service import ask_assistant


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


# Keep this ID constant between test executions.
TEST_THREAD_ID = "knowlytics-persistence-test-001"

TEST_CODE = "ORBIT-742"


def main() -> None:
    """Execute the selected persistence test."""

    if len(sys.argv) != 2 or sys.argv[1] not in {"seed", "recall"}:
        print("Usage:")
        print("  uv run python src/scripts/test_groq_connection.py seed")
        print("  uv run python src/scripts/test_groq_connection.py recall")
        return

    mode = sys.argv[1]

    if mode == "seed":

        question = (
            f"Remember this test code for our conversation: {TEST_CODE}. "
            "Reply with a short confirmation."
        )

    else:

        question = (
            "What exact test code did I ask you to remember earlier? "
            "Return only the code."
        )

    print(f"\nTest mode: {mode}")
    print(f"Thread ID: {TEST_THREAD_ID}")
    print(f"Question: {question}\n")

    response = ask_assistant(
        question=question,
        thread_id=TEST_THREAD_ID,
    )

    print("=" * 60)
    print("KNOWLYTICS AI RESPONSE")
    print("=" * 60)
    print(response)
    print("=" * 60)

    if mode == "recall":
        if TEST_CODE in response:
            print("\nSUCCESS: Persistent conversation memory verified!")
        else:
            print(
                "\nWARNING: The expected code was not found. "
                "Inspect the saved thread and model response."
            )


if __name__ == "__main__":
    main()
