
import uuid

from knowlytics_ai.agents.chat_agent import get_chat_agent
from knowlytics_ai.services.chat_service import ask_assistant


def print_conversation_state(thread_id: str) -> None:
    """Print the current LangGraph conversation state."""

    agent = get_chat_agent()

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    state = agent.get_state(config)

    messages = state.values.get("messages", [])

    print("\n" + "=" * 60)
    print("CONVERSATION STATE")
    print("=" * 60)

    print(f"Total messages in state: {len(messages)}")

    for index, message in enumerate(messages, start=1):
        message_type = type(message).__name__
        content = message.content

        print(f"\nMessage {index}")
        print(f"Type: {message_type}")
        print(f"Content: {str(content)[:200]}")

    print("=" * 60)


def main():

    thread_id = f"summarization-test-{uuid.uuid4()}"

    important_code = "ORBIT-742"

    questions = [
        f"Remember this project reference code: {important_code}.",
        "Explain Retrieval Augmented Generation.",
        "What are embeddings?",
        # "Explain vector databases.",
        # "How does document chunking improve RAG?",
        # "Explain semantic search.",
    ]

    for index, question in enumerate(questions, start=1):

        print(f"\nUSER TURN {index}: {question}")

        response = ask_assistant(
            question=question,
            thread_id=thread_id
        )

        print(f"ASSISTANT: {response[:300]}")

        # Inspect the conversation after every exchange.
        print_conversation_state(thread_id)

    recall_response = ask_assistant(
        question=(
            "What exact project reference code did I ask you "
            "to remember at the beginning? Return the exact code."
        ),
        thread_id=thread_id
    )

    print("\nFINAL RECALL TEST")
    print(recall_response)

    if important_code in recall_response:
        print("\nSUCCESS: Important information survived.")
    else:
        print("\nWARNING: Important information was not recalled.")


if __name__ == "__main__":
    main()
