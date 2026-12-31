
"""
Chat service.

This module exposes the application-level interface for interacting
with the Knowlytics AI conversational agent.

Responsibilities:
    - Validate incoming user questions.
    - Validate the conversation thread identifier.
    - Obtain the configured agent.
    - Invoke the agent using the supplied thread ID.
    - Extract and return the assistant's response.

The checkpointer uses the thread ID to retrieve and persist the
corresponding conversation state.
"""

import logging

from knowlytics_ai.agents.chat_agent import get_chat_agent


logger = logging.getLogger(__name__)


def ask_assistant(question: str, thread_id: str) -> str:
    """
    Generate an AI response within an existing conversation thread.

    Args:
        question:
            The latest question submitted by the user.

        thread_id:
            Unique identifier for the conversation.

            Reusing the same thread_id allows the agent to continue
            the corresponding conversation.

    Returns:
        str:
            The assistant's generated response.

    Raises:
        ValueError:
            If the question or thread ID is empty.

        Exception:
            If agent execution fails.

    Processing flow:
        1. Validate the question and thread ID.
        2. Obtain the configured agent.
        3. Build the agent configuration using the thread ID.
        4. Invoke the agent with the latest user message.
        5. Extract the final assistant response.
    """

    # Step 1: Validate the input.
    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    if not thread_id or not thread_id.strip():
        raise ValueError("A valid conversation thread ID is required.")

    try:

        # Step 2: Obtain the configured agent.
        agent = get_chat_agent()

        # Step 3: Configure the conversation thread.
        #
        # LangGraph uses configurable.thread_id to identify
        # the conversation whose state should be restored.
        config = {
            "configurable": {
                "thread_id": thread_id.strip(),
            }
        }

        # Step 4: Prepare the latest user message.
        #
        # We only send the latest message here.
        # The checkpointer restores previous messages automatically.
        agent_input = {
            "messages": [
                {
                    "role": "user",
                    "content": question.strip(),
                }
            ]
        }

        # Step 5: Invoke the agent.
        result = agent.invoke(
            agent_input,
            config=config,
        )

        # Step 6: Extract the final assistant message.
        messages = result["messages"]

        if not messages:
            raise RuntimeError("The agent returned no messages.")

        response = messages[-1].content

        if not isinstance(response, str):
            raise RuntimeError(
                "The agent returned an unexpected response format."
            )

        return response.strip()

    except Exception:
        logger.exception(
            "Failed to generate a response for thread_id=%s",
            thread_id,
        )
        raise
