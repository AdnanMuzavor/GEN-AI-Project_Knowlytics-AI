"""
Chat service.

This module contains the application-level logic for interacting with
the Knowlytics AI conversational agent.

Responsibilities:
    - Validate incoming user questions.
    - Obtain the configured conversational agent.
    - Invoke the agent with the user's message.
    - Extract and return the assistant's response.

The Streamlit UI should communicate with this service instead of
directly interacting with the agent or LLM provider.
"""

import logging

from knowlytics_ai.agents.chat_agent import get_chat_agent


logger = logging.getLogger(__name__)


def ask_assistant(question: str) -> str:
    """
    Generate an assistant response for the supplied question.

    Args:
        question:
            The question submitted by the user.

    Returns:
        str:
            The assistant's generated response.

    Raises:
        ValueError:
            If the supplied question is empty.

        Exception:
            If agent execution fails.

    Processing flow:
        1. Validate the question.
        2. Obtain the Knowlytics AI agent.
        3. Invoke the agent with the user's message.
        4. Extract the final AI response.
        5. Return the response as a string.

    Note:
        Conversation persistence is not configured yet.
        Each invocation currently receives only the supplied question.
    """

    # Step 1: Validate the incoming question.
    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    try:

        # Step 2: Obtain the configured agent.
        agent = get_chat_agent()

        # Step 3: Prepare the agent input.
        #
        # LangChain agents use a messages list as their conversation state.
        # We pass the user's latest message to the agent.
        agent_input = {
            "messages": [
                {
                    "role": "user",
                    "content": question.strip(),
                }
            ]
        }

        # Step 4: Execute the agent.
        #
        # invoke() runs the agent until it reaches its final state.
        result = agent.invoke(agent_input)

        # Step 5: Extract the final assistant message.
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
        logger.exception("Failed to generate an assistant response.")
        raise