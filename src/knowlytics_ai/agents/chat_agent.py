"""
Knowlytics AI conversational agent.

This module is responsible for constructing the central conversational
agent used by the application.

The agent is built using LangChain's create_agent() API.

Current capabilities:
    - Conversational responses using the configured Groq model.
    - Behaviour controlled through a system prompt.

Planned capabilities:
    - Conversation persistence using a checkpointer.
    - Context-window management using summarization middleware.
    - Document retrieval tools.
    - SQL analysis tools.

The agent is created once and reused by the application.
"""

import logging
from functools import lru_cache

from langchain.agents import create_agent

from knowlytics_ai.llm.groq_client import get_groq_chat_model


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Agent instructions
# ---------------------------------------------------------------------

SYSTEM_PROMPT = """
You are Knowlytics AI, an intelligent knowledge and data assistant.

Your responsibilities:

1. Answer questions clearly and accurately.
2. Explain technical concepts in a structured manner.
3. Use simple language whenever possible.
4. Break complex explanations into logical steps.
5. If you are uncertain, clearly communicate that uncertainty.
6. Never invent facts, sources, or database results.

Current limitations:

You are currently operating as a general-purpose conversational assistant.

You do not yet have access to:
- Uploaded documents.
- External knowledge bases.
- Connected SQL databases.

Do not claim to have accessed these resources unless the corresponding
capabilities are implemented and made available to you.
"""


# ---------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_chat_agent():
    """
    Create and return the Knowlytics AI conversational agent.

    Processing:
        1. Obtain the configured Groq chat model.
        2. Pass the model to LangChain's create_agent().
        3. Configure the agent's system instructions.
        4. Return the compiled agent.

    Returns:
        A compiled LangChain agent.

    Notes:
        - tools=[] means the agent currently has no external tools.
        - No checkpointer is configured at this stage.
        - No summarization middleware is configured at this stage.
        - The agent instance is cached and reused.

    We will extend this factory when implementing memory and tools.
    """

    logger.info("Initializing Knowlytics AI agent.")

    # Obtain our already-configured Groq model.
    llm = get_groq_chat_model()

    # Construct the agent.
    agent = create_agent(
        model=llm,
        tools=[],
        system_prompt=SYSTEM_PROMPT,
        name="knowlytics_chat_agent",
    )

    logger.info("Knowlytics AI agent initialized successfully.")

    return agent