
"""
Knowlytics AI conversational agent.

This module constructs the central conversational agent.

Responsibilities:
    - Obtain the configured Groq model.
    - Define the agent's behaviour.
    - Attach the SQLite checkpointer.
    - Create and cache the compiled agent.

The checkpointer allows the agent to persist and restore conversation
state using a unique thread_id.
"""

import logging
from functools import lru_cache

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

from knowlytics_ai.llm.groq_client import get_groq_chat_model
from knowlytics_ai.memory.checkpointer import get_checkpointer
from knowlytics_ai.config import get_settings

logger = logging.getLogger(__name__)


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
# Summarization configuration
# ---------------------------------------------------------------------

settings = get_settings()

SUMMARY_TRIGGER = ("tokens", settings.summary_trigger_token_count)

SUMMARY_KEEP = ("messages", settings.summary_trigger_messages_keep_count)

@lru_cache(maxsize=1)
def get_chat_agent():
    """
    Create and return the Knowlytics AI conversational agent.

    The agent is configured with:
        - Groq as its language model.
        - A central system prompt.
        - An SQLite checkpointer for persistent conversation state.

    Returns:
        A compiled LangChain agent with checkpointing enabled.

    Notes:
        The agent instance is cached and reused by the application.
    """

    logger.info("Initializing Knowlytics AI agent.")

    # Obtain the configured Groq model.
    llm = get_groq_chat_model()

    # Obtain the persistent SQLite checkpointer.
    checkpointer = get_checkpointer()

    # Configure conversation summarization.
    summarization_middleware = SummarizationMiddleware(
        model=llm,
        trigger=SUMMARY_TRIGGER,
        keep=SUMMARY_KEEP,
    )


    # Create the agent and attach the checkpointer.
    agent = create_agent(
        model=llm,
        tools=[],
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            summarization_middleware,
        ],
        checkpointer=checkpointer,
        name="knowlytics_chat_agent",
    )

    logger.info("Knowlytics AI agent initialized successfully.")

    return agent
