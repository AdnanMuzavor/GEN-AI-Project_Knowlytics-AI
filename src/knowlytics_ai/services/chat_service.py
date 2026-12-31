"""
Chat service.

This module contains the application-level logic for generating responses.

The service receives a user's question, prepares the prompt, invokes the
configured LLM, and returns the generated response.

The UI should call this service instead of communicating directly with
the LLM provider.
"""

import logging

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from knowlytics_ai.llm.groq_client import get_groq_chat_model


logger = logging.getLogger(__name__)

# Define the assistant's behaviour.
#
# Later, we will expand this prompt to include:
# - Retrieved document context
# - Database schema information
# - SQL query results
# - Source citations
SYSTEM_PROMPT = """
You are Knowlytics AI, an intelligent knowledge and data assistant.

Your responsibilities:
1. Answer questions clearly and accurately.
2. Explain technical concepts in a structured manner.
3. Use simple language whenever possible.
4. If you are uncertain, clearly communicate that uncertainty.
5. Never invent facts, sources, or database results.

At this stage, you are operating as a general-purpose AI assistant.
You do not yet have access to the user's uploaded documents or databases.
"""

# Create a reusable prompt template.
#
# The system message defines the assistant's behaviour.
# The human message contains the user's actual question.
CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)

def ask_assistant(question: str) -> str:
    """
    Generate an AI response for the supplied question.

    Args:
        question: The question submitted by the user.

    Returns:
        str: The assistant's generated response.

    Raises:
        ValueError: If the question is empty.
        Exception: If the underlying LLM request fails.

    Processing flow:
        1. Validate the user's question.
        2. Obtain the configured Groq model.
        3. Construct a LangChain processing pipeline.
        4. Invoke the pipeline with the user's question.
        5. Return the generated text.
    """

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    try:
        llm = get_groq_chat_model()

        # Build the processing pipeline.
        #
        # CHAT_PROMPT prepares the messages.
        # llm sends them to Groq and receives a response.
        # StrOutputParser extracts the textual response.
        chain = CHAT_PROMPT | llm | StrOutputParser()

        # Execute the pipeline.
        response = chain.invoke(
            {
                "question": question.strip(),
            }
        )

        return response.strip()

    except Exception as exception:
        # Log the full error for developer troubleshooting.
        # Avoid exposing API keys or internal exception details to end users.
        logger.exception(f"Failed to generate an assistant response. Exception: {exception}")

        raise