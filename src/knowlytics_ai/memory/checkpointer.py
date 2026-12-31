
"""
SQLite conversation checkpointer.

This module manages the persistent storage of conversational agent state.

LangGraph's SqliteSaver stores checkpoints associated with individual
conversation threads. A thread is identified by its unique thread_id.

Responsibilities:
    - Determine the location of the checkpoint database.
    - Create the database directory if it does not exist.
    - Establish a SQLite connection.
    - Create and expose a reusable SqliteSaver instance.

The checkpointer is shared by the application process rather than being
recreated for every user message.
"""

import sqlite3
from functools import lru_cache
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


# ---------------------------------------------------------------------
# Database location
# ---------------------------------------------------------------------

# This file is located at:
#
# project_root/src/knowlytics_ai/memory/checkpointer.py
#
# parents[0] -> memory
# parents[1] -> knowlytics_ai
# parents[2] -> src
# parents[3] -> project root

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_DIRECTORY = PROJECT_ROOT / "data" / "checkpoints"

CHECKPOINT_DATABASE = CHECKPOINT_DIRECTORY / "conversations.sqlite"


# ---------------------------------------------------------------------
# Checkpointer factory
# ---------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_checkpointer() -> SqliteSaver:
    """
    Create and return the application's SQLite checkpointer.

    The function performs the following operations:

        1. Creates the checkpoint directory if necessary.
        2. Opens a connection to the SQLite checkpoint database.
        3. Creates a SqliteSaver using that connection.
        4. Returns the reusable checkpointer.

    Returns:
        SqliteSaver:
            A checkpoint saver backed by SQLite.

    Notes:
        - The connection remains open for the application's lifetime.
        - check_same_thread=False allows the connection to be used
          across Streamlit worker threads.
        - SqliteSaver internally uses a lock around its operations.
        - The connection is cached so we don't create a new connection
          for every message.

    This implementation is intended for our current synchronous,
    lightweight application.
    """

    # Ensure that the directory exists before connecting to SQLite.
    CHECKPOINT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Establish the SQLite database connection.
    #
    # If conversations.sqlite does not exist, SQLite creates it.
    #
    # check_same_thread=False is used because Streamlit may execute
    # application code from different threads.
    connection = sqlite3.connect(
        str(CHECKPOINT_DATABASE),
        check_same_thread=False,
    )

    # Wrap the SQLite connection with LangGraph's checkpoint saver.
    checkpointer = SqliteSaver(connection)

    return checkpointer
