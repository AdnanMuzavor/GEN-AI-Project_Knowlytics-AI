"""
Application configuration.

This module loads configuration values from the project's root .env file.

Centralising configuration prevents different modules from independently
reading environment variables and makes it easier to change settings later.

Never store actual API keys or passwords in this source file.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Resolve the project root.
#
# config.py is located at:
# project_root/knowlytics_ai/config.py
#
# Therefore, its parent's parent is the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Load environment variables from the root .env file.
# override=False means existing environment variables take precedence.
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_FILE, override=False)

@dataclass(frozen=True)
class Settings:
    """
    Holds application-wide configuration.

    frozen=True makes the configuration immutable after creation.
    This prevents accidental changes to settings while the application runs.
    """

    groq_api_key: str
    groq_model: str
    summary_trigger_token_count:int
    summary_trigger_messages_keep_count:int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Load and return application settings.

    The function validates required configuration values and caches the
    resulting Settings object so that environment variables are not
    repeatedly loaded and validated.

    Returns:
        Settings: Validated application configuration.

    Raises:
        ValueError: If the required Groq API key is missing.
    """

    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    summary_trigger_token_count=os.getenv("SUMMARY_TRIGGER_TOKENS", 120)
    summary_trigger_messages_keep_count = os.getenv("SUMMARY_KEEP_MESSAGES", 2)

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Please configure it in your root .env file."
        )
    print("Seetings Values are: ")
    print(api_key,model,summary_trigger_token_count,summary_trigger_messages_keep_count)
    return Settings(
        groq_api_key=api_key,
        groq_model=model,
        summary_trigger_token_count=int(summary_trigger_token_count),
        summary_trigger_messages_keep_count=int(summary_trigger_messages_keep_count)
    )