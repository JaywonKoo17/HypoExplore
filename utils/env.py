"""Environment loading helpers for the research ideas generator."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv


def load_environment(paths: Iterable[Path] | None = None) -> None:
    """Load .env files from provided paths and fall back to default discovery."""

    if paths:
        for path in paths:
            if path and path.exists():
                load_dotenv(dotenv_path=path, override=False)

    # Allow python-dotenv to locate additional files via default search.
    load_dotenv(override=False)


def ensure_api_key(provider: str = "openai") -> str:
    """Validate that the required API key is set for the given provider.

    Args:
        provider: ``"openai"`` (default) or ``"gemini"``.

    Returns:
        The API key string.

    Raises:
        SystemExit: If the required key is missing.
    """
    provider = provider.lower().strip()

    if provider == "gemini":
        env_vars = [
            "GOOGLE_API_KEY", "GOOGLE_API_KEY1", "GOOGLE_API_KEY2", "GOOGLE_API_KEY3",
            "GOOGLE_API_KEY4", "GOOGLE_API_KEY5", "GOOGLE_API_KEY6",
            "GOOGLE_API_KEY7", "GOOGLE_API_KEY8", "GOOGLE_API_KEY9", "GOOGLE_API_KEY10",
            "GOOGLE_API_KEY11", "GOOGLE_API_KEY12", "GOOGLE_API_KEY13",
            "GOOGLE_API_KEY14", "GOOGLE_API_KEY15", "GOOGLE_API_KEY16", "GOOGLE_API_KEY17",
            "GOOGLE_API_KEY18", "GOOGLE_API_KEY19", "GOOGLE_API_KEY20",
        ]
        for env_var in env_vars:
            api_key = os.getenv(env_var)
            if api_key:
                return api_key
        raise SystemExit(
            "No GOOGLE_API_KEY* environment variables are set. Provide at least one "
            "(GOOGLE_API_KEY or GOOGLE_API_KEY1–20) via the environment or a .env file "
            "before running this script."
        )
    else:
        env_var = "OPENAI_API_KEY"

    api_key = os.getenv(env_var)
    if not api_key:
        raise SystemExit(
            f"{env_var} environment variable is not set. Provide it via the "
            "environment or a .env file before running this script."
        )
    return api_key
