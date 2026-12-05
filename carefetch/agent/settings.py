"""Read the Gemini settings (API key and model ID) without ever printing the key.

Where the key comes from, in this order:
    1. the GEMINI_API_KEY environment variable;
    2. a line GEMINI_API_KEY=... in the .env file at the repo root.

.env is listed in .gitignore, so the key is never committed.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DOT_ENV_PATH = REPO_ROOT / ".env"

# Default model. Google's model list changes often, so it can be overridden
# with GEMINI_MODEL in .env without touching code. Checked against Google's
# Gemini API changelog on 2026-12-05, which recommends gemini-3.8-flash for new projects.
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


class MissingApiKeyError(RuntimeError):
    """Raised when no Gemini API key is configured."""


@dataclass(frozen=True)
class GeminiSettings:
    model_id: str
    # repr=False keeps the key out of logs and error messages.
    api_key: str = field(repr=False)


def read_dot_env(dot_env_path: Path = DOT_ENV_PATH) -> dict[str, str]:
    """Read simple KEY=value lines from a .env file. Missing file gives an empty dict."""
    values: dict[str, str] = {}
    if not dot_env_path.exists():
        return values
    for line in dot_env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_gemini_settings(dot_env_path: Path = DOT_ENV_PATH) -> GeminiSettings:
    """Return the model ID and API key, or explain clearly how to set them up."""
    file_values = read_dot_env(dot_env_path)
    api_key = os.environ.get("GEMINI_API_KEY") or file_values.get("GEMINI_API_KEY", "")
    model_id = os.environ.get("GEMINI_MODEL") or file_values.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    if not api_key:
        raise MissingApiKeyError(
            "No Gemini API key found. Create a file called .env in the repo root with the line "
            "GEMINI_API_KEY=your-key (the file is git-ignored)."
        )
    return GeminiSettings(model_id=model_id, api_key=api_key)
