"""Small environment-backed settings for the support agent."""
from __future__ import annotations

import os

from llm import _load_local_env


DEFAULT_LLM_TIMEOUT = 8
DEFAULT_MAX_TOOL_ITERATIONS = 4


def llm_tool_calling_enabled() -> bool:
    """Enable model-led planning when configured, with an explicit off switch."""
    _load_local_env()
    configured = os.environ.get("LLM_TOOL_CALLING")
    if configured is not None:
        return configured.strip().casefold() in {"true", "1", "yes", "on"}
    return bool(os.environ.get("LLM_MODEL", "").strip())


def llm_responses_enabled() -> bool:
    _load_local_env()
    return os.environ.get("LLM_GENERATE_RESPONSES", "false").strip().casefold() == "true"


def llm_timeout() -> int:
    _load_local_env()
    return _bounded_int("LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT, minimum=1, maximum=30)


def max_tool_iterations() -> int:
    _load_local_env()
    return _bounded_int(
        "LLM_MAX_TOOL_ITERATIONS",
        DEFAULT_MAX_TOOL_ITERATIONS,
        minimum=1,
        maximum=8,
    )


def _bounded_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return min(maximum, max(minimum, value))
