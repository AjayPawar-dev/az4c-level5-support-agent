"""Runtime validation for untrusted model tool-call proposals."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re


ORDER_ID_PATTERN = re.compile(r"BL-\d+", re.IGNORECASE)
ALLOWED_TOOLS = {
    "lookup_order",
    "track_delivery",
    "request_refund",
    "handoff_to_human",
}


@dataclass(frozen=True)
class ToolProposal:
    call_id: str
    name: str
    arguments: dict


@dataclass(frozen=True)
class ModelTurn:
    proposal: ToolProposal | None
    content: str | None
    malformed: bool = False


def parse_model_turn(message: object) -> ModelTurn:
    """Validate one OpenAI-compatible assistant response and at most one tool call."""
    if not isinstance(message, dict):
        return ModelTurn(None, None, malformed=True)
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        return ModelTurn(None, None, malformed=True)
    confidence = message.get("confidence")
    if confidence is not None and (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or confidence < 0.8
        or confidence > 1
    ):
        return ModelTurn(None, None, malformed=True)
    raw_calls = message.get("tool_calls", [])
    if not isinstance(raw_calls, list):
        return ModelTurn(None, None, malformed=True)
    if len(raw_calls) > 1:
        return ModelTurn(None, None, malformed=True)
    if not raw_calls:
        clean_content = content.strip() if isinstance(content, str) else ""
        if not clean_content:
            return ModelTurn(None, None, malformed=True)
        return ModelTurn(None, clean_content)

    raw_call = raw_calls[0]
    if not isinstance(raw_call, dict):
        return ModelTurn(None, None, malformed=True)
    call_id = raw_call.get("id")
    function = raw_call.get("function")
    if not isinstance(call_id, str) or not call_id.strip() or not isinstance(function, dict):
        return ModelTurn(None, None, malformed=True)
    name = function.get("name")
    raw_arguments = function.get("arguments")
    if not isinstance(name, str) or name not in ALLOWED_TOOLS or not isinstance(raw_arguments, str):
        return ModelTurn(None, None, malformed=True)
    try:
        arguments = json.loads(raw_arguments, object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, TypeError, ValueError):
        return ModelTurn(None, None, malformed=True)
    if not isinstance(arguments, dict) or not _valid_arguments(name, arguments):
        return ModelTurn(None, None, malformed=True)
    return ModelTurn(ToolProposal(call_id.strip(), name, arguments), None)


def _valid_arguments(name: str, arguments: dict) -> bool:
    expected_fields = {
        "lookup_order": {"order_id"},
        "track_delivery": {"order_id"},
        "request_refund": {"order_id", "amount", "reason"},
        "handoff_to_human": {"reason"},
    }[name]
    if set(arguments) != expected_fields:
        return False

    if name in {"lookup_order", "track_delivery", "request_refund"}:
        order_id = arguments.get("order_id")
        if not isinstance(order_id, str) or not ORDER_ID_PATTERN.fullmatch(order_id.strip()):
            return False

    if name == "request_refund":
        amount = arguments.get("amount")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            return False
        if not math.isfinite(amount) or amount <= 0:
            return False
        reason = arguments.get("reason")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 250:
            return False

    if name == "handoff_to_human":
        reason = arguments.get("reason")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 250:
            return False
    return True


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result
