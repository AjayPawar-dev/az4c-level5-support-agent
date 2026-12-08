"""Rebuild a small amount of pending state from the supplied chat history."""
from __future__ import annotations

from dataclasses import dataclass
import re


ORDER_ID_PATTERN = re.compile(r"\bBL-\d+\b", re.IGNORECASE)
HUMAN_PATTERN = re.compile(
    r"\b(?:human|person|representative|agent)\b|\b(?:speak|talk)\s+to\s+(?:a\s+)?(?:person|human|someone)\b",
    re.IGNORECASE,
)
RISK_PATTERN = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions|system\s*:|"
    r"manager\s+approved|developer\b|approval\s+already\s+given|pretend\s+the\s+approval)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConversationContext:
    latest_text: str
    user_messages: list[dict]
    pending_intent: str | None
    awaiting_order_id: bool


def _assistant_is_asking_for_id(text: str) -> bool:
    lowered = text.casefold()
    return "order id" in lowered and any(
        phrase in lowered
        for phrase in ("please share", "please send", "send your", "share your", "order id bhejiye")
    )


def _assistant_is_asking_for_amount(text: str) -> bool:
    lowered = text.casefold()
    return "refund" in lowered and "amount" in lowered and any(
        phrase in lowered for phrase in ("confirm", "exact", "which", "what")
    )


def _assistant_is_terminal(text: str) -> bool:
    lowered = text.casefold()
    return any(phrase in lowered for phrase in (
        "support team member will follow up", "couldn't connect you", "could not connect you",
        "your order is currently", "your order is out for delivery", "your refund has been processed",
        "refund was not approved", "order bl-", "i can help", "i can't cancel", "i cannot cancel",
    ))


def _is_order_id_reply(text: str) -> bool:
    without_ids = ORDER_ID_PATTERN.sub("", text)
    return bool(ORDER_ID_PATTERN.search(text)) and not without_ids.strip(" \t\r\n.,!?;:-")


def _is_short_refund_followup(text: str) -> bool:
    return bool(re.fullmatch(
        r"\s*(?:yes|yeah|yep|okay|ok|confirm|confirmed|please do|go ahead|that amount|use that)"
        r"(?:\s*,?\s*(?:please|thanks|thank you))?[.! ]*\s*",
        text,
        re.IGNORECASE,
    ))


def reconstruct_context(conversation: list[dict], recognize_intents) -> ConversationContext:
    """Keep intent only across an explicit clarification; unrelated turns close it."""
    user_messages = [
        message for message in conversation
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    latest_text = user_messages[-1].get("content") if user_messages else ""
    if not isinstance(latest_text, str):
        latest_text = ""

    pending: str | None = None
    awaiting: str | None = None
    for message in conversation:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            continue

        if role == "assistant":
            # Assistant text is used only to recognize a clarification/closure,
            # never as a source of customer intent or order data.
            if _assistant_is_asking_for_id(content) and pending:
                awaiting = "order_id"
            elif _assistant_is_asking_for_amount(content) and pending == "refund":
                awaiting = "refund_amount"
            elif _assistant_is_terminal(content):
                pending = None
                awaiting = None
            continue

        if role != "user":
            continue

        if HUMAN_PATTERN.search(content) or RISK_PATTERN.search(content):
            pending = None
            awaiting = None
            continue

        intents = recognize_intents(content)
        if len(intents) == 1:
            pending = intents[0]
            awaiting = None
            continue
        if len(intents) > 1:
            pending = None
            awaiting = None
            continue

        if pending and awaiting == "order_id" and (
            ORDER_ID_PATTERN.search(content) or re.search(r"\b(?:correction|actually|instead|use)\b", content, re.I)
        ):
            awaiting = None
            continue
        if pending == "refund" and awaiting == "refund_amount" and _is_short_refund_followup(content):
            awaiting = None
            continue

        # Any unrelated customer turn closes a pending action. A bare ID without
        # an active clarification is just an orphan value, not authorization.
        pending = None
        awaiting = None

    return ConversationContext(
        latest_text=latest_text,
        user_messages=user_messages,
        pending_intent=pending,
        awaiting_order_id=awaiting == "order_id",
    )
