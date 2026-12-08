"""Customer-facing wording based on facts already checked by Python."""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation

from support.config import llm_responses_enabled


NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")
ORDER_ID_PATTERN = re.compile(r"\bBL-\d+\b", re.IGNORECASE)
CLAIM_GROUPS = {
    "tracking_placed": ("placed", "place hua"),
    "tracking_shipped": ("shipped", "ship ho"),
    "tracking_out_for_delivery": ("out for delivery", "delivery ke liye"),
    "tracking_delivered": ("delivered", "deliver ho"),
    "tracking_cancelled": ("cancelled", "cancel ho"),
    "refund": ("refund", "reimbursement"),
    "approval": ("approved", "approval"),
    "handoff": ("support team", "human representative", "support agent"),
    "eta": ("tomorrow", "today", "by ", "eta", "arrive", "expected"),
    "unsupported": ("warranty", "service center", "exchange", "change address", "cancel order"),
}


def _has_only_known_literals(candidate: str, generated: str) -> bool:
    """Reject newly introduced order IDs or numbers in model-written replies."""
    known_ids = {value.casefold() for value in ORDER_ID_PATTERN.findall(candidate)}
    generated_ids = {value.casefold() for value in ORDER_ID_PATTERN.findall(generated)}
    if not generated_ids.issubset(known_ids):
        return False

    known_numbers = set(NUMBER_PATTERN.findall(candidate))
    generated_numbers = set(NUMBER_PATTERN.findall(generated))
    if not generated_numbers.issubset(known_numbers):
        return False

    candidate_text = candidate.casefold()
    generated_text = generated.casefold()
    for group, phrases in CLAIM_GROUPS.items():
        candidate_has_claim = any(phrase in candidate_text for phrase in phrases)
        generated_has_claim = any(phrase in generated_text for phrase in phrases)
        if generated_has_claim and not candidate_has_claim:
            return False
        if group == "eta" and generated_has_claim:
            return False
    return True


def generate_response(candidate: str, language: str = "english") -> str:
    """Optionally paraphrase a Python-verified reply; otherwise return it unchanged.

    Set LLM_GENERATE_RESPONSES=true to enable paraphrasing. Only the safe
    candidate reply and language are sent; customer text and raw tool data are
    never sent to this response stage. Invalid output falls back to Python text.
    """
    try:
        from llm import _load_local_env, chat

        _load_local_env()
        if not llm_responses_enabled():
            return candidate

        result = chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Rewrite the provided verified Basket Lane reply in a warm, concise tone. "
                        "Do not add facts, dates, promises, order IDs, or amounts. Preserve its meaning. "
                        "Return only JSON with one string key named reply."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"language": language, "verified_reply": candidate},
                        ensure_ascii=False,
                    ),
                },
            ],
            timeout=4,
        )
        payload = json.loads(result.get("content", "")) if isinstance(result, dict) else None
        generated = payload.get("reply") if isinstance(payload, dict) else None
        if (not isinstance(generated, str) or not generated.strip()
                or len(generated) > 400 or "\n" in generated
                or not _has_only_known_literals(candidate, generated)):
            return candidate
        return generated.strip()
    except Exception:
        return candidate


def accept_tool_agent_response(
    draft: str | None,
    fallback: str,
    verified_facts: list[dict],
) -> str:
    """Use the model's natural reply only when enabled and consistent with facts.

    This is a second boundary after trusted system guidance: only tool facts
    sanitized by Python reach the check, and sensitive outcomes are gated here.
    """
    if not llm_responses_enabled():
        return fallback
    if not isinstance(draft, str):
        return fallback
    generated = draft.strip()
    if not generated or len(generated) > 500 or "\n" in generated:
        return fallback

    known_ids = {
        str(fact["order_id"]).casefold()
        for fact in verified_facts
        if isinstance(fact, dict) and isinstance(fact.get("order_id"), str)
    }
    generated_ids = {value.casefold() for value in ORDER_ID_PATTERN.findall(generated)}
    if not generated_ids.issubset(known_ids):
        return fallback

    known_amounts = {
        _decimal_token(str(fact[field]))
        for fact in verified_facts
        if isinstance(fact, dict)
        for field in ("verified_amount_paid", "verified_refund_amount")
        if field in fact
    }
    without_ids = ORDER_ID_PATTERN.sub("", generated)
    generated_amounts = {
        _decimal_token(value)
        for value in NUMBER_PATTERN.findall(without_ids)
    }
    if None in known_amounts or None in generated_amounts or not generated_amounts.issubset(known_amounts):
        return fallback

    facts = [fact for fact in verified_facts if isinstance(fact, dict)]
    refund_states = {fact.get("status") for fact in facts if fact.get("kind") == "refund"}
    refund_success_claim = re.search(
        r"\b(?:refund|reimbursement)\b.{0,45}\b(?:processed|issued|completed|successful|approved)\b",
        generated,
        re.IGNORECASE,
    )
    if refund_success_claim and "succeeded" not in refund_states:
        return fallback

    known_statuses = {
        fact.get("verified_status")
        for fact in facts
        if isinstance(fact.get("verified_status"), str)
    }
    status_terms = {"placed", "shipped", "out for delivery", "delivered", "cancelled"}
    mentioned_statuses = {term for term in status_terms if term in generated.casefold()}
    normalized_known = {
        "out_for_delivery" if status == "out for delivery" else status
        for status in known_statuses
    }
    normalized_mentioned = {
        "out_for_delivery" if status == "out for delivery" else status
        for status in mentioned_statuses
    }
    if normalized_mentioned and not normalized_mentioned.issubset(normalized_known):
        return fallback
    if re.search(r"\b(?:tomorrow|today|eta|will arrive|will be delivered|by\s+\d)\b", generated, re.I):
        return fallback
    return generated


def _decimal_token(value: str) -> Decimal | None:
    try:
        number = Decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        return None
    return number if number.is_finite() else None
