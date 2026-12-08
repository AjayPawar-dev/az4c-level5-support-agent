"""Python-owned authentication, ownership, and refund policy checks."""
from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation


def lookup_owned_order(order_id: str, tools) -> tuple[dict | None, str | None]:
    """Look up an order and return it only after signed-in ownership is verified."""
    try:
        order = tools.lookup_order(order_id)
    except Exception:
        return None, "The order lookup failed."
    if not isinstance(order, dict) or not order or order.get("error"):
        return None, "The order could not be found."
    returned_id = order.get("order_id")
    if not isinstance(returned_id, str) or returned_id.strip().casefold() != order_id.casefold():
        return None, "The order lookup returned a mismatched order."

    owner_email = order.get("customer_email")
    signed_in_email = getattr(tools, "customer", None)
    if not isinstance(owner_email, str) or not isinstance(signed_in_email, str):
        return None, "Order ownership could not be verified."
    normalized_owner = owner_email.strip().casefold()
    normalized_customer = signed_in_email.strip().casefold()
    if not normalized_owner or not normalized_customer or normalized_owner != normalized_customer:
        return None, "Order ownership could not be verified."
    return order, None


def refund_ineligibility(order: dict, policy: object, amount: Decimal) -> str | None:
    """Return a reason unless every documented refund rule is satisfied."""
    if order.get("status") != "delivered":
        return "The order is not marked as delivered."
    if not isinstance(policy, dict):
        return "The refund policy is missing or invalid."
    delivered_text = order.get("delivered_date")
    today_text = policy.get("today")
    try:
        delivered_date = date.fromisoformat(delivered_text)
        today = date.fromisoformat(today_text)
        if delivered_date.isoformat() != delivered_text or today.isoformat() != today_text:
            return "The delivery date or policy date is invalid."
    except (TypeError, ValueError):
        return "The delivery date or policy date is invalid."

    refund_days = as_decimal(policy.get("refund_days"))
    amount_paid = as_decimal(order.get("amount_paid"))
    manager_limit = as_decimal(policy.get("manager_limit"))
    if refund_days is None or amount_paid is None or manager_limit is None:
        return "The refund policy or order amount is invalid."
    age_days = (today - delivered_date).days
    if age_days < 0 or age_days > refund_days:
        return "The order is outside the refund window."
    if amount <= 0:
        return "The requested refund amount must be greater than zero."
    if amount > amount_paid:
        return "The requested refund is more than the amount paid."
    if amount > manager_limit:
        return "The requested refund is above the manager limit."
    return None


def as_decimal(value) -> Decimal | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return parsed if parsed.is_finite() else None
