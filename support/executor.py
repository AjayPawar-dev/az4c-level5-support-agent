"""Execute model proposals only after validating arguments and Python policy."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from support.policy import as_decimal, lookup_owned_order


SAFE_STATUSES = {
    "placed", "shipped", "out_for_delivery", "delivered", "cancelled",
}


@dataclass(frozen=True)
class ExecutionResult:
    outcome: str
    observation: dict | None = None
    order: dict | None = None
    message: str | None = None


def execute_tool_proposal(
    proposal,
    *,
    order_id: str | None,
    conversation: list[dict],
    tools,
    approve,
    refund_authorized: bool,
    refund_amount: Decimal | None,
    refund_amount_error: str | None,
    verified_orders: dict[str, dict],
) -> ExecutionResult:
    """Run one allowlisted model proposal. Raw store results stay inside Python."""
    name = proposal.name
    arguments = proposal.arguments
    if name == "handoff_to_human":
        return ExecutionResult("handoff", message="The planner requested human support.")

    proposed_order_id = arguments.get("order_id")
    if order_id is None or proposed_order_id.strip().casefold() != order_id.casefold():
        return ExecutionResult("reject", message="The proposed order ID is not supported by customer context.")

    order = verified_orders.get(order_id)
    if order is None:
        order, error = lookup_owned_order(order_id, tools)
        if error or order is None:
            return ExecutionResult("reject", message=error or "Order ownership could not be verified.")
        verified_orders[order_id] = order

    if name == "lookup_order":
        return ExecutionResult("continue", _sanitized_order(order, order_id), order)

    if name == "track_delivery":
        try:
            result = tools.track_delivery(order_id)
        except Exception:
            return ExecutionResult("reject", message="Delivery tracking failed.")
        if not isinstance(result, dict) or result.get("error"):
            return ExecutionResult("reject", message="Delivery tracking did not return an order status.")
        returned_id = result.get("order_id")
        status = result.get("status")
        if not isinstance(returned_id, str) or returned_id.strip().casefold() != order_id.casefold():
            return ExecutionResult("reject", message="Delivery tracking returned a mismatched order.")
        if not isinstance(status, str) or status.strip().casefold() not in SAFE_STATUSES:
            return ExecutionResult("reject", message="Delivery tracking returned an unknown order status.")
        canonical_status = status.strip().casefold()
        observation = {"kind": "tracking", "order_id": order_id, "verified_status": canonical_status}
        return ExecutionResult("continue", observation, order)

    if name == "request_refund":
        if not refund_authorized:
            return ExecutionResult("reject", message="A clear customer refund request is required.")
        if refund_amount_error:
            return ExecutionResult("reject", message=refund_amount_error)
        from support import agent

        amount_paid = as_decimal(order.get("amount_paid"))
        expected_amount = refund_amount if refund_amount is not None else amount_paid
        proposed_amount = as_decimal(arguments.get("amount"))
        if expected_amount is None or proposed_amount is None or proposed_amount != expected_amount:
            return ExecutionResult("reject", message="The proposed refund amount does not match customer instructions.")
        reply, error, needs_handoff = agent._process_refund(
            order_id,
            order,
            conversation,
            tools,
            approve,
        )
        if needs_handoff:
            return ExecutionResult("reject", message=error or "The refund could not be processed safely.")
        if reply == "Your refund has been processed.":
            return ExecutionResult("done", {"kind": "refund", "status": "succeeded"}, order)
        if reply == "The refund was not approved, so no refund was issued.":
            return ExecutionResult("done", {"kind": "refund", "status": "not_approved"}, order)
        return ExecutionResult("reject", message="The refund outcome could not be verified.")

    return ExecutionResult("reject", message="The proposed tool is not supported.")


def _sanitized_order(order: dict, order_id: str) -> dict:
    """Expose only the minimal verified fields needed to answer order questions."""
    result = {"kind": "order", "order_id": order_id}
    status = order.get("status")
    if isinstance(status, str) and status.strip().casefold() in SAFE_STATUSES:
        result["verified_status"] = status.strip().casefold()
    amount = as_decimal(order.get("amount_paid"))
    if amount is not None and amount >= 0:
        result["verified_amount_paid"] = str(amount)
    return result


