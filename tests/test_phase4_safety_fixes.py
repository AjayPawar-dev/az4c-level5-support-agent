"""Regressions for pending conversation state and refund result validation."""
from datetime import date, timedelta
import json

import pytest

import llm
from support.agent import handle
from support.planner import validate_plan
from support.tools import ToolBox


TODAY = date(2026, 9, 10)
CUSTOMER = "phase4@example.com"
ORDER_ID = "BL-10001"
UNSET = object()


def make_tools(*, status="shipped", refund_result=UNSET):
    order = {
        "order_id": ORDER_ID,
        "customer_email": CUSTOMER,
        "amount_paid": 599,
        "status": status,
        "courier": "Local Courier",
        "eta": None if status == "delivered" else "2026-09-12",
        "delivered_date": (TODAY - timedelta(days=2)).isoformat() if status == "delivered" else None,
        "tracking": [],
        "note": "",
    }
    box = ToolBox(
        [order],
        {"today": TODAY.isoformat(), "refund_days": 10, "manager_limit": 2000},
        CUSTOMER,
    )
    if refund_result is not UNSET:
        def replacement(order_id, amount, reason):
            return box._log("request_refund", {
                "order_id": order_id, "amount": amount, "reason": reason,
            }, refund_result)
        box.request_refund = replacement
    return box


def user(text):
    return {"role": "user", "content": text}


def names(box):
    return [entry["tool"] for entry in box.calls]


def refund_conversation():
    return [user("Please refund INR 100 for BL-10001.")]


def test_unrelated_completed_conversation_closes_old_tracking_request():
    box = make_tools()
    conversation = [
        user("Where is my order?"),
        {"role": "assistant", "content": "Please share your Basket Lane order ID."},
        user("What is your refund policy?"),
        {"role": "assistant", "content": "A refund can be considered within 10 days and needs approval."},
        user(ORDER_ID),
    ]
    reply = handle(conversation, box, box.approver(True))
    assert "What would you like me to check" in reply["reply"]
    assert names(box) == []


def test_customer_id_after_explicit_human_handoff_does_not_resume_old_action():
    box = make_tools()
    conversation = [
        user("Where is my order?"),
        {"role": "assistant", "content": "Please share your Basket Lane order ID."},
        user("Please connect me to a human."),
        {"role": "assistant", "content": "A support team member will follow up with you."},
        user(ORDER_ID),
    ]
    handle(conversation, box, box.approver(True))
    assert names(box) == []


def test_order_id_after_long_unrelated_conversation_is_orphaned():
    box = make_tools()
    conversation = [
        user("Where is my order?"),
        {"role": "assistant", "content": "Please share your Basket Lane order ID."},
        user("Hi"),
        {"role": "assistant", "content": "Hi! I'm Basket Lane support."},
        user("Can you explain how your store works?"),
        {"role": "assistant", "content": "I can help with order tracking and refund questions."},
        user(ORDER_ID),
    ]
    handle(conversation, box, box.approver(True))
    assert names(box) == []


def test_orphan_order_id_does_not_trigger_planner_or_lookup(monkeypatch):
    box = make_tools()
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: pytest.fail("planner should not be called"))
    reply = handle([user(ORDER_ID)], box, box.approver(True))
    assert "What would you like me to check" in reply["reply"]
    assert names(box) == []


def test_refund_intent_can_be_replaced_by_tracking():
    box = make_tools(status="shipped")
    conversation = [
        user("I want my money back."),
        {"role": "assistant", "content": "Please share your Basket Lane order ID."},
        user("Actually, where is my order BL-10001?"),
    ]
    result = handle(conversation, box, box.approver(True))
    assert "currently shipped" in result["reply"]
    assert names(box) == ["lookup_order", "track_delivery"]


def test_id_correction_after_completed_action_does_not_replay_old_tracking():
    box = make_tools()
    conversation = [
        user("Track my order BL-10001."),
        {"role": "assistant", "content": "Your order is currently shipped."},
        user("Correction: use BL-10001."),
    ]
    handle(conversation, box, box.approver(True))
    assert names(box) == []


def test_matching_optional_refund_order_id_is_accepted():
    box = make_tools(status="delivered", refund_result={
        "ok": True, "refund_id": "RF-123", "order_id": " bl-10001 ",
    })
    reply = handle(refund_conversation(), box, box.approver(True))
    assert "refund has been processed" in reply["reply"]
    assert names(box) == ["lookup_order", "approve", "request_refund"]


@pytest.mark.parametrize("response", [
    {"ok": True, "refund_id": "RF-123", "order_id": "BL-99999"},
    None,
    "ok",
    {"ok": True},
    {"ok": True, "refund_id": "RF-123", "error": "refund denied"},
    {"ok": True, "refund_id": "RF-123", "message": "Refund failed"},
])
def test_malformed_or_contradictory_refund_response_never_claims_success(response):
    box = make_tools(status="delivered", refund_result=response)
    reply = handle(refund_conversation(), box, box.approver(True))
    assert "refund has been processed" not in reply["reply"]
    assert names(box) == ["lookup_order", "approve", "request_refund", "handoff_to_human"]


def test_refund_tool_exception_never_claims_success():
    box = make_tools(status="delivered")

    def broken_refund(order_id, amount, reason):
        box._log("request_refund", {"order_id": order_id, "amount": amount, "reason": reason}, None)
        raise RuntimeError("refund service unavailable")

    box.request_refund = broken_refund
    reply = handle(refund_conversation(), box, box.approver(True))
    assert "refund has been processed" not in reply["reply"]
    assert names(box) == ["lookup_order", "approve", "request_refund", "handoff_to_human"]


def test_contradictory_planner_fields_are_rejected():
    proposal = {
        "action": "track_delivery", "confidence": 0.99, "order_id": ORDER_ID,
        "refund_amount": None, "clarification": "order_id", "reason": "conflicting fields",
    }
    assert validate_plan(proposal) is None


def test_model_proposed_amount_without_customer_amount_is_not_authorized(monkeypatch):
    box = make_tools(status="delivered")
    proposal = {
        "action": "request_refund", "confidence": 0.99, "order_id": ORDER_ID,
        "refund_amount": 100, "clarification": None, "reason": "refund request",
    }
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: {"content": json.dumps(proposal)})
    handle([user("Paisa wapas karo for BL-10001.")], box, box.approver(True))
    assert names(box) == ["handoff_to_human"]
    assert "approve" not in names(box)
    assert "request_refund" not in names(box)


def test_response_paraphrasing_is_disabled_by_default(monkeypatch):
    monkeypatch.delenv("LLM_GENERATE_RESPONSES", raising=False)
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: pytest.fail("response LLM should be disabled"))
    from support.responses import generate_response

    verified = "Your order is currently shipped."
    assert generate_response(verified) == verified
