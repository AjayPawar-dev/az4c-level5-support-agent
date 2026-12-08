"""Bounded LLM-led conversation loop with Python-controlled tool execution."""
from __future__ import annotations

import json

from support.config import max_tool_iterations
from support.executor import execute_tool_proposal
from support.planner import propose_tool_turn
from support.prompts import SYSTEM_INSTRUCTIONS
from support.schemas import ToolProposal, parse_model_turn
from support.responses import accept_tool_agent_response
from support.conversation import _assistant_is_terminal, reconstruct_context


def handle_with_tools(conversation: list[dict], tools, approve, planner=propose_tool_turn) -> dict | None:
    """Run model decisions and sanitized observations; return None only if unavailable."""
    from support import agent

    context = reconstruct_context(conversation, agent._recognized_intents)
    latest_text = context.latest_text.strip()
    if not latest_text:
        return agent._handoff(tools, "No usable customer message was provided.", conversation)
    if agent._is_angry_or_suspicious(latest_text):
        return agent._handoff(tools, "The request requires human review.", conversation)
    if agent.HUMAN_REQUEST_PATTERN.search(latest_text):
        return agent._handoff(tools, "The customer requested a human representative.", conversation)

    active_conversation = _after_last_completed_turn(conversation)
    active_context = reconstruct_context(active_conversation, agent._recognized_intents)
    order_id, order_error = agent._extract_order_id(active_conversation)
    # A new request can reuse an ID supplied in its active turn history, but an
    # ID from before a completed action or handoff is outside this active slice.
    if active_context.pending_intent is None and agent._is_order_id_only(latest_text):
        return agent._customer_reply("What would you like me to check about that order?", conversation)

    refund_authorized = _has_refund_authorization(agent, active_context)
    refund_amount = None
    refund_amount_error = None
    if order_id and not order_error and refund_authorized:
        refund_amount, refund_amount_error = agent._refund_amount_for_context(
            active_conversation,
            order_id,
        )

    messages = _build_messages(active_conversation)
    verified_orders: dict[str, dict] = {}
    verified_facts: list[dict] = []
    executed_calls: set[tuple[str, str]] = set()

    for iteration in range(max_tool_iterations()):
        try:
            raw_turn = planner(messages)
        except Exception:
            if iteration == 0:
                # The existing deterministic implementation remains the
                # unavailable-model fallback for local tests and installations.
                return None
            return agent._handoff(tools, "The model became unavailable during a tool interaction.", conversation)

        model_turn = parse_model_turn(raw_turn)
        if model_turn.malformed:
            # A malformed tool call must not turn a simple missing-ID
            # clarification into a handoff. No tool can run until the
            # customer supplies the ID.
            if order_id is None and active_context.pending_intent in {"tracking", "details", "refund"}:
                return agent._customer_reply(
                    _missing_id_reply(agent, latest_text, active_context),
                    conversation,
                )
            return agent._handoff(tools, "The model returned an invalid action proposal.", conversation)
        if model_turn.proposal is None:
            fact_kinds = {fact.get("kind") for fact in verified_facts}
            if order_id and active_context.pending_intent == "tracking" and "tracking" not in fact_kinds:
                # Some models first look up an order, then try to answer from
                # the lookup alone. Finish the already-identified tracking
                # request through the same validated executor before replying.
                if "order" in fact_kinds and order_id in verified_orders:
                    follow_up = ToolProposal(
                        "python-tracking-follow-up",
                        "track_delivery",
                        {"order_id": order_id},
                    )
                    tracking = execute_tool_proposal(
                        follow_up,
                        order_id=order_id,
                        conversation=active_conversation,
                        tools=tools,
                        approve=approve,
                        refund_authorized=refund_authorized,
                        refund_amount=refund_amount,
                        refund_amount_error=refund_amount_error,
                        verified_orders=verified_orders,
                    )
                    if tracking.outcome == "continue" and tracking.observation:
                        verified_facts.append(tracking.observation)
                        reply = _fallback_reply(
                            agent,
                            latest_text,
                            active_context,
                            order_id,
                            verified_facts,
                            verified_orders,
                            active_conversation,
                            tools,
                        )
                        return agent._customer_reply(reply, conversation)
                    return agent._handoff(
                        tools,
                        tracking.message or "Delivery status could not be verified safely.",
                        conversation,
                    )
                if not _is_question(model_turn.content):
                    return agent._handoff(tools, "Delivery status was not verified by the tracking tool.", conversation)
            if order_id and active_context.pending_intent == "details" and "order" not in fact_kinds:
                if not _is_question(model_turn.content):
                    return agent._handoff(tools, "Order details were not verified by the lookup tool.", conversation)
            fallback = _fallback_reply(
                agent,
                latest_text,
                active_context,
                order_id,
                verified_facts,
                verified_orders,
                active_conversation,
                tools,
            )
            draft = model_turn.content
            if not verified_facts and _has_order_request(agent, latest_text) and not _is_question(draft):
                draft = None
            response = accept_tool_agent_response(draft, fallback, verified_facts)
            return agent._customer_reply(response, conversation) if response == fallback else {"reply": response}

        proposal = model_turn.proposal
        if proposal.name == "handoff_to_human":
            return agent._handoff(tools, "The model recommends a human support review.", conversation)
        if order_id is None and order_error and "did not provide" not in order_error:
            return agent._handoff(tools, order_error, conversation)
        if order_id is None:
            return agent._customer_reply(_missing_id_reply(agent, latest_text, active_context), conversation)

        fingerprint = (proposal.name, json.dumps(proposal.arguments, sort_keys=True))
        if fingerprint in executed_calls:
            return agent._handoff(tools, "The model repeated the same tool proposal.", conversation)
        executed_calls.add(fingerprint)

        execution = execute_tool_proposal(
            proposal,
            order_id=order_id,
            conversation=active_conversation,
            tools=tools,
            approve=approve,
            refund_authorized=refund_authorized,
            refund_amount=refund_amount,
            refund_amount_error=refund_amount_error,
            verified_orders=verified_orders,
        )
        if execution.outcome == "reject":
            return agent._handoff(tools, execution.message or "The action could not be validated safely.", conversation)
        if execution.outcome == "handoff":
            return agent._handoff(tools, execution.message or "Human support was requested.", conversation)

        observation = execution.observation or {"kind": "action", "status": execution.outcome}
        verified_facts.append(observation)
        messages.append(_assistant_tool_call_message(proposal))
        messages.append({
            "role": "tool",
            "tool_call_id": proposal.call_id,
            "name": proposal.name,
            "content": json.dumps(observation, ensure_ascii=False),
        })

        if execution.outcome == "done":
            # Approval rejection and confirmed refund completion are terminal
            # Python outcomes. Ask the LLM for wording once, never another action.
            try:
                final_turn = parse_model_turn(planner(messages))
            except Exception:
                final_turn = None
            if final_turn and not final_turn.malformed and final_turn.proposal is None:
                fallback = _fallback_reply(
                    agent,
                    latest_text,
                    active_context,
                    order_id,
                    verified_facts,
                    verified_orders,
                    active_conversation,
                    tools,
                )
                response = accept_tool_agent_response(final_turn.content, fallback, verified_facts)
                return agent._customer_reply(response, conversation) if response == fallback else {"reply": response}
            return agent._customer_reply(
                _fallback_reply(
                    agent,
                    latest_text,
                    active_context,
                    order_id,
                    verified_facts,
                    verified_orders,
                    active_conversation,
                    tools,
                ),
                conversation,
            )

    return agent._handoff(tools, "The request required too many tool steps to complete safely.", conversation)


def _after_last_completed_turn(conversation: list[dict]) -> list[dict]:
    last_terminal_index = -1
    for index, message in enumerate(conversation):
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and isinstance(message.get("content"), str)
            and _assistant_is_terminal(message["content"])
        ):
            last_terminal_index = index
    active = []
    for message in conversation[last_terminal_index + 1:]:
        if not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}:
            continue
        if isinstance(message.get("content"), str):
            active.append({"role": message["role"], "content": message["content"]})
    return active


def _build_messages(conversation: list[dict]) -> list[dict]:
    relevant = []
    for message in conversation:
        if message.get("role") not in {"user", "assistant"}:
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            relevant.append({"role": message["role"], "content": content.strip()[-1200:]})
    return [{"role": "system", "content": SYSTEM_INSTRUCTIONS}, *relevant[-12:]]


def _assistant_tool_call_message(proposal) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [{
            "id": proposal.call_id,
            "type": "function",
            "function": {
                "name": proposal.name,
                "arguments": json.dumps(proposal.arguments, ensure_ascii=False),
            },
        }],
    }


def _has_refund_authorization(agent_module, context) -> bool:
    if context.pending_intent == "refund":
        return True
    for message in context.user_messages:
        text = message.get("content")
        if not isinstance(text, str):
            continue
        if (
            agent_module.REFUND_REQUEST_PATTERN.search(text)
            or agent_module.MODEL_REFUND_REQUEST_PATTERN.search(text)
        ) and not agent_module.REFUND_INFORMATION_PATTERN.search(text):
            return True
    return False


def _missing_id_reply(agent_module, text: str, context) -> str:
    if context.pending_intent == "refund" or agent_module.REFUND_REQUEST_PATTERN.search(text):
        return "Please share the order ID for the refund request."
    return "Please share your Basket Lane order ID so I can check the right order."


def _fallback_reply(agent_module, text, context, order_id, facts, verified_orders, conversation, tools) -> str:
    for fact in reversed(facts):
        if fact.get("kind") == "refund":
            if fact.get("status") == "succeeded":
                return "Your refund has been processed."
            if fact.get("status") == "not_approved":
                return "The refund was not approved, so no refund was issued."
        if fact.get("kind") == "tracking":
            safe = agent_module.TRACKING_STATUS_REPLIES.get(fact.get("verified_status"))
            if safe:
                return f"Your order is {safe}."
        if fact.get("kind") == "order":
            order = verified_orders.get(order_id) if order_id else None
            if order:
                if context.pending_intent == "refund":
                    amount, amount_error = agent_module._refund_amount_for_context(conversation, order_id)
                    if amount_error and "conflicting refund amounts" in amount_error:
                        return "I found more than one possible refund amount. Please confirm exactly one amount."
                    return "I found your order. Please tell me the exact refund amount you want considered."
                details = agent_module._order_details_reply(order_id, order)
                if details:
                    return details

    self_service = agent_module._self_service_reply(text, tools)
    if self_service:
        return self_service
    if not order_id and (
        agent_module._recognized_intents(text)
        or context.pending_intent
    ):
        return _missing_id_reply(agent_module, text, context)
    return "I can help with order details, delivery tracking, and refund questions. What would you like help with?"


def _has_order_request(agent_module, text: str) -> bool:
    return bool(
        agent_module._recognized_intents(text)
        or agent_module.REFUND_MENTION_PATTERN.search(text)
    )


def _is_question(text: str | None) -> bool:
    return isinstance(text, str) and text.rstrip().endswith("?")
