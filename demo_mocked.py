"""Run a repeatable multi-turn demo with a mocked LLM and the local ToolBox."""
from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import llm
from support.agent import handle
from support.tools import ToolBox


def main() -> None:
    """Demonstrate clarification followed by validated local order tracking."""
    orders_path = Path("data/orders.json")
    if not orders_path.exists():
        print("Store data is missing. Generate it with data/generate.py first.")
        return

    orders = json.loads(orders_path.read_text(encoding="utf-8"))
    if not isinstance(orders, list) or not orders:
        print("The local order data is empty or invalid.")
        return
    order = orders[0]
    customer = order.get("customer_email")
    order_id = order.get("order_id")
    if not isinstance(customer, str) or not isinstance(order_id, str):
        print("The selected local order is missing required demo fields.")
        return

    # The demo intentionally fakes only the model. ToolBox still reads the
    # generated local store data; no network or real backend is used.
    os.environ["LLM_TOOL_CALLING"] = "true"
    os.environ["LLM_GENERATE_RESPONSES"] = "false"
    model_turns = iter([
        {"content": "Please share your Basket Lane order ID."},
        {
            "content": None,
            "tool_calls": [{
                "id": "demo-track-1",
                "type": "function",
                "function": {
                    "name": "track_delivery",
                    "arguments": json.dumps({"order_id": order_id}),
                },
            }],
        },
        {"content": "Your order status has been checked."},
    ])

    def fake_model_chat(messages: list[dict], **kwargs) -> dict:
        return next(model_turns)

    tools = ToolBox.from_data(customer)
    approve = tools.approver(False)
    conversation = [{"role": "user", "content": "Where is my order?"}]
    print("DEMO ONLY: mocked LLM + local ToolBox; not a live store connection.")
    print("Customer: Where is my order?")

    with patch.object(llm, "chat", side_effect=fake_model_chat):
        first = handle(conversation, tools, approve)
        print("Agent:", first["reply"])
        conversation.extend([
            {"role": "assistant", "content": first["reply"]},
            {"role": "user", "content": order_id},
        ])
        print("Customer:", order_id)
        second = handle(conversation, tools, approve)
        print("Agent:", second["reply"])

    print("Local tools called:")
    for call in tools.calls:
        print(f"  {call['tool']}({call['args']})")


if __name__ == "__main__":
    main()
