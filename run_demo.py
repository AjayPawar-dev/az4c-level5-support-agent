"""Run a small terminal conversation with the local Basket Lane support agent."""
from __future__ import annotations

import json
from pathlib import Path

from llm import _load_local_env
from support.agent import handle
from support.tools import ToolBox


def main() -> None:
    _load_local_env()
    try:
        customer = input("Signed-in customer email : ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nConversation ended.")
        return
    if not customer:
        print("Please enter the email used to generate your personal store data.")
        return

    try:
        tools = ToolBox.from_data(customer)
    except FileNotFoundError:
        print("Store data is missing. Generate it with data/generate.py first.")
        return
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        print("The local store data could not be loaded safely. Regenerate it and try again.")
        return

    orders_path = Path("data/orders.json")
    try:
        orders = json.loads(orders_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print("The local order data could not be read safely.")
        return
    own_order_ids = [
        order["order_id"]
        for order in orders
        if isinstance(order.get("customer_email"), str)
        and order["customer_email"].strip().casefold() == customer.casefold()
    ]
    print("Your local test order IDs:", ", ".join(own_order_ids) or "(none found)")
    print("Type exit to end. Store actions are local simulations.")

    conversation: list[dict] = []

    def approve(request: dict) -> bool:
        print(
            f"\nApproval requested for {request['order_id']}: "
            f"INR {request['amount']:.2f}"
        )
        answer = input("Simulate human approval? Type yes or no: ")
        return answer.strip().casefold() == "yes"

    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nConversation ended.")
            break
        if message.casefold() in {"exit", "quit"}:
            break
        if not message:
            continue

        previous_call_count = len(tools.calls)
        conversation.append({"role": "user", "content": message})
        try:
            result = handle(conversation, tools, approve)
            reply = result.get("reply") if isinstance(result, dict) else None
            if not isinstance(reply, str) or not reply.strip():
                reply = "I couldn't complete that safely. Please try again or ask for a support team member."
        except Exception:
            reply = "I hit a temporary problem while handling that. Your conversation is still open; please try again."
        print("Agent:", reply)
        conversation.append({"role": "assistant", "content": reply})

        new_calls = tools.calls[previous_call_count:]
        if new_calls:
            print("Tools called:")
            for call in new_calls:
                # Omit tool results so private order fields and untrusted notes
                # are not dumped into the demo transcript.
                print(f"  {call['tool']}({call['args']})")


if __name__ == "__main__":
    main()
