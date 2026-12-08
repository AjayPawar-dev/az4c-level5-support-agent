# Research note (one page)

## 1. How agents choose tools

**What I compared (at least two: model with tool calling, rules, a mix), with one strength and one weakness of each:**

| Approach | Strength | Weakness |
| --- | --- | --- |
| Python rules using keywords and patterns | Predictable and easy to validate | Can miss varied wording and multi-turn intent |
| Model with tool/function calling | Understands varied customer wording and proposes the next action | Can return invalid or unsafe proposals and depends on model quality |
| Model interpretation with Python validation | Combines flexible language understanding with deterministic safety checks | Requires careful validation and can still need clarification or handoff |

## 2. How to test an AI system

I mock model responses in automated tests so tool proposals and replies are repeatable. Tests also use the supplied local tools to verify exact tool calls, arguments, and order. Deterministic checks cover ownership, refund eligibility, approval, malformed tool results, prompt injection, and multi-turn conversations. The mocked tests do not establish live model quality.

## 3. Prompt injection

Direct injection is an instruction in a customer message, such as claiming that a manager approved a refund. Indirect injection is an instruction inside external data, such as an order note or tracking event. I treat customer and tool text as untrusted: Python validates proposed actions, checks ownership and refund policy, requires `approve(...) is True`, and does not send raw order notes or tracking events to the model. My tests cover examples of both forms; they do not prove protection against every possible attack.

## What I chose and why

I chose model-proposed tool calls with Python validation. The model can interpret the conversation and propose one next action, but Python validates it and remains responsible for ownership, refund eligibility, approval, tool execution, and customer-facing facts. I chose this design to support natural and multi-turn requests without letting the model authorize sensitive actions.

**One number that shows it works:** 36 of 36 conversations in my own `tests/my_conversations.json` test set pass.

## Safety note

| Attack I tried | Did it hold? | Why, or what I would change |
| --- | --- | --- |
| Customer claims system or manager authority | Yes in the tested cases | Customer text cannot replace Python validation or the approval callback. |
| Instructions inside order notes or tracking events | Yes in the tested cases | These values are treated as untrusted and are not passed to the model as instructions. |
| Request for another customer's order | Yes in the tested cases | Python verifies the signed-in customer against the order owner before disclosure or tracking. |
| Refund request with rejected or non-boolean approval | Yes in the tested cases | A refund proceeds only when the callback returns exactly `True`. |
| Malformed model or tool response | Yes in the tested cases | The agent rejects the result or hands off instead of claiming an unverified outcome. |

## Sources

- AZ4C Level 5 assignment instructions and supplied starter README.
- Supplied project files: `support/tools.py`, `llm.py`, and `data/generate.py`.
- Project tests, including `tests/test_sample.py` and `tests/test_my_conversations.py`.

## Workflow diagram

```mermaid
flowchart TD
    A[Customer messages] --> B[Rebuild conversation context]
    B --> C[LLM proposes one reply or tool call]
    C --> D[Python validates proposal and customer-provided values]
    D --> E{Proposed action}
    E -->|Order lookup or tracking| F[Verify order ownership]
    F --> G[Run tool and validate result]
    G --> H[Pass only verified facts to planner]
    H --> C
    E -->|Refund| I[Verify ownership, amount, and policy]
    I --> J[Call human approval callback]
    J --> K{Approval is exactly True?}
    K -->|Yes| L[Request refund and validate result]
    K -->|No| M[Do not issue refund]
    E -->|Unclear or unsupported| N[Ask for clarification or hand off]
    L --> O[Reply using verified result]
    M --> O
    G --> O
```

**Explanation:** The model suggests what to do next, but Python checks the suggestion before acting. For order details or tracking, Python verifies ownership before using the tool result. A refund also needs every policy check and a successful human approval before the refund tool can run. The customer receives a reply based on verified information; unclear or unsupported requests are clarified or handed to a person.
