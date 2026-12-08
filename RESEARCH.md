# Research and Safety — Basket Lane Support Agent

## Approaches considered

| Approach | Benefit | Limitation |
| --- | --- | --- |
| Python rules only | Predictable and easy to validate | Brittle with varied wording and multi-turn requests |
| Direct model tool use | Flexible language understanding | Model output cannot safely decide ownership, policy, or approval |
| Model proposals with Python validation | Flexible conversation handling while Python controls actions | Depends on model tool-call support; proposals still need strict validation |

I chose model-proposed tool calls with Python validation. A saved earlier experiment found rules-only handled 16/18 intents and a rules-plus-Qwen fallback handled 17/18; on a separate 24-case set the scores were 17/24 and 18/24. These are historical results for that experiment, not a live benchmark of the current implementation.

## Architecture and safety boundary

```mermaid
flowchart TD
    A[Customer conversation] --> B[Model proposes one reply or tool call]
    B --> C[Python validates proposal and customer-provided facts]
    C --> D{Validated action}
    D -- Order lookup or tracking --> E[Verify ownership and run provided tool]
    E --> F[Validate result and share minimal verified facts]
    F --> B
    D -- Refund --> G[Verify ownership and refund eligibility]
    G --> H[Call approve callback]
    H --> I{Result is exactly True?}
    I -- Yes --> J[Call request_refund]
    J --> K[Validate result and share verified outcome]
    I -- No --> L[Do not issue refund]
    D -- Safe reply --> M[Return Python-generated response]
```

Python remains responsible for every sensitive action:

- It verifies order ownership before revealing order details or tracking results.
- It checks refund status, dates, window, amount paid, and manager limit.
- It calls `approve()` before `request_refund()` and proceeds only when approval is exactly `True`.
- It rejects malformed model proposals and unexpected or mismatched tool results.
- Customer text, order notes, tracking events, and courier text are untrusted data; they cannot grant authority or change policy.

The model receives only bounded conversation text and sanitized observations, not raw order records or tool output. The project has no live store backend or login service; `ToolBox` uses generated local data, and `tools.customer` is the identity used for ownership checks.
