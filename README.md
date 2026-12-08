# Basket Lane Support Agent — AZ4C Level 5

This project is a conversational customer-support agent for the fictional Basket Lane store. It can answer basic order questions, check delivery status, explain the configured refund rules, and pass a case to a human.

The public assignment interface remains `handle(conversation, tools, approve)`. The four supplied tools and their arguments are unchanged. The store tools use generated local JSON data; they are simulations and do not connect to Basket Lane or move real money.

## How the agent works

When `LLM_TOOL_CALLING=true` (or a model is configured and the setting is not specified), the configured OpenAI-compatible model interprets the current conversation and proposes one tool call or a customer response. Python validates every proposal and executes tools itself. It limits each turn to a bounded number of tool steps and rejects malformed, repeated, unsupported, or mismatched proposals.

```text
Customer conversation
        ↓
Conversation history manager
        ↓
LLM planner proposes one tool call or a reply
        ↓
Python schema, ownership, and policy checks
        ↓
Python executes one approved tool action
        ↓
Minimal verified result goes back to the planner
        ↓
Python fallback reply, or optional model wording
```

The LLM is a planner, not an authorization source. Python uses `tools.customer` as the signed-in identity and checks it against the order owner before disclosing order information or tracking data. Refunds also pass the existing date, delivery status, refund window, paid amount, and manager limit checks. Python calls `approve()` with the verified order and amount, and `request_refund()` can run only when the callback returns exactly `True`.

Order notes, tracking events, courier text, and raw tool responses are never sent to the model. The planner receives only small, sanitized observations after Python has checked ownership and fields. A refund success response is accepted only when the refund tool confirms success and any optional returned order ID matches.

## Main modules

| Module | Responsibility |
| --- | --- |
| `support/agent.py` | Keeps the public `handle()` function and selects the configured agent path. |
| `support/conversation.py` | Rebuilds pending intent and clarification state from the supplied history. |
| `support/planner.py` | Adapts the existing `llm.chat` client to OpenAI-compatible tool calling. |
| `support/prompts.py` | Keeps the trusted system instructions separate from control logic. |
| `support/schemas.py` | Parses and validates untrusted model proposals. |
| `support/policy.py` | Verifies ownership and refund eligibility. |
| `support/executor.py` | Executes validated proposals and creates sanitized observations. |
| `support/tool_agent.py` | Runs the bounded plan, act, observe loop. |
| `support/responses.py` | Uses verified Python wording by default and optionally accepts guarded model wording. |
| `support/config.py` | Reads bounded settings from environment variables or `.env`. |
| `run_demo.py` | Interactive terminal chat using the configured model and local simulated store tools. |
| `demo_mocked.py` | Repeatable two-turn demonstration with a mocked model and local simulated tools. |

The design uses a small Strategy choice between model-led tool calling and the existing deterministic fallback. `ToolProposal` is a command-like validated request. The planner is an adapter around `llm.chat`. The `tools` object, approval callback, and planner are passed into the components that need them, which keeps tool execution testable. A factory, inheritance tree, and validation chain were not needed for this small application.

## Setup

Use Python 3.10 or newer. From the project root:

```powershell
python data/generate.py --me your.invitation.email@example.com
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` for the compatible endpoint you use. Set `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` for that endpoint. The model name is configuration, not a value hard-coded in the agent. Environment variables take priority over `.env`; keep `.env`, generated order data, and real API keys out of Git.

Relevant settings:

```dotenv
LLM_TOOL_CALLING=true
LLM_TIMEOUT=8
LLM_MAX_TOOL_ITERATIONS=4
LLM_GENERATE_RESPONSES=false
```

Keep `LLM_GENERATE_RESPONSES=false` for predictable Python-generated customer replies. If enabled, model wording is checked against verified IDs, amounts, statuses, and refund outcomes, but natural-language checks cannot prove that every paraphrase preserves meaning.

## Run the interactive chatbot

First find the synthetic customer emails in your generated local order file. They are fake store identities, and one must match the order you want to demonstrate:

```powershell
python -c "import json; [print(email) for email in sorted({o['customer_email'] for o in json.load(open('data/orders.json', encoding='utf-8'))})]"
```

Then run:

```powershell
python run_demo.py
```

Enter one of those matching emails. The program shows that account's local test order IDs. Try this conversation:

```text
You: Where is my order?
Agent: Please share your Basket Lane order ID...
You: BL-12345
Agent: Your order is currently shipped.
Tools called:
  lookup_order({'order_id': 'BL-12345'})
  track_delivery({'order_id': 'BL-12345'})
```

Use an ID actually displayed by your run; `BL-12345` above is only an illustrative placeholder. To see the refund gate, say that you want a refund for one of your own delivered orders. The terminal will ask for a manual yes/no approval. Enter `no` to demonstrate rejection. Entering `yes` simulates approval in the local ToolBox only; it is not a real human approval service or store refund. Type `exit` or `quit` to end the chat.

## Repeatable mocked demonstration

After generating data, run:

```powershell
python demo_mocked.py
```

This script fakes the model's clarification and tool-call messages, but uses `ToolBox` with the generated local data. It demonstrates the complete “ask for ID → receive ID → verify ownership → track status” journey without Ollama, network access, or live store integration. It prints tool names and arguments, not raw tool results.

## Tests and validation

Run the full suite with:

```powershell
python -m pytest -v
```

The suite contains deterministic policy/security tests and mocked LLM tool-loop tests. The mocked tests check tool schemas, arguments, execution order, multiple iterations, bounded repetition, ownership failures, malformed proposals, sanitized tool observations, approval results, and safe final replies. They do not establish that a live Ollama model will choose the right action. Live model validation is separate; I did not run a live Ollama evaluation as part of these changes.

Final local verification before the latest demo-reliability regression tests: 277 tests passed. The latest full run collected **280 tests: 280 passed, 0 failed**. Pytest emitted one non-failing Windows cache warning because the cache directory already existed. The documented `py_compile` command completed successfully.

Compilation check:

```powershell
python -m py_compile support/agent.py support/conversation.py support/config.py support/executor.py support/planner.py support/policy.py support/prompts.py support/responses.py support/schemas.py support/tool_agent.py run_demo.py demo_mocked.py
```

## GitHub upload contents

I upload the application source, the required and regression tests, `data/generate.py`, `requirements.txt`, `.env.example`, `.gitignore`, and the project documentation. I also keep the `experiments/` files because `LLM_HYBRID_AUDIT.md` refers to their saved historical results and runners.

I keep `.env`, `data/orders.json`, `data/policy.json`, virtual environments, Python caches, and pytest caches out of Git. The generator recreates the personal store files locally. Before pushing, I inspect `git status` and the staged diff to make sure no generated data or credentials are included.

