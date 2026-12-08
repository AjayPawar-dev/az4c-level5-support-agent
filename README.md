# AZ4C Campus Challenge – Level 5: Basket Lane Support Agent

I implemented a conversational support agent for Basket Lane. It answers basic order questions, tracks delivery, handles refund requests under the store policy, and hands cases to a person when needed. The project uses generated local store data and does not connect to a live store.

## Setup and installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate your local assignment data with the email address associated with your AZ4C invitation:

```bash
python data/generate.py --me your.email@example.com
```

The generated orders and policy are personal local data. They are excluded from GitHub; do not edit or upload them.

## Configuration

The existing `llm.py` client reads `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, and optional JSON settings in `LLM_EXTRA` from the environment or project `.env`. Set `LLM_MODEL` to the model or deployment name available at your endpoint. The model is not hard-coded.

Copy `.env.example` to `.env` and edit the values for your provider. `LLM_TOOL_CALLING=true` enables model-proposed tool calls; Python validates proposals and controls execution. `LLM_TIMEOUT` and `LLM_MAX_TOOL_ITERATIONS` bound model calls. `LLM_GENERATE_RESPONSES=false` keeps customer replies in verified Python templates. Never upload `.env` or API keys.

## Running the project

Start the interactive terminal agent:

```bash
python run_demo.py
```

Enter a customer email from the generated `data/orders.json` file. The terminal then displays that account’s order IDs. Continue chatting at the `You:` prompt and type `exit` or `quit` to end. The provided approval prompt simulates a human decision locally; it does not issue a real refund.

## Running tests

Run all tests with:

```bash
python -m pytest
```

`tests/my_conversations.json` contains my own realistic conversations. `tests/test_my_conversations.py` checks the expected replies and required or forbidden tool calls for each case. Other tests cover policy checks, ownership, tool failures, model proposals, multi-turn behavior, and prompt injection.

## Your notes

1. **How I run the agent and which model I use:** I run `python run_demo.py`. When model tool calling is enabled, the agent uses the model configured in `LLM_MODEL` through the OpenAI-compatible client. I can configure a compatible local Ollama model or another supported endpoint; the model name is not fixed in the code.
2. **What was difficult:** I found it challenging to preserve customer intent across turns while ensuring that order ownership, refund eligibility, and human approval stayed under Python control.
3. **What I would improve:** With more time, I would evaluate the configured model on more English and Hinglish conversations and improve clarification quality based on those results.
4. **How I used AI tools:** I used Codex to help inspect the starter project, review design choices, and draft implementation and regression tests. I reviewed the code and ran the tests myself; the model does not make authorization or approval decisions.
