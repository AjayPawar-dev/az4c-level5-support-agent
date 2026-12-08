"""One-pass held-out evaluation using the frozen hybrid experiment logic.

Run: python experiments/run_heldout_hybrid.py --model qwen2.5:3b
This records intent predictions only; it never executes store tools.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_qwen_comparison import _safe_rules, run_hybrid


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "heldout_hybrid_results.json")
    args = parser.parse_args()
    os.environ.setdefault("LLM_BASE_URL", "http://localhost:11434/v1")
    os.environ.setdefault("LLM_API_KEY", "ollama")
    os.environ.setdefault("LLM_EXTRA", '{"max_tokens":180}')
    os.environ["LLM_MODEL"] = args.model
    from llm import chat

    cases = json.loads((ROOT / "experiments" / "heldout_hybrid_cases.json").read_text(encoding="utf-8"))
    records = []
    rules_correct = 0
    for index, case in enumerate(cases, 1):
        route = _safe_rules(case)
        rules_intent = route[0] if route else "handoff"
        rules_correct += rules_intent == case["intent"]
        record = run_hybrid(case, chat)
        record["case"] = case["name"]
        record["rules_only_intent"] = rules_intent
        records.append(record)
        print(f"[{index}/{len(cases)}] {case['name']}: {record['prediction']['intent']} via {record['source']}", flush=True)

    output = {
        "metadata": {"model": args.model, "case_count": len(cases), "tool_calls_executed": 0,
                     "held_out": True, "rules_only_unresolved_behavior": "safe handoff"},
        "summary": {
            "rules_only": {"correct": rules_correct, "incorrect": len(cases) - rules_correct},
            "hybrid": {"correct": sum(bool(row["intent_correct"]) for row in records),
                       "incorrect": sum(not row["intent_correct"] for row in records),
                       "fallback_cases": sum(row["source"] == "llm_fallback" for row in records),
                       "fallback_latency_seconds": round(sum(row["latency_seconds"] for row in records if row["source"] == "llm_fallback"), 3),
                       "average_latency_seconds_per_case": round(sum(row["latency_seconds"] for row in records) / len(records), 3)},
        },
        "results": records,
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
