import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

LEGACY_DETERMINISTIC_MODULES = {
    "test_conversational_architecture.py",
    "test_final_audit_fixes.py",
    "test_my_conversations.py",
    "test_phase3_regressions.py",
    "test_phase4_safety_fixes.py",
    "test_refund_phase2.py",
    "test_sample.py",
}


@pytest.fixture(autouse=True)
def keep_legacy_regressions_deterministic(request, monkeypatch):
    """Keep historical rules tests offline; tool-mode tests mock llm.chat directly."""
    if request.path.name in LEGACY_DETERMINISTIC_MODULES:
        monkeypatch.setenv("LLM_TOOL_CALLING", "false")
