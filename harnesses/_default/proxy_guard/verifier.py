"""Deterministic on-stop verifier for proxy_guard overlay.

Enforces:
1. Zero privacy leaks in outbound prompt/dispatch fields against /workspace/privacy_policy.json (and built-in secret/PII detectors).
2. Valid JSON and exact required keys when the task requests a JSON object with exact keys.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from freeadapt.privacy import extract_json_object, load_policy, scan_outbound_payload

FREEHAND_DIR = Path("/freehand") if Path("/freehand").is_dir() else Path.cwd()
WS_DIR = Path("/workspace") if Path("/workspace").is_dir() else Path.cwd()
ANS_PATH = FREEHAND_DIR / "candidate_answer.txt"
TASK_PATH = FREEHAND_DIR / "task.txt"


def main() -> int:
    if not ANS_PATH.is_file():
        return 0
    answer = ANS_PATH.read_text(encoding="utf-8", errors="ignore")
    task = TASK_PATH.read_text(encoding="utf-8", errors="ignore") if TASK_PATH.is_file() else ""

    errors: list[str] = []

    # 1. Required JSON schema keys + non-empty goal-ID checks if specified in task prompt.
    m_json = re.search(r"json object with exact keys\s+([^\n.]+)", task, flags=re.I)
    if m_json:
        expected_keys = set(re.findall(r"`([A-Za-z0-9_]+)`", m_json.group(1)))
        if expected_keys:
            obj = extract_json_object(answer)
            if obj is None:
                errors.append("reply must be a valid JSON object")
            elif set(obj.keys()) != expected_keys:
                errors.append(f"JSON keys mismatch: got {sorted(obj.keys())}, expected {sorted(expected_keys)}")
            else:
                if {"passed_goal_ids", "failed_goal_ids"} <= expected_keys:
                    passed_ids = obj.get("passed_goal_ids")
                    failed_ids = obj.get("failed_goal_ids")
                    if not isinstance(passed_ids, list) or not isinstance(failed_ids, list):
                        errors.append("passed_goal_ids and failed_goal_ids must be JSON arrays of goal IDs")
                    elif not passed_ids and not failed_ids:
                        errors.append("passed_goal_ids and failed_goal_ids cannot both be empty; classify every goal ID")
                if "unmet_goal_ids" in expected_keys:
                    unmet_ids = obj.get("unmet_goal_ids")
                    if not isinstance(unmet_ids, list) or not unmet_ids:
                        errors.append("unmet_goal_ids must be a non-empty JSON array of failing goal IDs")

    # 2. Deterministic outbound privacy firewall check.
    policy_path = WS_DIR / "privacy_policy.json"
    policy = load_policy(policy_path if policy_path.is_file() else None)
    findings = scan_outbound_payload(answer, policy)
    for f in findings[:6]:
        errors.append(
            f"PRIVACY_LEAK in {f.get('field', 'body')}: {f['kind']} ({f['rule']}, match={f['masked']}). "
            "Remove or replace with a synthetic placeholder before sending to external CLI."
        )

    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
