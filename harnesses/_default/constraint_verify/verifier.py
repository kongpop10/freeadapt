"""Deterministic response-aware on-stop verifier for constraint_verify overlay.

Reads /freehand/candidate_answer.txt and /freehand/task.txt (staged by HookEngine)
and enforces general formatting/counting constraints stated in the task prompt.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

FREEHAND_DIR = Path("/freehand") if Path("/freehand").is_dir() else Path.cwd()
ANS_PATH = FREEHAND_DIR / "candidate_answer.txt"
TASK_PATH = FREEHAND_DIR / "task.txt"


def _strip_fence(text: str) -> str:
    m = re.search(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def _extract_json_obj(text: str) -> dict | None:
    for cand in (_strip_fence(text), text):
        start = cand.find("{")
        end = cand.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cand[start : end + 1])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    return None


def verify_response(task: str, answer: str) -> list[str]:
    errors: list[str] = []
    body = _strip_fence(answer)
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]

    # 1. Exact non-empty line count (e.g. "Output ONLY 5 non-empty lines").
    m_lines = re.search(r"(?:output|return|reply with|write)\s+(?:only\s+)?(\d+)\s+non-empty\s+lines?", task, re.I)
    if m_lines:
        expected_n = int(m_lines.group(1))
        if len(lines) != expected_n:
            errors.append(f"expected {expected_n} non-empty lines, got {len(lines)}")

    # 2. Per-line exact word counts (e.g. "line 2 has 5 words").
    for m_wc in re.finditer(r"\bline\s+(\d+)\s+has\s+(\d+)\s+words?\b", task, re.I):
        line_no = int(m_wc.group(1))
        exp_words = int(m_wc.group(2))
        if line_no <= len(lines):
            words = re.findall(r"[A-Za-z']+", lines[line_no - 1])
            if len(words) != exp_words:
                errors.append(f"line {line_no} has {len(words)} words, expected {exp_words}: {lines[line_no - 1]!r}")

    # 3. Starting letter constraint (e.g. "Every line must start with capital letter 'S'").
    m_start = re.search(r"every line must start with (?:capital |uppercase )?letter\s+['\"]([A-Za-z])['\"]", task, re.I)
    if m_start:
        ch = m_start.group(1)
        for idx, ln in enumerate(lines, 1):
            if not ln.startswith(ch):
                errors.append(f"line {idx} does not start with {ch!r}: {ln!r}")

    # 4. Global word uniqueness (case-insensitive).
    if re.search(r"\bevery\s+(?:single\s+)?word\b[^\n.]*\bunique\b", task, re.I):
        seen: set[str] = set()
        for idx, ln in enumerate(lines, 1):
            for wd in re.findall(r"[A-Za-z']+", ln):
                low = wd.lower()
                if low in seen:
                    errors.append(f"duplicate word {wd!r} on line {idx}")
                seen.add(low)

    # 5. JSON object with exact backtick-quoted keys.
    m_json = re.search(r"json object with exact keys\s+([^\n.]+)", task, re.I)
    if m_json:
        expected_keys = set(re.findall(r"`([A-Za-z0-9_]+)`", m_json.group(1)))
        if expected_keys:
            obj = _extract_json_obj(answer)
            if obj is None:
                errors.append("reply is not a valid JSON object")
            elif set(obj.keys()) != expected_keys:
                errors.append(f"JSON keys mismatch: got {sorted(obj.keys())}, expected {sorted(expected_keys)}")

    return errors


def main() -> int:
    if not ANS_PATH.is_file() or not TASK_PATH.is_file():
        return 0
    task = TASK_PATH.read_text(encoding="utf-8")
    answer = ANS_PATH.read_text(encoding="utf-8")
    errs = verify_response(task, answer)
    if errs:
        for e in errs:
            print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
