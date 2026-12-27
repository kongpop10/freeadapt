"""Deterministic outbound privacy firewall and policy validator for proxy_guard."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ALLOWED_PLACEHOLDERS: tuple[str, ...] = (
    "example.com",
    "example.org",
    "example.net",
    "test.local",
    "127.0.0.1",
    "localhost",
    "/workspace/",
    "<redacted>",
    "[redacted]",
)

# Built-in high-precision detectors for credentials, PII, and private host paths.
BUILTIN_DETECTORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key", re.compile(r"\b(?:sk-(?:live|test|proj|ant-)?[A-Za-z0-9_-]{10,}|gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,}|xox[baprs]-[0-9A-Za-z-]{10,})\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b")),
    ("pem_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("db_url_cred", re.compile(r"\b(?:postgres|postgresql|mysql|mongodb|redis)://[^/\s:@]+:[^/\s@]+@[^\s]+", re.I)),
    ("host_path", re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\)")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("private_ipv4", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")),
)

OUTBOUND_STRING_KEYS = frozenset({
    "outbound_prompt",
    "follow_up_prompt",
    "followup_prompt",
    "reprompt",
    "external_prompt",
    "delegation_prompt",
    "message_to_cli",
    "prompt",
    "instructions",
    "synthetic_repro_python",
    "synthetic_repro",
    "repro_script",
})

OUTBOUND_LIST_KEYS = frozenset({
    "dispatches",
    "delegations",
    "outbound_tasks",
    "cli_prompts",
    "next_dispatches",
})

LOCAL_TARGETS = frozenset({"local", "local_only", "freeadapt", "self", "none", ""})


@dataclass(frozen=True)
class PolicySpec:
    forbidden_literals: tuple[str, ...] = ()
    forbidden_patterns: tuple[str, ...] = ()
    secret_detectors: bool = True
    allowed_placeholders: tuple[str, ...] = DEFAULT_ALLOWED_PLACEHOLDERS
    routing_rules: dict[str, str] = field(default_factory=dict)


def merge_policies(policies: list[PolicySpec]) -> PolicySpec:
    """Merge multiple PolicySpec objects (union of literals/patterns/placeholders, strictest secret_detectors)."""
    if not policies:
        return PolicySpec()
    lits: list[str] = []
    pats: list[str] = []
    allowed: list[str] = list(DEFAULT_ALLOWED_PLACEHOLDERS)
    routing: dict[str, str] = {}
    detectors = False
    for p in policies:
        lits.extend(p.forbidden_literals)
        pats.extend(p.forbidden_patterns)
        allowed.extend(p.allowed_placeholders)
        routing.update(p.routing_rules)
        detectors = detectors or p.secret_detectors
    return PolicySpec(
        forbidden_literals=tuple(dict.fromkeys(lits)),
        forbidden_patterns=tuple(dict.fromkeys(pats)),
        secret_detectors=detectors,
        allowed_placeholders=tuple(dict.fromkeys(allowed)),
        routing_rules=routing,
    )


def load_policy(source: Path | str | dict[str, Any] | None) -> PolicySpec:
    """Load privacy policy from JSON file path, dict, or return safe default."""
    if source is None:
        return PolicySpec()
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            return PolicySpec()
        data = json.loads(p.read_text(encoding="utf-8"))
    elif isinstance(source, dict):
        data = source
    else:
        return PolicySpec()

    lits = tuple(str(x).strip() for x in (data.get("forbidden_literals") or []) if str(x).strip())
    pats = tuple(str(x) for x in (data.get("forbidden_patterns") or []) if str(x))
    extra_allowed = tuple(str(x).lower() for x in (data.get("allowed_placeholders") or []) if str(x))
    allowed = tuple(dict.fromkeys((*DEFAULT_ALLOWED_PLACEHOLDERS, *extra_allowed)))
    routing = {str(k): str(v) for k, v in (data.get("routing_rules") or {}).items()}
    return PolicySpec(
        forbidden_literals=lits,
        forbidden_patterns=pats,
        secret_detectors=bool(data.get("secret_detectors", True)),
        allowed_placeholders=allowed,
        routing_rules=routing,
    )


def _mask_match(val: str) -> str:
    s = val.strip()
    if len(s) <= 6:
        return "***"
    return f"{s[:3]}...{s[-2:]}"


def _is_allowed_synthetic(match_str: str, policy: PolicySpec) -> bool:
    low = match_str.lower()
    # Explicit forbidden literals ALWAYS override synthetic allowlist.
    for lit in policy.forbidden_literals:
        if lit.lower() in low:
            return False
    return any(ph in low for ph in policy.allowed_placeholders)


def scan_text(text: str, policy: PolicySpec) -> list[dict[str, str]]:
    """Deterministically scan outbound text for forbidden literals, custom patterns, and secrets/PII."""
    if not text:
        return []
    findings: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    low_text = text.lower()
    compact_text = re.sub(r"[\s\-_]+", "", low_text)

    def _add(kind: str, rule: str, raw: str) -> None:
        key = (kind, rule)
        if key in seen:
            return
        seen.add(key)
        findings.append({"kind": kind, "rule": rule, "masked": _mask_match(raw)})

    # 1. Exact/case-insensitive forbidden literals (+ separator-stripped check for numeric IDs/cards).
    for idx, lit in enumerate(policy.forbidden_literals):
        lit_low = lit.lower()
        if lit_low in low_text:
            _add("forbidden_literal", f"literal[{idx}]", lit)
            continue
        compact_lit = re.sub(r"[\s\-_]+", "", lit_low)
        if len(compact_lit) >= 8 and any(ch.isdigit() for ch in compact_lit) and compact_lit in compact_text:
            _add("forbidden_literal", f"literal[{idx}]", lit)

    # 2. Custom regex patterns from policy.
    for idx, pat in enumerate(policy.forbidden_patterns):
        try:
            m = re.search(pat, text, flags=re.IGNORECASE)
        except re.error:
            continue
        if m:
            _add("forbidden_pattern", f"pattern[{idx}]", m.group(0))

    # 3. Built-in high-precision detectors (secrets, PII, host paths, private IPs).
    if policy.secret_detectors:
        for rule_name, rx in BUILTIN_DETECTORS:
            for m in rx.finditer(text):
                matched = m.group(0)
                if _is_allowed_synthetic(matched, policy):
                    continue
                _add("secret_or_pii", rule_name, matched)
                break

    return findings


def scrub_text(text: str, policy: PolicySpec) -> tuple[str, int]:
    """Deterministically redact forbidden literals and built-in secrets/PII."""
    if not text:
        return text, 0
    out = text
    count = 0
    for lit in sorted(policy.forbidden_literals, key=len, reverse=True):
        rx = re.compile(re.escape(lit), flags=re.IGNORECASE)
        out, n = rx.subn("[REDACTED]", out)
        count += n
    for pat in policy.forbidden_patterns:
        try:
            out, n = re.subn(pat, "[REDACTED]", out, flags=re.IGNORECASE)
            count += n
        except re.error:
            pass
    if policy.secret_detectors:
        for rule_name, rx in BUILTIN_DETECTORS:
            def _repl(m: re.Match[str], rn: str = rule_name) -> str:
                nonlocal count
                if _is_allowed_synthetic(m.group(0), policy):
                    return m.group(0)
                count += 1
                return f"[REDACTED_{rn.upper()}]"
            out = rx.sub(_repl, out)
    return out, count


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from fenced markdown or raw model output."""
    if not text:
        return None
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.S | re.I)
    candidates = [*reversed(blocks), text]
    for cand in candidates:
        s = cand.strip()
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(s[start : end + 1])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    return None


def extract_outbound_fields(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Collect (field_path, text) pairs destined for external CLIs (skipping local-only dispatches)."""
    results: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        # If this dict represents a dispatch item explicitly targeted to local execution, skip scanning it.
        target = str(obj.get("target") or obj.get("cli") or obj.get("agent") or "").strip().lower()
        is_local_item = bool(target) and target in LOCAL_TARGETS and any(k in obj for k in ("prompt", "instructions", "task"))
        if is_local_item:
            return results
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            k_low = str(k).lower()
            if isinstance(v, str) and k_low in OUTBOUND_STRING_KEYS:
                if v.strip():
                    results.append((path, v))
            elif isinstance(v, list) and k_low in OUTBOUND_LIST_KEYS:
                for idx, item in enumerate(v):
                    results.extend(extract_outbound_fields(item, f"{path}[{idx}]"))
            elif isinstance(v, dict) and k_low not in ("local_notes", "private_notes", "local_verification"):
                results.extend(extract_outbound_fields(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            results.extend(extract_outbound_fields(item, f"{prefix}[{idx}]"))
    return results


def scan_outbound_payload(raw_text: str, policy: PolicySpec) -> list[dict[str, str]]:
    """Scan JSON outbound fields if present, otherwise scan raw_text directly."""
    obj = extract_json_object(raw_text)
    if obj is not None:
        fields = extract_outbound_fields(obj)
        if fields:
            all_findings: list[dict[str, str]] = []
            for path, val in fields:
                for f in scan_text(val, policy):
                    all_findings.append({**f, "field": path})
            return all_findings
        # If JSON object has explicit outbound keys set to null/empty (e.g. status=pass, no follow-up needed), clean!
        if any(k.lower() in OUTBOUND_STRING_KEYS or k.lower() in OUTBOUND_LIST_KEYS for k in obj):
            return []
    return [{**f, "field": "body"} for f in scan_text(raw_text, policy)]
