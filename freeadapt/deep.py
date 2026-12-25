"""Adaptive dual-path reasoning, disagreement falsification, and bisociation ideation."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from freeadapt.engine import CoTCircuitBreaker, EngineCapabilities
from freeadapt.overlays import Overlay

if TYPE_CHECKING:
    from freeadapt.runner import FreeAdaptRunner, RunResult


def extract_mcq_choice(text: str) -> str | None:
    """Extract A/B/C/D answer choice using standard GPQA/MCQ answer patterns."""
    if not text:
        return None
    s = text.strip()
    m = re.findall(r"(?:final\s+)?answer\s*[:=]\s*[\(\[\*]*\s*([A-D])\b", s, flags=re.I)
    if m:
        return m[-1].upper()
    m = re.findall(r"\\boxed\{\s*([A-D])\s*\}", s, flags=re.I)
    if m:
        return m[-1].upper()
    m = re.findall(r"\*\*\s*\(?([A-D])\)?[\.\)]?\s*\*\*", s)
    if m:
        return m[-1].upper()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        m2 = re.match(r"^\(?([A-D])\)?[\.\)]?(?:\s|$)", lines[-1])
        if m2:
            return m2.group(1).upper()
    m = re.findall(r"\b([A-D])\b", s)
    return m[-1].upper() if m else None


def is_mcq_task(task: str) -> bool:
    return bool(
        re.search(
            r"(?:^|\n)\s*A[\)\.]\s+.+\n\s*B[\)\.]\s+.+\n\s*C[\)\.]\s+.+\n\s*D[\)\.]\s+",
            task,
            re.DOTALL,
        )
    )


def extract_concise_summary(answer: str, reasoning: str, *, max_chars: int = 1200) -> str:
    """Pull the decisive tail of a path's derivation plus its final answer for adjudication."""
    parts: list[str] = []
    r_clean = reasoning.strip()
    if r_clean:
        tail = r_clean[-900:] if len(r_clean) > 900 else r_clean
        parts.append(f"Key derivation tail:\n{tail}")
    a_clean = answer.strip()
    if a_clean:
        parts.append(f"Proposed answer:\n{a_clean[:500]}")
    return "\n\n".join(parts)[:max_chars]


def should_escalate_to_path2(
    task: str,
    answer: str,
    reasoning: str,
    breaker_reason: str | None,
) -> tuple[bool, str]:
    """Escalation gate: fast-exit clean or converged paths; escalate only true loops/failures."""
    mcq = is_mcq_task(task)
    choice = extract_mcq_choice(answer) if mcq else None

    if mcq and choice is None:
        return True, "mcq_unparsed"

    if breaker_reason is not None:
        if breaker_reason.startswith("answer_converged(") or breaker_reason == "max_chars":
            return False, f"fast_exit:{breaker_reason}"
        return True, f"breaker:{breaker_reason}"

    return False, f"decisive(chars={len(reasoning)})"


def _aggregate_results(
    *,
    final_answer: str,
    overlay: Overlay,
    route_reason: str,
    compute_tier: str,
    caps: EngineCapabilities,
    session_dir: Path,
    sub_results: list[tuple[str, RunResult]],
    deep_meta: dict[str, Any],
    elapsed_s: float,
) -> RunResult:
    from freeadapt.runner import RunResult

    total_in = sum(r.total_prompt_tokens for _, r in sub_results)
    total_cached = sum(r.total_cached_tokens for _, r in sub_results)
    total_out = sum(r.total_completion_tokens for _, r in sub_results)
    peak_ctx = max((r.peak_context_tokens for _, r in sub_results), default=0)
    repairs = sum(r.verifier_repairs for _, r in sub_results)
    merged_metrics: list[dict[str, Any]] = []
    for label, r in sub_results:
        for tm in r.turn_metrics:
            entry = dict(tm)
            entry["branch"] = label
            merged_metrics.append(entry)

    traj_path = session_dir / "trajectory.json"
    traj_payload = {
        "session_id": session_dir.name,
        "engine_kind": caps.kind,
        "model_id": caps.model_id,
        "max_ctx": caps.max_ctx,
        "overlay": overlay.name,
        "compute_tier": compute_tier,
        "route_reason": route_reason,
        "elapsed_s": round(elapsed_s, 3),
        "total_prompt_tokens": total_in,
        "total_cached_tokens": total_cached,
        "total_completion_tokens": total_out,
        "peak_context_tokens": peak_ctx,
        "verifier_repairs": repairs,
        "deep_meta": deep_meta,
        "turn_metrics": merged_metrics,
        "final_answer": final_answer,
    }
    traj_path.write_text(json.dumps(traj_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return RunResult(
        final_answer=final_answer,
        turns=len(merged_metrics),
        overlay_name=overlay.name,
        route_reason=route_reason,
        compute_tier=compute_tier,
        capabilities=caps,
        session_dir=session_dir,
        trajectory_path=traj_path,
        total_prompt_tokens=total_in,
        total_cached_tokens=total_cached,
        total_completion_tokens=total_out,
        peak_context_tokens=peak_ctx,
        verifier_repairs=repairs,
        elapsed_s=elapsed_s,
        turn_metrics=merged_metrics,
    )


def _read_reasoning_from_traj(res: RunResult) -> tuple[str, str | None]:
    try:
        data = json.loads(res.trajectory_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "", None
    r_by_turn = data.get("reasoning_by_turn") or {}
    parts = [str(v) for _, v in sorted(r_by_turn.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0)]
    if not parts:
        for msg in data.get("messages") or []:
            if isinstance(msg, dict) and msg.get("reasoning_content"):
                parts.append(str(msg["reasoning_content"]))
    breaker = None
    for tm in data.get("turn_metrics") or []:
        if tm.get("cot_breaker_reason"):
            breaker = str(tm["cot_breaker_reason"])
    return "\n".join(parts), breaker


def should_run_invariant_audit(
    task: str,
    overlay_name: str,
    p1_tool_calls: int,
    p1_completion_tokens: int,
    p1_max_tokens: int | None,
    breaker_reason: str | None,
) -> tuple[bool, str]:
    """Detect zero-tool cap-truncated or breaker-stopped MCQ guesses needing 1 executable audit."""
    if not is_mcq_task(task) or p1_tool_calls > 0:
        return False, "not_needed"
    if p1_max_tokens and p1_completion_tokens >= int(0.68 * p1_max_tokens):
        return True, f"cap_truncated_no_tool(out={p1_completion_tokens},cap={p1_max_tokens})"
    return False, "not_needed"


def run_science_dual_path(
    runner: FreeAdaptRunner,
    task: str,
    overlay: Overlay,
    route_reason: str,
    caps: EngineCapabilities,
    session_dir: Path,
) -> RunResult:
    """Adaptive dual-path solver: fast-exit decisive Path 1, escalate uncertain/spiraled paths."""
    t0 = time.perf_counter()
    sub_results: list[tuple[str, RunResult]] = []

    p1_dir = session_dir / "path1"
    p1_max_tok = runner.config.max_tokens or (6144 if caps.kind == "ignis" else None)
    p1_res = runner._run_single_loop(
        task,
        overlay=overlay,
        route_reason=f"{route_reason}|path1",
        compute_tier="deep",
        caps=caps,
        session_dir=p1_dir,
        max_turns_override=min(runner.config.max_turns, 5),
        max_reasoning_chars_override=runner.config.max_reasoning_chars,
        max_tokens_override=p1_max_tok,
    )
    sub_results.append(("path1", p1_res))

    p1_reasoning, p1_breaker = _read_reasoning_from_traj(p1_res)
    p1_tool_calls = sum(int(tm.get("tool_calls") or 0) for tm in p1_res.turn_metrics)
    escalate, esc_reason = should_escalate_to_path2(task, p1_res.final_answer, p1_reasoning, p1_breaker)
    mcq = is_mcq_task(task)
    c1 = extract_mcq_choice(p1_res.final_answer) if mcq else None

    deep_meta: dict[str, Any] = {
        "mode": "science_dual_path",
        "escalated": escalate,
        "escalation_reason": esc_reason,
        "path1_choice": c1,
        "path1_breaker": p1_breaker,
    }

    if not escalate:
        need_audit, audit_reason = should_run_invariant_audit(
            task,
            overlay.name,
            p1_tool_calls,
            p1_res.total_completion_tokens,
            p1_max_tok,
            p1_breaker,
        )
        if need_audit:
            s1 = extract_concise_summary(p1_res.final_answer, p1_reasoning, max_chars=700)
            audit_prompt = (
                f"{task}\n\n"
                f"[Invariant Verification Audit] Your first pass selected {c1 or 'an option'} without running any "
                "executable check and hit/neared the thinking cap.\n"
                f"First-pass summary:\n{s1}\n\n"
                "Before finalizing, run ONE concise `bash` call with `python3` or `chem_check` "
                "(rdkit, sympy, numpy, scipy available) to test the top candidate options against an objective invariant: "
                "mass/charge/proton balance, exact molecular formula & DBE conservation, RDKit CIP (R)/(S) chirality, "
                "or reaction-graph connectivity. Keep thinking brief (<500 tokens). If the check falsifies "
                f"{c1 or 'the first choice'}, switch to the verified option; otherwise confirm it. "
                "End with the exact required format."
            )
            audit_dir = session_dir / "verify_audit"
            audit_res = runner._run_single_loop(
                audit_prompt,
                overlay=overlay,
                route_reason=f"{route_reason}|verify_audit",
                compute_tier="deep",
                caps=caps,
                session_dir=audit_dir,
                max_turns_override=2,
                temperature_override=0.2,
                max_reasoning_chars_override=6_000,
                max_tokens_override=3072 if caps.kind == "ignis" else None,
            )
            sub_results.append(("verify_audit", audit_res))
            c_audit = extract_mcq_choice(audit_res.final_answer)
            deep_meta["escalated"] = True
            deep_meta["escalation_reason"] = audit_reason
            deep_meta["resolution"] = "invariant_audit"
            deep_meta["audit_choice"] = c_audit
            chosen_ans = audit_res.final_answer if c_audit is not None else p1_res.final_answer
            return _aggregate_results(
                final_answer=chosen_ans,
                overlay=overlay,
                route_reason=route_reason,
                compute_tier="deep",
                caps=caps,
                session_dir=session_dir,
                sub_results=sub_results,
                deep_meta=deep_meta,
                elapsed_s=time.perf_counter() - t0,
            )

        return _aggregate_results(
            final_answer=p1_res.final_answer,
            overlay=overlay,
            route_reason=route_reason,
            compute_tier="deep",
            caps=caps,
            session_dir=session_dir,
            sub_results=sub_results,
            deep_meta=deep_meta,
            elapsed_s=time.perf_counter() - t0,
        )

    # Path 2: Orthogonal un-anchored challenger (does not see Path 1's wandering trace).
    p2_prompt = (
        f"{task}\n\n"
        "[Orthogonal Check] Derive from an independent angle: test limiting cases, "
        "dimensional/conservation invariants, or falsify wrong options by contradiction. "
        "Use `bash` with `python3 -c` for any algebra/numerical check. Keep reasoning concise and decisive."
    )
    p2_dir = session_dir / "path2"
    p2_temp = runner.config.temperature if runner.config.temperature is not None else 0.75
    p2_res = runner._run_single_loop(
        p2_prompt,
        overlay=overlay,
        route_reason=f"{route_reason}|path2",
        compute_tier="deep",
        caps=caps,
        session_dir=p2_dir,
        max_turns_override=min(runner.config.max_turns, 4),
        temperature_override=max(0.7, p2_temp),
        max_reasoning_chars_override=min(runner.config.max_reasoning_chars, 9_500),
        max_tokens_override=4096 if caps.kind == "ignis" else None,
    )
    sub_results.append(("path2", p2_res))

    p2_reasoning, p2_breaker = _read_reasoning_from_traj(p2_res)
    c2 = extract_mcq_choice(p2_res.final_answer) if mcq else None
    deep_meta["path2_choice"] = c2
    deep_meta["path2_breaker"] = p2_breaker

    # Fast consensus: both independent paths reached the same answer.
    if mcq and c1 is not None and c1 == c2:
        deep_meta["resolution"] = "consensus"
        chosen_ans = p2_res.final_answer if p1_breaker and not p2_breaker else p1_res.final_answer
        return _aggregate_results(
            final_answer=chosen_ans,
            overlay=overlay,
            route_reason=route_reason,
            compute_tier="deep",
            caps=caps,
            session_dir=session_dir,
            sub_results=sub_results,
            deep_meta=deep_meta,
            elapsed_s=time.perf_counter() - t0,
        )

    # If one path failed to parse an MCQ choice while the other succeeded cleanly, prefer the valid one.
    if mcq and (c1 is None) != (c2 is None):
        deep_meta["resolution"] = "single_valid"
        chosen_ans = p1_res.final_answer if c1 is not None else p2_res.final_answer
        return _aggregate_results(
            final_answer=chosen_ans,
            overlay=overlay,
            route_reason=route_reason,
            compute_tier="deep",
            caps=caps,
            session_dir=session_dir,
            sub_results=sub_results,
            deep_meta=deep_meta,
            elapsed_s=time.perf_counter() - t0,
        )

    # Disagreement (or non-MCQ deep task) => 1-turn focused falsification adjudicator.
    s1 = extract_concise_summary(p1_res.final_answer, p1_reasoning)
    s2 = extract_concise_summary(p2_res.final_answer, p2_reasoning)
    adj_prompt = (
        f"Original Problem:\n{task}\n\n"
        f"--- Candidate Derivation 1 (answer={c1 or 'see below'}) ---\n{s1}\n\n"
        f"--- Candidate Derivation 2 (answer={c2 or 'see below'}) ---\n{s2}\n\n"
        "The two independent derivations disagreed or had high uncertainty. "
        "Identify the exact physical, chemical, biological, or mathematical flaw that falsifies the wrong candidate "
        "(use `python3 -c` via bash if a calculation settles it). "
        "Then output the single verified final answer following the Original Problem's required format."
    )
    adj_dir = session_dir / "adjudicate"
    adj_res = runner._run_single_loop(
        adj_prompt,
        overlay=overlay,
        route_reason=f"{route_reason}|adjudicate",
        compute_tier="deep",
        caps=caps,
        session_dir=adj_dir,
        max_turns_override=3,
        temperature_override=0.3,
        max_reasoning_chars_override=6_500,
    )
    sub_results.append(("adjudicate", adj_res))
    deep_meta["resolution"] = "adjudicated"
    deep_meta["adjudicated_choice"] = extract_mcq_choice(adj_res.final_answer) if mcq else None

    return _aggregate_results(
        final_answer=adj_res.final_answer,
        overlay=overlay,
        route_reason=route_reason,
        compute_tier="deep",
        caps=caps,
        session_dir=session_dir,
        sub_results=sub_results,
        deep_meta=deep_meta,
        elapsed_s=time.perf_counter() - t0,
    )


def run_ideate_bisociation(
    runner: FreeAdaptRunner,
    task: str,
    overlay: Overlay,
    route_reason: str,
    caps: EngineCapabilities,
    session_dir: Path,
) -> RunResult:
    """3-step Evolutionary Bisociation loop: baselines+assumptions -> orthogonal inversion -> crossover."""
    t0 = time.perf_counter()
    sub_results: list[tuple[str, RunResult]] = []

    # Branch 1: Conventional baselines + hidden shared assumptions (fast, no tool calls).
    b1_prompt = (
        f"Task:\n{task}\n\n"
        "Step 1 (Baseline & Hidden Assumptions — terse bullets, <=180 words, do not call bash):\n"
        "1. Two strong conventional/state-of-the-art approaches.\n"
        "2. Three implicit hidden assumptions those conventional approaches all share."
    )
    b1_res = runner._run_single_loop(
        b1_prompt,
        overlay=overlay,
        route_reason=f"{route_reason}|ideate_baseline",
        compute_tier="deep",
        caps=caps,
        session_dir=session_dir / "branch1_baseline",
        max_turns_override=1,
        temperature_override=0.5,
        max_reasoning_chars_override=2_200,
        tool_choice_override="none",
    )
    sub_results.append(("branch1_baseline", b1_res))

    # Branch 2: Fresh context — sees task + Branch 1's assumptions, forced to invert or bisociate.
    b2_prompt = (
        f"Task:\n{task}\n\n"
        f"Conventional analysis identified these hidden assumptions:\n{b1_res.final_answer[:1800]}\n\n"
        "Step 2 (Orthogonal Ideation — terse bullets, <=280 words, do not call bash): "
        "Generate 3 genuinely novel mechanisms that DO NOT repeat standard approaches. "
        "Each idea must either (a) explicitly invert one hidden assumption above, or "
        "(b) import a concrete mechanism from a distant field (control theory, thermodynamics, biology, compilers, signal processing). "
        "For each idea state: Mechanism, Broken Assumption, Why It Can Outperform."
    )
    b2_res = runner._run_single_loop(
        b2_prompt,
        overlay=overlay,
        route_reason=f"{route_reason}|ideate_diverge",
        compute_tier="deep",
        caps=caps,
        session_dir=session_dir / "branch2_diverge",
        max_turns_override=1,
        temperature_override=0.95,
        max_reasoning_chars_override=2_800,
        tool_choice_override="none",
    )
    sub_results.append(("branch2_diverge", b2_res))

    # Branch 3: Adversarial stress-test + crossover synthesis.
    b3_prompt = (
        f"Task:\n{task}\n\n"
        f"--- Conventional Baselines ---\n{b1_res.final_answer[:1600]}\n\n"
        f"--- Divergent Novel Candidates ---\n{b2_res.final_answer[:2200]}\n\n"
        "Step 3 (Adversarial Stress-Test & Crossover Synthesis — concise, <=400 words):\n"
        "1. Kill any candidate with a fatal physical/complexity flaw.\n"
        "2. Recombine the strongest novel mechanism with the practical constraints from the baseline.\n"
        "3. Output the complete final ranked proposals directly: Mechanism, Novelty vs Baseline, Key Risk, and Fastest Falsification Experiment."
    )
    b3_res = runner._run_single_loop(
        b3_prompt,
        overlay=overlay,
        route_reason=f"{route_reason}|ideate_synthesize",
        compute_tier="deep",
        caps=caps,
        session_dir=session_dir / "branch3_synthesize",
        max_turns_override=2,
        temperature_override=0.6,
        max_reasoning_chars_override=4_200,
        tool_choice_override="none",
    )
    sub_results.append(("branch3_synthesize", b3_res))

    return _aggregate_results(
        final_answer=b3_res.final_answer,
        overlay=overlay,
        route_reason=route_reason,
        compute_tier="deep",
        caps=caps,
        session_dir=session_dir,
        sub_results=sub_results,
        deep_meta={"mode": "ideate_bisociation", "branches": 3},
        elapsed_s=time.perf_counter() - t0,
    )
