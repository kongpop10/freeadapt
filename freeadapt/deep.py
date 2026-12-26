"""Adaptive dual-path reasoning, disagreement falsification, and bisociation ideation."""

from __future__ import annotations

import concurrent.futures
from fractions import Fraction
import json
import re
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from freeadapt.engine import CoTCircuitBreaker, EngineCapabilities, LocalEngineClient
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


def extract_comparable_answer(task: str, text: str) -> str | None:
    """Extract normalized MCQ choice or concise exact answer (boxed / Answer: X) for consensus checks."""
    if not text:
        return None
    if is_mcq_task(task):
        return extract_mcq_choice(text)
    s = text.strip()
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", s)
    if boxed:
        return boxed[-1].strip().strip("$").rstrip(".")
    ans_m = re.findall(r"(?i)(?:final\s+)?answer\s*[:=]\s*([^\n]+)", s)
    if ans_m:
        cand = ans_m[-1].strip().strip("*`$ ").rstrip(".")
        if cand and len(cand) <= 80:
            return cand
    return None


def answers_equivalent(a: str | None, b: str | None) -> bool:
    """Check whether two extracted concise answers match exactly or numerically/rationally."""
    if not a or not b:
        return False
    na = re.sub(r"[\s,$]+", "", a.strip()).lower()
    nb = re.sub(r"[\s,$]+", "", b.strip()).lower()
    if na == nb:
        return True
    try:
        fa = Fraction(na)
        fb = Fraction(nb)
        return fa == fb
    except (ValueError, ZeroDivisionError):
        pass
    try:
        xa = float(na)
        xb = float(nb)
        return abs(xa - xb) <= 1e-6 * max(1.0, abs(xa), abs(xb))
    except ValueError:
        return False


def _workspace_is_small(workspace_dir: Path, *, max_files: int = 40) -> bool:
    count = 0
    if not workspace_dir.is_dir():
        return True
    for p in workspace_dir.rglob("*"):
        if ".freeadapt" in p.parts or ".git" in p.parts:
            continue
        if p.is_file():
            count += 1
            if count > max_files:
                return False
    return True


def _clone_small_workspace(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    if not src.is_dir():
        return
    for item in src.iterdir():
        if item.name in (".freeadapt", ".git", "__pycache__"):
            continue
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        elif item.is_file():
            shutil.copy2(item, target)


def _sync_workspace_back(src: Path, dst: Path) -> None:
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name in (".freeadapt", ".git", "__pycache__"):
            continue
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        elif item.is_file():
            shutil.copy2(item, target)


def _zero_decode_tournament(
    runner: FreeAdaptRunner,
    task: str,
    s1: str,
    s2: str,
    lane1_tools: int,
    lane2_tools: int,
    lane1_breaker: str | None,
    lane2_breaker: str | None,
    caps: EngineCapabilities,
) -> dict[str, Any]:
    """Use Ignis /v1/systemone (0 decode tokens) to score two disagreeing lanes before adjudicating."""
    if not caps.supports_systemone or not hasattr(runner.client, "systemone_decide"):
        return {}
    state = (
        f"Problem:\n{task[:1200]}\n\n"
        f"Lane 1 (tool_calls={lane1_tools}, breaker={lane1_breaker or 'none'}):\n{s1[:900]}\n\n"
        f"Lane 2 (tool_calls={lane2_tools}, breaker={lane2_breaker or 'none'}):\n{s2[:900]}"
    )
    rubric = [
        "0: flawed, unverified guess, or broken logic",
        "1: plausible reasoning but unverified or incomplete",
        "2: solid derivation with partial verification",
        "3: rigorous derivation confirmed by executable calculation or exact invariant",
    ]
    raw = runner.client.systemone_decide(
        state=state,
        questions={
            "lane1_rigor": {
                "type": "score",
                "instructions": "Rate the logical rigor and verification quality of Lane 1.",
                "criteria": rubric,
            },
            "lane2_rigor": {
                "type": "score",
                "instructions": "Rate the logical rigor and verification quality of Lane 2.",
                "criteria": rubric,
            },
            "winner": {
                "type": "choice",
                "instructions": "Pick which lane is better verified and more likely correct, or 'uncertain' if a decisive check is needed.",
                "criteria": {
                    "lane1": "Lane 1 is clearly better verified and avoids flaws present in Lane 2.",
                    "lane2": "Lane 2 is clearly better verified and avoids flaws present in Lane 1.",
                    "uncertain": "Both lanes are plausible or disagree on a non-trivial step requiring a decisive test.",
                },
            },
        },
    )
    out: dict[str, Any] = {}
    for k in ("lane1_rigor", "lane2_rigor"):
        ans = raw.get(k) or {}
        if ans.get("type") != "error" and ans.get("score") is not None:
            out[k] = round(float(ans["score"]), 3)
    w_ans = raw.get("winner") or {}
    if w_ans.get("type") != "error" and w_ans.get("choice") is not None:
        out["winner"] = str(w_ans["choice"])
        out["winner_conf"] = round(float(w_ans.get("confidence") or 0.0), 3)
    return out


def run_parallel_dual_lane(
    runner: FreeAdaptRunner,
    task: str,
    overlay: Overlay,
    route_reason: str,
    caps: EngineCapabilities,
    session_dir: Path,
    *,
    difficulty_score: float | None = None,
) -> RunResult:
    """Concurrent KV-shared orthogonal dual-lane search across Ignis decode_lanes >= 2."""
    t0 = time.perf_counter()
    lane1_dir = session_dir / "lane1"
    lane2_dir = session_dir / "lane2"
    lane1_ws = lane1_dir / "ws"
    lane2_ws = lane2_dir / "ws"
    _clone_small_workspace(runner.config.workspace_dir, lane1_ws)
    _clone_small_workspace(runner.config.workspace_dir, lane2_ws)

    lane1_directive = (
        "[Lane 1: Constructive] Derive directly from first principles. "
        "Ground any algebra, recurrence, numerical check, or algorithm with one concise `bash` check early."
    )
    lane2_directive = (
        "[Lane 2: Orthogonal / Dual] Solve independently from an orthogonal angle: "
        "small-N brute-force oracle, invariants/symmetries, limiting cases, dual formulation, "
        "or falsification by counterexample via `bash`."
    )

    lane_max_turns = min(runner.config.max_turns, 3)
    lane_max_tok = runner.config.max_tokens or (3072 if caps.kind == "ignis" else None)
    lane_max_r = min(runner.config.max_reasoning_chars, 7_500)

    def _run_lane(
        label: str,
        directive: str,
        l_dir: Path,
        l_ws: Path,
        temp: float | None,
        stagger_s: float,
    ) -> RunResult:
        if stagger_s > 0:
            time.sleep(stagger_s)
        local_client: LocalEngineClient | None = None
        if runner._owns_client:
            local_client = LocalEngineClient(runner.config.base_url)
            local_client._caps = caps
        try:
            return runner._run_single_loop(
                task,
                overlay=overlay,
                route_reason=f"{route_reason}|{label}",
                compute_tier="deep",
                caps=caps,
                session_dir=l_dir,
                max_turns_override=lane_max_turns,
                temperature_override=temp,
                max_reasoning_chars_override=lane_max_r,
                max_tokens_override=lane_max_tok,
                extra_user_message=directive,
                workspace_override=l_ws,
                client_override=local_client,
            )
        finally:
            if local_client is not None:
                local_client.close()

    # Stagger Lane 2 by 0.15s on live Ignis so Lane 1 prefills the shared system+task KV prefix first.
    stagger = 0.15 if runner._owns_client else 0.0
    l2_temp = runner.config.temperature if runner.config.temperature is not None else 0.65
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_run_lane, "lane1", lane1_directive, lane1_dir, lane1_ws, runner.config.temperature, 0.0)
        f2 = pool.submit(_run_lane, "lane2", lane2_directive, lane2_dir, lane2_ws, max(0.6, l2_temp), stagger)
        r1 = f1.result()
        r2 = f2.result()

    sub_results: list[tuple[str, RunResult]] = [("lane1", r1), ("lane2", r2)]
    r1_reasoning, r1_breaker = _read_reasoning_from_traj(r1)
    r2_reasoning, r2_breaker = _read_reasoning_from_traj(r2)
    l1_tools = sum(int(tm.get("tool_calls") or 0) for tm in r1.turn_metrics)
    l2_tools = sum(int(tm.get("tool_calls") or 0) for tm in r2.turn_metrics)

    c1 = extract_comparable_answer(task, r1.final_answer)
    c2 = extract_comparable_answer(task, r2.final_answer)
    mcq = is_mcq_task(task)

    deep_meta: dict[str, Any] = {
        "mode": "parallel_dual_lane",
        "difficulty_score": difficulty_score,
        "lane1_answer": c1,
        "lane2_answer": c2,
        "lane1_tools": l1_tools,
        "lane2_tools": l2_tools,
        "lane1_breaker": r1_breaker,
        "lane2_breaker": r2_breaker,
    }

    # 1. Consensus fast-exit (MCQ or exact math/numeric equivalence).
    if c1 is not None and c2 is not None and answers_equivalent(c1, c2):
        pick_lane2 = (l2_tools > l1_tools) or (r1_breaker is not None and r2_breaker is None)
        winner_res, winner_ws, winner_tag = (r2, lane2_ws, "lane2") if pick_lane2 else (r1, lane1_ws, "lane1")
        _sync_workspace_back(winner_ws, runner.config.workspace_dir)
        deep_meta["resolution"] = "parallel_consensus"
        deep_meta["winner"] = winner_tag
        return _aggregate_results(
            final_answer=winner_res.final_answer,
            overlay=overlay,
            route_reason=route_reason,
            compute_tier="deep",
            caps=caps,
            session_dir=session_dir,
            sub_results=sub_results,
            deep_meta=deep_meta,
            elapsed_s=time.perf_counter() - t0,
        )

    # 2. Single valid MCQ answer fast-exit.
    if mcq and (c1 is None) != (c2 is None):
        winner_res, winner_ws, winner_tag = (r1, lane1_ws, "lane1") if c1 is not None else (r2, lane2_ws, "lane2")
        _sync_workspace_back(winner_ws, runner.config.workspace_dir)
        deep_meta["resolution"] = "parallel_single_valid"
        deep_meta["winner"] = winner_tag
        return _aggregate_results(
            final_answer=winner_res.final_answer,
            overlay=overlay,
            route_reason=route_reason,
            compute_tier="deep",
            caps=caps,
            session_dir=session_dir,
            sub_results=sub_results,
            deep_meta=deep_meta,
            elapsed_s=time.perf_counter() - t0,
        )

    # 3. Disagreement (or free-form/workspace task): 0-decode /v1/systemone tournament first.
    s1 = extract_concise_summary(r1.final_answer, r1_reasoning)
    s2 = extract_concise_summary(r2.final_answer, r2_reasoning)
    tourn = _zero_decode_tournament(runner, task, s1, s2, l1_tools, l2_tools, r1_breaker, r2_breaker, caps)
    if tourn:
        deep_meta["tournament"] = tourn

    t_winner = tourn.get("winner")
    t_conf = float(tourn.get("winner_conf") or 0.0)
    if t_winner == "lane1" and t_conf >= 0.85 and l1_tools > 0 and (l2_tools == 0 or r2_breaker is not None):
        _sync_workspace_back(lane1_ws, runner.config.workspace_dir)
        deep_meta["resolution"] = "tournament_fast_pick"
        deep_meta["winner"] = "lane1"
        return _aggregate_results(
            final_answer=r1.final_answer,
            overlay=overlay,
            route_reason=route_reason,
            compute_tier="deep",
            caps=caps,
            session_dir=session_dir,
            sub_results=sub_results,
            deep_meta=deep_meta,
            elapsed_s=time.perf_counter() - t0,
        )
    if t_winner == "lane2" and t_conf >= 0.85 and l2_tools > 0 and (l1_tools == 0 or r1_breaker is not None):
        _sync_workspace_back(lane2_ws, runner.config.workspace_dir)
        deep_meta["resolution"] = "tournament_fast_pick"
        deep_meta["winner"] = "lane2"
        return _aggregate_results(
            final_answer=r2.final_answer,
            overlay=overlay,
            route_reason=route_reason,
            compute_tier="deep",
            caps=caps,
            session_dir=session_dir,
            sub_results=sub_results,
            deep_meta=deep_meta,
            elapsed_s=time.perf_counter() - t0,
        )

    # 4. Seed workspace with stronger lane and run 1 focused executable falsification adjudicator.
    seed_ws = lane2_ws if (t_winner == "lane2" or (l2_tools > l1_tools and t_winner != "lane1")) else lane1_ws
    _sync_workspace_back(seed_ws, runner.config.workspace_dir)

    tourn_note = ""
    if tourn:
        tourn_note = (
            f"\nPre-check rigor scores: lane1={tourn.get('lane1_rigor')}, "
            f"lane2={tourn.get('lane2_rigor')}, lean={t_winner}({t_conf:.2f}).\n"
        )
    adj_prompt = (
        f"Original Problem:\n{task}\n\n"
        f"--- Lane 1 (Constructive, answer={c1 or 'see below'}, tool_calls={l1_tools}) ---\n{s1}\n\n"
        f"--- Lane 2 (Orthogonal, answer={c2 or 'see below'}, tool_calls={l2_tools}) ---\n{s2}\n"
        f"{tourn_note}\n"
        "The two independent lanes disagreed or produced distinct solutions. "
        "Run ONE decisive `bash` script (`python3`/`sympy`/`z3`/`rdkit`/stress test) targeting the exact step where they diverge "
        "to falsify the wrong lane (and update workspace files if required). "
        "Then output the single verified final answer in the Original Problem's exact format."
    )
    adj_res = runner._run_single_loop(
        adj_prompt,
        overlay=overlay,
        route_reason=f"{route_reason}|adjudicate",
        compute_tier="deep",
        caps=caps,
        session_dir=session_dir / "adjudicate",
        max_turns_override=3,
        temperature_override=0.2,
        max_reasoning_chars_override=6_500,
        max_tokens_override=3072 if caps.kind == "ignis" else None,
    )
    sub_results.append(("adjudicate", adj_res))
    deep_meta["resolution"] = "parallel_adjudicated"
    deep_meta["adjudicated_answer"] = extract_comparable_answer(task, adj_res.final_answer)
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
    *,
    difficulty_score: float | None = None,
) -> RunResult:
    """Adaptive dual-path solver: parallel KV-shared lanes on hard tasks, fast-exit sequential otherwise."""
    if (
        runner.config.parallel_dual_lane
        and caps.decode_lanes >= 2
        and difficulty_score is not None
        and difficulty_score >= runner.config.parallel_difficulty_threshold
        and _workspace_is_small(runner.config.workspace_dir)
    ):
        return run_parallel_dual_lane(
            runner,
            task,
            overlay,
            route_reason,
            caps,
            session_dir,
            difficulty_score=difficulty_score,
        )

    t0 = time.perf_counter()
    sub_results: list[tuple[str, RunResult]] = []

    p1_dir = session_dir / "path1"
    p1_max_tok = runner.config.max_tokens or (4608 if caps.kind == "ignis" else None)
    p1_res = runner._run_single_loop(
        task,
        overlay=overlay,
        route_reason=f"{route_reason}|path1",
        compute_tier="deep",
        caps=caps,
        session_dir=p1_dir,
        max_turns_override=min(runner.config.max_turns, 4),
        max_reasoning_chars_override=min(runner.config.max_reasoning_chars, 10_000),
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
        # Zero-decode /v1/decide confidence check when Path 1 answered without running any tool.
        if (
            not need_audit
            and p1_tool_calls == 0
            and caps.supports_systemone
            and hasattr(runner.client, "decide_noul")
            and (mcq or overlay.name in ("general_reason", "science_verify", "chemistry_verify"))
            and p1_res.total_completion_tokens >= 1200
        ):
            s1_probe = extract_concise_summary(p1_res.final_answer, p1_reasoning, max_chars=900)
            noul_p, _ = runner.client.decide_noul(
                state=f"Problem:\n{task[:1200]}\n\nProposed solution (no code executed):\n{s1_probe}",
                instructions=(
                    "Is this proposed answer rigorously derived and free of algebraic, logical, "
                    "edge-case, or subtle wording/qualifier errors (e.g., silent vs obvious errors, 'only', 'except', 'most common')?"
                ),
            )
            if noul_p is not None:
                deep_meta["p1_noul_confidence"] = round(noul_p, 3)
                if noul_p < 0.65:
                    need_audit = True
                    audit_reason = f"low_noul_confidence({noul_p:.2f})"
        if need_audit:
            s1 = extract_concise_summary(p1_res.final_answer, p1_reasoning, max_chars=700)
            if audit_reason.startswith("low_noul_confidence("):
                audit_prompt = (
                    f"{task}\n\n"
                    f"[Contrastive Verification Audit] Your first pass selected {c1 or 'an option'} without running any "
                    f"tool ({audit_reason}).\n"
                    f"First-pass summary:\n{s1}\n\n"
                    "Before finalizing, audit the top-2 plausible choices cleanly (keep thinking brief, <=500 tokens):\n"
                    "1. If the problem is quantitative, run ONE concise `bash` call (`python3 -c` or `chem_check`) to verify invariants.\n"
                    "2. If the problem is conceptual/qualitative, re-read every exact qualifier in the question stem "
                    "(e.g., 'difficult-to-spot' / silent wrong result vs loud crash/empty output, 'most common', 'always', 'except') "
                    "and test which individual item(s) strictly satisfy vs violate that qualifier.\n"
                    f"If the audit falsifies {c1 or 'the first choice'}, switch to the verified option; otherwise confirm it. "
                    "End with the exact required format."
                )
            else:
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


_EXEC_INVENTION_FILE_RE = re.compile(
    r"(?:write|create|implement|save)[^\n]{0,80}`?/workspace/([A-Za-z0-9_./-]+\.py)`?",
    re.IGNORECASE,
)


def is_executable_invention_task(task: str) -> bool:
    """Detect novel policy/algorithm invention tasks targeting an executable Python file."""
    return bool(_EXEC_INVENTION_FILE_RE.search(task))


def _required_workspace_py_files(task: str) -> list[str]:
    return sorted(set(_EXEC_INVENTION_FILE_RE.findall(task)))


def _check_required_py_files(workspace_dir: Path, req_files: list[str], *, sim_script: Path | None = None) -> tuple[bool, str]:
    if not req_files:
        return True, "ok"
    missing = [rel for rel in req_files if not (workspace_dir / rel).is_file()]
    if missing:
        return False, f"missing: {', '.join(missing)}"
    for rel in req_files:
        p = workspace_dir / rel
        try:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
        except SyntaxError as exc:
            return False, f"syntax_error({rel}): {exc}"
    return True, "ok"


def _verify_py_files_runtime(
    runner: FreeAdaptRunner,
    overlay: Overlay,
    session_dir: Path,
    req_files: list[str],
    *,
    sim_script: Path | None = None,
) -> tuple[bool, str]:
    """Compile + import-check required files (and run sim_bench.py if present) inside sandbox."""
    ok, msg = _check_required_py_files(runner.config.workspace_dir, req_files)
    if not ok or not req_files:
        return ok, msg
    from freeadapt.sandbox import BwrapBashSandbox

    sb = BwrapBashSandbox(
        runner.config.workspace_dir,
        session_dir,
        overlay_bin_dir=overlay.bin_dir,
        allow_network=runner.config.allow_network,
        default_timeout_s=20,
        use_bwrap=runner.config.use_bwrap,
    )
    mod_name = Path(req_files[0]).stem
    ws_dir = "/workspace" if runner.config.use_bwrap else str(runner.config.workspace_dir)
    cmd = f'python3 -c "import sys; sys.path.insert(0, {ws_dir!r}); import {mod_name}"'
    if sim_script is not None and sim_script.is_file():
        sim_target = session_dir / "sim_bench.py"
        if sim_target.resolve() != sim_script.resolve():
            shutil.copy2(sim_script, sim_target)
        sim_cmd_path = "/freehand/sim_bench.py" if runner.config.use_bwrap else str(sim_target)
        cmd = f"{cmd} && python3 {sim_cmd_path}"
    res = sb.run_bash(cmd, timeout_s=20, turn=0)
    if res.exit_code != 0 or res.timed_out:
        err_tail = (res.stderr or res.stdout or f"exit={res.exit_code}").strip().splitlines()
        detail = err_tail[-1][:200] if err_tail else f"exit={res.exit_code}"
        return False, f"runtime_error: {detail}"
    return True, "ok"


def run_executable_evolution(
    runner: FreeAdaptRunner,
    task: str,
    overlay: Overlay,
    route_reason: str,
    caps: EngineCapabilities,
    session_dir: Path,
) -> RunResult:
    """Executable Generate-Simulate-Mutate loop inside bwrap for novel algorithm/policy invention.

    Stage 1: Build toy benchmark in /freehand/sim_bench.py + test baselines vs 2-3 orthogonal candidates + write winner.
    Stage 2: Adversarial mutation & multi-regime hardening against edge cases, shifts, and strict budgets.
    Stage 3: Deterministic file & syntax guard (1 repair turn only if required file is missing or broken).
    """
    t0 = time.perf_counter()
    sub_results: list[tuple[str, RunResult]] = []
    req_files = _required_workspace_py_files(task)
    target_hint = f"`/workspace/{req_files[0]}`" if req_files else "`/workspace/solution.py`"

    # Stage 1: Generate baselines + 2-3 structurally distinct candidates + toy simulator + write initial winner.
    s1_prompt = (
        f"{task}\n\n"
        "[Stage 1: Generate & Simulate — concise thinking (<=500 tok), act via bash immediately]\n"
        "1. Write ONE self-contained simulator `/freehand/sim_bench.py` modeling the hard regimes described above "
        "(plus standard baselines and any strict budget/capacity/anti-cheat invariants).\n"
        "2. Implement and benchmark 2-3 structurally distinct novel candidate mechanisms (invert baseline assumptions "
        "or import cross-domain mechanisms) in `/freehand/sim_bench.py` and print a compact numeric leaderboard.\n"
        f"3. Immediately write the best-scoring candidate into {target_hint} and verify it imports cleanly and passes basic invariants.\n"
        "Finish Stage 1 with a brief 4-line summary of baseline scores, candidate scores, and the winning mechanism."
    )
    s1_res = runner._run_single_loop(
        s1_prompt,
        overlay=overlay,
        route_reason=f"{route_reason}|evolve_s1_sim",
        compute_tier="deep",
        caps=caps,
        session_dir=session_dir / "stage1_sim",
        max_turns_override=3,
        temperature_override=0.6,
        max_reasoning_chars_override=5_500,
        max_tokens_override=3584 if caps.kind == "ignis" else None,
    )
    sub_results.append(("stage1_sim", s1_res))

    # Copy Stage 1 simulator into Stage 2 /freehand/ so Stage 2 mutates directly instead of rewriting from scratch.
    s1_sim_file = session_dir / "stage1_sim" / "sim_bench.py"
    s2_dir = session_dir / "stage2_mutate"
    s2_dir.mkdir(parents=True, exist_ok=True)
    has_s1_sim = False
    if s1_sim_file.is_file():
        shutil.copy2(s1_sim_file, s2_dir / "sim_bench.py")
        has_s1_sim = True

    # Snapshot Stage 1 required files as a monotonic rollback anchor if Stage 2 introduces a runtime regression.
    s1_backup: dict[str, str] = {}
    for rel in req_files:
        fp = runner.config.workspace_dir / rel
        if fp.is_file():
            s1_backup[rel] = fp.read_text(encoding="utf-8", errors="ignore")

    # Read current candidate file snippet if created so Stage 2 sees exact code + Stage 1 metrics.
    cur_code_preview = s1_backup.get(req_files[0], "")[:3000] if req_files else ""

    # Stage 2: Adversarial Stress-Test & Targeted Mutation across harder/varied hidden regimes.
    sim_hint = (
        "Stage 1's simulator is already copied at `/freehand/sim_bench.py` — extend and run it directly via `bash`.\n"
        if has_s1_sim
        else ""
    )
    s2_prompt = (
        f"{task}\n\n"
        f"--- Stage 1 Simulation Summary ---\n{s1_res.final_answer[:1800]}\n\n"
        + (f"--- Current {target_hint} ---\n```python\n{cur_code_preview}\n```\n\n" if cur_code_preview else "")
        + "[Stage 2: Adversarial Mutation & Hardening — concise thinking (<=500 tok)]\n"
        + sim_hint
        + "1. Stress-test the current policy in `bash` against ADVERSARIAL hidden variations: different random seeds, "
        "stronger regime shifts/scans/rotations/bursts, both positive and negative perturbations, higher seasonal amplitude vs noise, tighter capacity/budget bounds, and cold-start invariants.\n"
        "2. Check BOTH precision and recall / worst-case margin: diagnose any failure mode (e.g. false positives on smooth waves, "
        "scan eviction of protected hot keys, premature local-minima trapping) and mutate the mechanism across 1-2 quick test cycles "
        "until it beats ALL baselines by a wide margin across every stress regime without regressing Stage 1 scores.\n"
        f"3. Write the final verified, clean, fast implementation to {target_hint} and confirm via `bash` that it passes every invariant and beats every baseline.\n"
        "Reply concisely with the final mechanism and verified benchmark margins."
    )
    s2_res = runner._run_single_loop(
        s2_prompt,
        overlay=overlay,
        route_reason=f"{route_reason}|evolve_s2_mutate",
        compute_tier="deep",
        caps=caps,
        session_dir=s2_dir,
        max_turns_override=4,
        temperature_override=0.45,
        max_reasoning_chars_override=5_500,
        max_tokens_override=4096 if caps.kind == "ignis" else None,
    )
    sub_results.append(("stage2_mutate", s2_res))
    final_res = s2_res

    # Stage 3: Deterministic runtime guard (compile + import + sim_bench smoke check) with forced bash repair & Stage 1 rollback.
    active_sim = (s2_dir / "sim_bench.py") if (s2_dir / "sim_bench.py").is_file() else (s1_sim_file if s1_sim_file.is_file() else None)
    ok_files, file_status = _verify_py_files_runtime(
        runner, overlay, session_dir, req_files, sim_script=active_sim
    )
    repaired = False
    rolled_back = False
    if not ok_files:
        repaired = True
        repair_prompt = (
            f"{task}\n\n"
            f"[Stage 3: Required File & Runtime Repair] Verification failed: {file_status}.\n"
            f"Stage 1 notes:\n{s1_res.final_answer[:900]}\n"
            f"Stage 2 notes:\n{s2_res.final_answer[:900]}\n\n"
            f"Thinking is disabled on Turn 1 and `bash` is required: immediately write a clean, working {target_hint} "
            f"via `cat <<'EOF' > {target_hint}` and run `python3 -m py_compile` to verify zero runtime errors."
        )
        s3_res = runner._run_single_loop(
            repair_prompt,
            overlay=overlay,
            route_reason=f"{route_reason}|evolve_s3_repair",
            compute_tier="deep",
            caps=caps,
            session_dir=session_dir / "stage3_repair",
            max_turns_override=2,
            temperature_override=0.25,
            max_reasoning_chars_override=3_500,
            force_tool_turn1=True,
            max_tokens_override=3072 if caps.kind == "ignis" else None,
        )
        sub_results.append(("stage3_repair", s3_res))
        final_res = s3_res
        ok_files, file_status = _verify_py_files_runtime(
            runner, overlay, session_dir, req_files, sim_script=active_sim
        )
        # Last-resort deterministic fallback: extract valid fenced Python block if file is still missing.
        if not ok_files and req_files and not (runner.config.workspace_dir / req_files[0]).is_file():
            for cand_txt in (s3_res.final_answer, s2_res.final_answer, s1_res.final_answer):
                blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cand_txt or "", flags=re.S | re.I)
                if not blocks:
                    continue
                code_cand = max(blocks, key=len).strip() + "\n"
                if "def " not in code_cand and "class " not in code_cand:
                    continue
                target_fp = runner.config.workspace_dir / req_files[0]
                target_fp.write_text(code_cand, encoding="utf-8")
                ok_fb, fb_status = _verify_py_files_runtime(
                    runner, overlay, session_dir, req_files, sim_script=None
                )
                if ok_fb:
                    ok_files = True
                    file_status = "recovered_from_code_block"
                    break
                target_fp.unlink(missing_ok=True)
        if not ok_files and s1_backup:
            for rel, content in s1_backup.items():
                (runner.config.workspace_dir / rel).write_text(content, encoding="utf-8")
            ok_rb, rb_status = _verify_py_files_runtime(runner, overlay, session_dir, req_files, sim_script=None)
            if ok_rb:
                rolled_back = True
                ok_files = True
                file_status = f"rolled_back_to_stage1({file_status})"

    return _aggregate_results(
        final_answer=final_res.final_answer,
        overlay=overlay,
        route_reason=route_reason,
        compute_tier="deep",
        caps=caps,
        session_dir=session_dir,
        sub_results=sub_results,
        deep_meta={
            "mode": "executable_evolution",
            "stages": len(sub_results),
            "repaired": repaired,
            "rolled_back": rolled_back,
            "file_check": file_status,
            "files_ok": ok_files,
        },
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
    """Evolutionary ideation: executable Generate-Simulate-Mutate for code tasks, 3-step Bisociation for text."""
    if is_executable_invention_task(task):
        return run_executable_evolution(runner, task, overlay, route_reason, caps, session_dir)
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
