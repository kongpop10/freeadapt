"""Paired GPQA-Diamond benchmark on live Ignis/Basalt: base:raw vs FreeAdapt Step 1+2.

Uses the exact stratified GPQA-Diamond ordering (seed=42) and answer extraction from alr_eval_gpqa.py.
Resumable per-question JSONL logging + GPU thermal guard + exact McNemar statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from freeadapt.deep import extract_mcq_choice
from freeadapt.engine import LocalEngineClient
from freeadapt.runner import FreeAdaptRunner, RunConfig

DEFAULT_GPQA_CSV = Path("/home/kongpop/AI/alr-dr/eval_data/gpqa/gpqa_diamond.csv")


def load_gpqa_stratified(csv_path: Path = DEFAULT_GPQA_CSV, seed: int = 42) -> list[dict[str, Any]]:
    with csv_path.open(newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))

    rng = random.Random(seed)
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for idx, r in enumerate(raw):
        choices = [
            (r["Correct Answer"].strip(), True),
            (r["Incorrect Answer 1"].strip(), False),
            (r["Incorrect Answer 2"].strip(), False),
            (r["Incorrect Answer 3"].strip(), False),
        ]
        rng.shuffle(choices)
        letters = ["A", "B", "C", "D"]
        gold = next(letters[i] for i, (_, is_ok) in enumerate(choices) if is_ok)
        prompt = (
            "Answer the following multiple-choice question. Think carefully step by step, "
            "then end your final answer with ONLY the single letter (A, B, C, or D) in the exact format: Answer: X\n\n"
            f"{r['Question'].strip()}\n\n"
            + "\n".join(f"{letters[i]}) {choices[i][0]}" for i in range(4))
        )
        dom = (r.get("High-level domain") or "Other").strip()
        by_dom.setdefault(dom, []).append(
            {
                "id": r.get("Record ID") or f"gpqa_{idx:03d}",
                "domain": dom,
                "subdomain": (r.get("Subdomain") or "").strip(),
                "gold": gold,
                "prompt": prompt,
            }
        )

    for dom in by_dom:
        rng.shuffle(by_dom[dom])

    total = sum(len(v) for v in by_dom.values())
    doms = sorted(by_dom.keys())
    pos = {d: 0 for d in doms}
    ordered: list[dict[str, Any]] = []
    for step in range(total):
        best_d = max(
            (d for d in doms if pos[d] < len(by_dom[d])),
            key=lambda d: (len(by_dom[d]) * (step + 1) / total) - pos[d],
        )
        ordered.append(by_dom[best_d][pos[best_d]])
        pos[best_d] += 1
    return ordered


def read_gpu_temp() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def thermal_guard(max_temp: int, cooldown: float) -> int | None:
    if cooldown > 0:
        time.sleep(cooldown)
    t = read_gpu_temp()
    if max_temp <= 0 or t is None or t < max_temp:
        return t
    while t is not None and t >= max_temp - 3:
        time.sleep(2.5)
        t = read_gpu_temp()
    return t


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * p)


def run_raw_one(
    client: LocalEngineClient,
    item: dict[str, Any],
    *,
    max_tokens: int | None = None,
    wsp_scale: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": item["prompt"]}],
    }
    if max_tokens is not None and max_tokens > 0:
        payload["max_tokens"] = max_tokens
    if wsp_scale is not None:
        payload["wsp_scale"] = wsp_scale
    res = client.stream_chat(payload, session_id=f"gpqa-raw-{item['id']}")
    elapsed = time.perf_counter() - t0
    pred = extract_mcq_choice(res.content)
    return {
        "id": item["id"],
        "domain": item["domain"],
        "gold": item["gold"],
        "pred": pred,
        "passed": pred == item["gold"],
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "reasoning_tokens": res.reasoning_tokens,
        "wall_s": round(elapsed, 2),
        "finish_reason": res.finish_reason,
        "answer_preview": (res.content or "").strip()[:120],
    }


def run_freeadapt_one(
    base_url: str,
    item: dict[str, Any],
    *,
    max_reasoning_chars: int,
    deep_mode: bool,
    forced_overlay: str | None = None,
    wsp_scale: float | None = None,
    traj_out: Path | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="fa_gpqa_") as td:
        ws = Path(td)
        cfg = RunConfig(
            base_url=base_url,
            workspace_dir=ws,
            forced_overlay=forced_overlay,
            max_turns=6,
            use_bwrap=True,
            cot_breaker=True,
            max_reasoning_chars=max_reasoning_chars,
            deep_mode=deep_mode,
            wsp_scale=wsp_scale,
        )
        res = FreeAdaptRunner(cfg).run(item["prompt"])
        pred = extract_mcq_choice(res.final_answer)
        traj = json.loads(res.trajectory_path.read_text(encoding="utf-8"))
        if traj_out is not None:
            traj_out.parent.mkdir(parents=True, exist_ok=True)
            traj_out.write_text(json.dumps(traj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        deep_meta = traj.get("deep_meta") or {}
        breaker_hits = [
            tm["cot_breaker_reason"]
            for tm in res.turn_metrics
            if tm.get("cot_breaker_reason")
        ]
        tool_calls = sum(int(tm.get("tool_calls") or 0) for tm in res.turn_metrics)
        return {
            "id": item["id"],
            "domain": item["domain"],
            "gold": item["gold"],
            "pred": pred,
            "passed": pred == item["gold"],
            "overlay": res.overlay_name,
            "tier": res.compute_tier,
            "turns": res.turns,
            "tool_calls": tool_calls,
            "escalated": bool(deep_meta.get("escalated", False)),
            "escalation_reason": deep_meta.get("escalation_reason"),
            "resolution": deep_meta.get("resolution"),
            "breaker_hits": breaker_hits,
            "prompt_tokens": res.total_prompt_tokens,
            "cached_tokens": res.total_cached_tokens,
            "completion_tokens": res.total_completion_tokens,
            "wall_s": round(res.elapsed_s, 2),
            "answer_preview": (res.final_answer or "").strip()[:120],
        }


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    walls = sorted(r["wall_s"] for r in rows)
    med_w = walls[n // 2] if n else 0.0
    by_dom: dict[str, Any] = {}
    for dom in sorted({r["domain"] for r in rows}):
        sub = [r for r in rows if r["domain"] == dom]
        dp = sum(1 for r in sub if r["passed"])
        by_dom[dom] = {
            "pass": dp,
            "n": len(sub),
            "pct": round(100.0 * dp / len(sub), 1),
            "wall_s": round(sum(r["wall_s"] for r in sub), 1),
            "out_tok": sum(r["completion_tokens"] for r in sub),
        }
    return {
        "n": n,
        "pass": passed,
        "pass_pct": round(100.0 * passed / max(1, n), 1),
        "total_wall_s": round(sum(r["wall_s"] for r in rows), 1),
        "median_wall_s": round(med_w, 2),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
        "unparsed": sum(1 for r in rows if r["pred"] is None),
        "escalated": sum(1 for r in rows if r.get("escalated")),
        "breaker_tripped": sum(1 for r in rows if r.get("breaker_hits")),
        "tool_used": sum(1 for r in rows if (r.get("tool_calls") or 0) > 0),
        "by_domain": by_dom,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired GPQA-Diamond benchmark for FreeAdapt Step 1+2")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--csv", type=Path, default=DEFAULT_GPQA_CSV)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-reasoning-chars", type=int, default=15_000)
    parser.add_argument("--raw-max-tokens", type=int, default=6144, help="Safety cap on raw arm to prevent 262K infinite loops")
    parser.add_argument("--cooldown", type=float, default=2.0)
    parser.add_argument("--max-gpu-temp", type=int, default=76)
    parser.add_argument("--wsp-scale", type=float, default=None, help="Per-request Ignis WSP scale for FreeAdapt arms")
    parser.add_argument("--raw-wsp-scale", type=float, default=None, help="Per-request Ignis WSP scale for raw arm")
    parser.add_argument("--domain", default=None, help="Filter to a single domain (e.g. Chemistry, Physics, Biology)")
    parser.add_argument("--save-trajs", action="store_true", help="Save per-question trajectories under out-dir/trajs/")
    parser.add_argument("--arms", default="raw,step12", help="Comma-separated arms: raw,step12,step1_only")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = load_gpqa_stratified(args.csv, seed=args.seed)[: args.n]
    if args.domain:
        dom_low = args.domain.strip().lower()
        items = [it for it in items if it["domain"].lower() == dom_low]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    client = LocalEngineClient(args.base_url)
    caps = client.discover()
    print(f"[gpqa] model={caps.model_id} kind={caps.kind} n={len(items)} arms={arms}", flush=True)

    all_rows: dict[str, list[dict[str, Any]]] = {}
    try:
        for arm in arms:
            jsonl_path = args.out_dir / f"{arm}.jsonl"
            done: dict[str, dict[str, Any]] = {}
            if jsonl_path.is_file():
                for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        rec = json.loads(ln)
                        done[rec["id"]] = rec
            print(f"\n=== ARM {arm} ({len(done)}/{len(items)} cached) ===", flush=True)
            with jsonl_path.open("a", encoding="utf-8") as fh:
                for idx, it in enumerate(items, 1):
                    if it["id"] in done:
                        continue
                    temp = thermal_guard(args.max_gpu_temp, args.cooldown)
                    if arm == "raw":
                        rec = run_raw_one(
                            client,
                            it,
                            max_tokens=args.raw_max_tokens,
                            wsp_scale=args.raw_wsp_scale,
                        )
                    elif arm == "step12":
                        rec = run_freeadapt_one(
                            args.base_url,
                            it,
                            max_reasoning_chars=args.max_reasoning_chars,
                            deep_mode=True,
                            wsp_scale=args.wsp_scale,
                            traj_out=(args.out_dir / "trajs" / f"{arm}_{it['id']}.json") if args.save_trajs else None,
                        )
                    elif arm == "step1_only":
                        rec = run_freeadapt_one(
                            args.base_url,
                            it,
                            max_reasoning_chars=args.max_reasoning_chars,
                            deep_mode=False,
                            wsp_scale=args.wsp_scale,
                            traj_out=(args.out_dir / "trajs" / f"{arm}_{it['id']}.json") if args.save_trajs else None,
                        )
                    else:
                        raise ValueError(f"Unknown arm: {arm}")
                    rec["gpu_temp_c"] = temp
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    done[it["id"]] = rec
                    cur_ok = sum(1 for x in items if x["id"] in done and done[x["id"]]["passed"])
                    cur_n = sum(1 for x in items if x["id"] in done)
                    extra = ""
                    if arm != "raw":
                        extra = (
                            f" esc={int(rec['escalated'])}"
                            f" res={rec.get('resolution') or 'fast'}"
                            f" brk={len(rec.get('breaker_hits') or [])}"
                            f" tc={rec.get('tool_calls', 0)}"
                        )
                    print(
                        f"  [{arm:10s} {cur_n:2d}/{len(items)}] {it['domain'][:4]} "
                        f"{'PASS' if rec['passed'] else 'FAIL'} ({rec['pred'] or '?'}/{rec['gold']}) "
                        f"out={rec['completion_tokens']:4d} wall={rec['wall_s']:5.1f}s T={temp}C{extra} "
                        f"| cum={cur_ok}/{cur_n} ({100.0*cur_ok/cur_n:.1f}%)",
                        flush=True,
                    )
            all_rows[arm] = [done[it["id"]] for it in items]
    finally:
        client.close()

    summary: dict[str, Any] = {
        "model_id": caps.model_id,
        "engine_kind": caps.kind,
        "n": len(items),
        "arms": {arm: summarize_arm(rows) for arm, rows in all_rows.items()},
        "paired": {},
    }
    if "raw" in all_rows:
        ref = all_rows["raw"]
        for arm, cand in all_rows.items():
            if arm == "raw":
                continue
            wins = sum(1 for r, c in zip(ref, cand) if not r["passed"] and c["passed"])
            losses = sum(1 for r, c in zip(ref, cand) if r["passed"] and not c["passed"])
            rw = sum(r["wall_s"] for r in ref)
            cw = sum(c["wall_s"] for c in cand)
            rt = sum(r["completion_tokens"] for r in ref)
            ct = sum(c["completion_tokens"] for c in cand)
            summary["paired"][f"{arm}_vs_raw"] = {
                "wins": wins,
                "losses": losses,
                "mcnemar_p": round(mcnemar_exact_p(wins, losses), 4),
                "wall_speedup_x": round(rw / max(cw, 1e-6), 2),
                "out_tok_delta_pct": round(100.0 * (ct - rt) / max(rt, 1), 1),
            }

    out_summary = args.out_dir / "summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
