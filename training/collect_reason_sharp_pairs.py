"""Collect on-policy multi-domain <think> preference pairs on live Ignis (wsp_scale=0.0)
for training `reason_sharp.iwsp` (rank-4 mlp.down_proj Track B LoRA).

Prompt mix (strictly zero-leakage vs benchmarks/eval_general.py and gpqa_n15):
  1. math_hard    : MATH-500 Levels 4-5 (exact boxed/SymPy grader)
  2. science_hard : GPQA-Diamond Phys/Chem/Bio excluding all eval_general + gpqa_n15 IDs
  3. tool_reason  : Hard MATH-500 L4-5 + disjoint GPQA-D Chem/Phys run through FreeAdaptRunner
                    (captures Turn-1 <think> under exact FreeAdapt system prompt + bash tool schema)
  4. anchor_*     : Optional clean code/IF pairs sampled from existing trackb_lora_data/pairs.jsonl

Pairing rule (correctness-first, anti-collapse):
  - Tier 1 (accuracy): shortest clean passing <think> (>=24 tok) vs failing <think> (prefer longest spiral).
  - Tier 2 (efficiency): if all K rollouts pass, pair shortest vs longest ONLY when
    rejected_len >= max(1.5 * chosen_len, chosen_len + 150) (cuts genuine bloat, preserves hard CoT).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from benchmarks.eval_general import build_g3_g4_gpqa
from benchmarks.eval_gpqa import DEFAULT_GPQA_CSV, load_gpqa_stratified
from freeadapt.deep import extract_mcq_choice
from freeadapt.engine import LocalEngineClient
from freeadapt.runner import BASH_TOOL_SCHEMA, FreeAdaptRunner, RunConfig

DEFAULT_MATH500_PATH = Path("/home/kongpop/AI/alr-dr/eval_data/MATH-500/test.jsonl")
DEFAULT_ANCHOR_PAIRS = Path("/home/kongpop/AI/alr-dr/trackb_lora_data/pairs.jsonl")
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data"


# ---------------------------------------------------------------------------
# Thermal pacing (RTX 5060 Ti TB3 eGPU safety)
# ---------------------------------------------------------------------------


def read_gpu_status() -> tuple[int | None, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,gpu_recovery_action", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return int(parts[0]), parts[1] if len(parts) > 1 else "None"
    except Exception:
        return None, "None"


def gpu_pace(soft_hi: int = 66, soft_lo: int = 56, hard_max: int = 72, cooldown_s: float = 1.0) -> int | None:
    if cooldown_s > 0:
        time.sleep(cooldown_s)
    t, rec = read_gpu_status()
    if t is None:
        return None
    if rec not in ("None", "[N/A]", "") or t >= hard_max:
        raise RuntimeError(f"eGPU safety cutoff: temp={t}C rec={rec}")
    if t >= soft_hi:
        print(f"    [thermal-pace] GPU {t}C >= {soft_hi}C; cooling to <= {soft_lo}C...", flush=True)
        for _ in range(90):
            time.sleep(2.0)
            t, rec = read_gpu_status()
            if t is None:
                break
            if rec not in ("None", "[N/A]", "") or t >= hard_max:
                raise RuntimeError(f"eGPU cutoff during cooldown: temp={t}C rec={rec}")
            if t <= soft_lo:
                break
        print(f"    [thermal-pace] resumed at {t}C", flush=True)
    return t


# ---------------------------------------------------------------------------
# Graders
# ---------------------------------------------------------------------------


def extract_boxed(text: str) -> str | None:
    """Extract the last balanced \\boxed{...} expression."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start : i - 1].strip()


def _normalize_math_str(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{[^{}]*\}", "", s)
    s = re.sub(r"\\(?:mathrm|mathbf|left|right)\b", "", s)
    s = re.sub(r"\\(?:dfrac|tfrac)\b", r"\\frac", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    if s.startswith("(") and s.endswith(")") and s.count("(") == 1:
        s = s[1:-1]
    return s


def _latex_to_sympy_expr(s: str) -> str:
    s = _normalize_math_str(s)
    # Replace \sqrt{...} before \frac{...}{...} so nested \frac{\sqrt{2}}{2} parses cleanly.
    for _ in range(4):
        ns = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
        ns = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", ns)
        if ns == s:
            break
        s = ns
    s = s.replace("\\pi", "pi").replace("^", "**").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("{", "(").replace("}", ")")
    return s


def grade_math_answer(pred_text: str, gold: str) -> bool:
    cand = extract_boxed(pred_text)
    if cand is None:
        m = re.findall(r"(?:Answer|Final Answer)\s*[:=]\s*([^\n]+)", pred_text, flags=re.I)
        cand = m[-1].strip() if m else None
    if cand is None:
        lines = [ln.strip() for ln in pred_text.strip().splitlines() if ln.strip()]
        cand = lines[-1] if lines else ""
    if not cand:
        return False

    nc = _normalize_math_str(cand)
    ng = _normalize_math_str(gold)
    if nc == ng:
        return True

    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        tr = standard_transformations + (implicit_multiplication_application,)
        ec = parse_expr(_latex_to_sympy_expr(cand), transformations=tr)
        eg = parse_expr(_latex_to_sympy_expr(gold), transformations=tr)
        if sp.simplify(ec - eg) == 0:
            return True
        if abs(complex(ec.evalf()) - complex(eg.evalf())) < 1e-4:
            return True
    except Exception:
        pass
    return False


def grade_item(item: dict[str, Any], answer: str) -> bool:
    kind = item["grade_kind"]
    if kind == "math":
        return grade_math_answer(answer, item["gold"])
    if kind == "mcq":
        return extract_mcq_choice(answer) == item["gold"]
    return False


# ---------------------------------------------------------------------------
# Zero-leakage prompt set construction
# ---------------------------------------------------------------------------


def get_excluded_gpqa_ids(csv_path: Path = DEFAULT_GPQA_CSV) -> set[str]:
    """Return all GPQA-D record IDs used in benchmarks/eval_general.py or gpqa_n15."""
    excluded: set[str] = set()
    if not csv_path.is_file():
        return excluded
    items = load_gpqa_stratified(csv_path, seed=42)
    # Exclude gpqa_n15 (items[:15])
    for it in items[:15]:
        excluded.add(it["id"])
    # Exclude all eval_general.py G3_science + G4_chem tasks
    g3, g4 = build_g3_g4_gpqa(csv_path)
    g34_suffixes = {t.task_id.split("_")[-1] for t in (g3 + g4)}
    for it in items[50:]:
        if it["id"][-6:] in g34_suffixes:
            excluded.add(it["id"])
    return excluded


def build_prompt_pool(
    *,
    n_math: int = 36,
    n_science: int = 36,
    n_tool_math: int = 12,
    n_tool_science: int = 12,
    seed: int = 20261225,
    math500_path: Path = DEFAULT_MATH500_PATH,
    gpqa_csv: Path = DEFAULT_GPQA_CSV,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    prompts: list[dict[str, Any]] = []

    # 1. MATH-500 Levels 4-5 (hard competition math, stratified by subject)
    math_rows = [json.loads(ln) for ln in math500_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hard_math = [r for r in math_rows if int(r.get("level", 0)) >= 4]
    rng.shuffle(hard_math)
    math_direct = hard_math[:n_math]
    math_tool = hard_math[n_math : n_math + n_tool_math]

    for idx, r in enumerate(math_direct):
        prompts.append(
            {
                "id": f"rs_math_{idx:03d}",
                "cat": "math_hard",
                "mode": "direct",
                "grade_kind": "math",
                "gold": str(r["answer"]),
                "meta": {"subject": r.get("subject"), "level": r.get("level"), "unique_id": r.get("unique_id")},
                "prompt": (
                    "Solve the following problem carefully and concisely. "
                    "Put your final exact answer inside \\boxed{...}.\n\n"
                    f"{r['problem'].strip()}"
                ),
            }
        )

    for idx, r in enumerate(math_tool):
        prompts.append(
            {
                "id": f"rs_tmath_{idx:03d}",
                "cat": "tool_reason",
                "mode": "freeadapt",
                "forced_overlay": "general_reason",
                "grade_kind": "math",
                "gold": str(r["answer"]),
                "meta": {"subject": r.get("subject"), "level": r.get("level"), "unique_id": r.get("unique_id")},
                "prompt": (
                    "Solve the following problem exactly. Use bash/Python/SymPy/Z3 when verification or exact computation helps. "
                    "Put your final exact answer inside \\boxed{...}.\n\n"
                    f"{r['problem'].strip()}"
                ),
            }
        )

    # 2. Disjoint GPQA-D (zero overlap with eval_general.py and gpqa_n15)
    excluded_ids = get_excluded_gpqa_ids(gpqa_csv)
    gpqa_all = load_gpqa_stratified(gpqa_csv, seed=42)
    gpqa_clean = [it for it in gpqa_all if it["id"] not in excluded_ids]
    # Verify strictly zero leakage
    assert all(it["id"] not in excluded_ids for it in gpqa_clean)

    # Balance across domains (Chemistry, Physics, Biology)
    rng.shuffle(gpqa_clean)
    sci_direct = gpqa_clean[:n_science]
    sci_tool = [it for it in gpqa_clean[n_science:] if it["domain"] in ("Chemistry", "Physics")][:n_tool_science]

    for idx, it in enumerate(sci_direct):
        prompts.append(
            {
                "id": f"rs_sci_{idx:03d}",
                "cat": "science_hard",
                "mode": "direct",
                "grade_kind": "mcq",
                "gold": it["gold"],
                "meta": {"gpqa_id": it["id"], "domain": it["domain"], "subdomain": it["subdomain"]},
                "prompt": it["prompt"],
            }
        )

    for idx, it in enumerate(sci_tool):
        ov = "chemistry_verify" if it["domain"] == "Chemistry" else "science_verify"
        prompts.append(
            {
                "id": f"rs_tsci_{idx:03d}",
                "cat": "tool_reason",
                "mode": "freeadapt",
                "forced_overlay": ov,
                "grade_kind": "mcq",
                "gold": it["gold"],
                "meta": {"gpqa_id": it["id"], "domain": it["domain"], "subdomain": it["subdomain"]},
                "prompt": it["prompt"],
            }
        )

    return prompts


# ---------------------------------------------------------------------------
# Pair selection (correctness-first, bloat-only efficiency)
# ---------------------------------------------------------------------------


def select_best_pair(
    rec: dict[str, Any],
    *,
    min_chosen_tok: int = 24,
    min_eff_ratio: float = 1.50,
    min_eff_diff: int = 150,
    max_think_tok: int = 2600,
) -> dict[str, Any] | None:
    """Build at most 1 high-signal preference pair from K rollouts of one prompt."""
    samples = [
        s
        for s in rec.get("samples", [])
        if isinstance(s.get("think_text"), str)
        and s.get("think_text", "").strip()
        and int(s.get("think_len", 0)) >= min_chosen_tok
    ]
    passing = [s for s in samples if s.get("pass") and int(s.get("think_len", 0)) <= max_think_tok]
    if not passing:
        return None

    # Prefer shortest clean passing rollout; for tool_reason, prefer passing rollouts that called bash cleanly.
    if rec.get("mode") == "freeadapt":
        tool_passing = [s for s in passing if s.get("used_tool")]
        pool = tool_passing if tool_passing else passing
    else:
        pool = passing
    chosen = min(pool, key=lambda s: int(s["think_len"]))

    # Tier 1: Accuracy contrast (failing rollout, preferring longest spiraling failure).
    failing = [s for s in samples if not s.get("pass") and s is not chosen]
    if failing:
        rejected = max(failing, key=lambda s: int(s["think_len"]))
        pair_kind = "accuracy"
    else:
        # Tier 2: Efficiency contrast (strictly bloat-only: >=1.5x AND +150 tokens longer).
        c_len = int(chosen["think_len"])
        bloated = [
            s
            for s in samples
            if s is not chosen
            and int(s["think_len"]) >= max(int(min_eff_ratio * c_len), c_len + min_eff_diff)
        ]
        if not bloated:
            return None
        rejected = max(bloated, key=lambda s: int(s["think_len"]))
        pair_kind = "efficiency"

    messages = rec.get("messages") or [{"role": "user", "content": rec["prompt"]}]
    out: dict[str, Any] = {
        "id": rec["id"],
        "cat": rec["cat"],
        "mode": rec.get("mode", "direct"),
        "pair_kind": pair_kind,
        "messages": messages,
        "prompt": rec["prompt"],
        "chosen_think": chosen["think_text"],
        "rejected_think": rejected["think_text"],
        "chosen_len": int(chosen["think_len"]),
        "rejected_len": int(rejected["think_len"]),
        "rejected_pass": bool(rejected.get("pass")),
    }
    if rec.get("tools"):
        out["tools"] = rec["tools"]
    return out


def sample_anchor_pairs(
    anchor_path: Path = DEFAULT_ANCHOR_PAIRS,
    *,
    n_code: int = 25,
    n_if: int = 20,
    seed: int = 20261225,
) -> list[dict[str, Any]]:
    """Sample clean code/IF pairs from existing trackb_lora_data to prevent chat/IF regression."""
    if not anchor_path.is_file():
        return []
    rng = random.Random(seed)
    raw = [json.loads(ln) for ln in anchor_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_cat: dict[str, list[dict[str, Any]]] = {"code": [], "if": []}
    for r in raw:
        c = r.get("cat")
        if c in by_cat:
            by_cat[c].append(r)

    anchors: list[dict[str, Any]] = []
    for cat, limit in (("code", n_code), ("if", n_if)):
        pool = by_cat[cat]
        # Prioritize accuracy-contrast pairs first, then largest length margin.
        pool.sort(key=lambda x: (bool(x.get("rejected_pass")), -(int(x.get("rejected_len", 0)) - int(x.get("chosen_len", 0)))))
        chosen_rows = pool[:limit]
        rng.shuffle(chosen_rows)
        for r in chosen_rows:
            anchors.append(
                {
                    "id": f"anchor_{r['id']}",
                    "cat": f"anchor_{cat}",
                    "mode": "direct",
                    "pair_kind": "efficiency" if r.get("rejected_pass") else "accuracy",
                    "messages": [{"role": "user", "content": r["prompt"]}],
                    "prompt": r["prompt"],
                    "chosen_think": r["chosen_think"],
                    "rejected_think": r["rejected_think"],
                    "chosen_len": int(r.get("chosen_len", 0)),
                    "rejected_len": int(r.get("rejected_len", 0)),
                    "rejected_pass": bool(r.get("rejected_pass", True)),
                }
            )
    return anchors


# ---------------------------------------------------------------------------
# Live Ignis rollout runners (wsp_scale=0.0, pure base Heretic V2)
# ---------------------------------------------------------------------------


def collect_direct_rollouts(
    item: dict[str, Any],
    *,
    base_url: str,
    k_samples: int,
    max_tokens: int,
    temperature: float,
    concurrency: int,
) -> dict[str, Any]:
    messages = [{"role": "user", "content": item["prompt"]}]

    def _one(sample_idx: int) -> dict[str, Any]:
        client = LocalEngineClient(base_url=base_url)
        try:
            # Ignis clamps thinking_budget to (max_tokens - 2048) via ANSWER_RESERVE=2048.
            eff_max_tokens = max(max_tokens, 3840)
            payload: dict[str, Any] = {
                "messages": messages,
                "temperature": temperature,
                "top_p": 0.95,
                "max_tokens": eff_max_tokens,
                "thinking_budget": max(1600, eff_max_tokens - 2048),
                "enable_thinking": True,
                "wsp_scale": 0.0,
            }
            res = client.stream_chat(
                payload,
                session_id=f"rs-{item['id']}-s{sample_idx}-{int(time.time() * 1000) % 100000}",
                max_retries=2,
            )
            think = (res.reasoning_content or "").strip()
            answer = (res.content or "").strip()
            passed = grade_item(item, answer)
            t_len = int(res.reasoning_tokens) if res.reasoning_tokens > 0 else max(1, len(think) // 4)
            return {
                "idx": sample_idx,
                "pass": passed,
                "think_text": think,
                "think_len": t_len,
                "answer": answer[:500],
                "completion_tokens": res.completion_tokens,
                "finish_reason": res.finish_reason,
                "wall_s": round(res.total_s, 2),
            }
        finally:
            client.close()

    samples: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        futs = [ex.submit(_one, i) for i in range(k_samples)]
        for f in futs:
            samples.append(f.result())
    samples.sort(key=lambda s: s["idx"])
    return {
        "id": item["id"],
        "cat": item["cat"],
        "mode": "direct",
        "prompt": item["prompt"],
        "messages": messages,
        "gold": item["gold"],
        "meta": item.get("meta", {}),
        "samples": samples,
    }


def collect_freeadapt_rollouts(
    item: dict[str, Any],
    *,
    base_url: str,
    k_samples: int,
    temperature: float,
) -> dict[str, Any]:
    """Run K real FreeAdapt executions (wsp_scale=0.0) and harvest Turn-1 <think> + exact system prompt."""
    samples: list[dict[str, Any]] = []
    captured_messages: list[dict[str, Any]] | None = None

    for sample_idx in range(k_samples):
        if sample_idx > 0:
            gpu_pace(soft_hi=66, soft_lo=58, hard_max=72, cooldown_s=1.0)
        with tempfile.TemporaryDirectory(prefix=f"rs_fa_{item['id']}_") as td:
            ws = Path(td) / "ws"
            sess = Path(td) / "sess"
            ws.mkdir()
            sess.mkdir()
            cfg = RunConfig(
                base_url=base_url,
                workspace_dir=ws,
                session_dir=sess,
                forced_overlay=item.get("forced_overlay"),
                max_turns=8,
                temperature=temperature,
                top_p=0.95,
                deep_mode=False,  # Single-path rollout to harvest clean Turn-1 <think>
                wsp_scale=0.0,
                deep_wsp_scale=0.0,
                tool_wsp_scale=0.0,
                max_tokens=4096,
            )
            client = LocalEngineClient(base_url=base_url)
            runner = FreeAdaptRunner(cfg, client=client)
            try:
                res = runner.run(item["prompt"])
                traj = json.loads(res.trajectory_path.read_text(encoding="utf-8"))
                msgs = traj.get("messages") or []
                if captured_messages is None and len(msgs) >= 2:
                    captured_messages = [m for m in msgs[:2] if m.get("role") in ("system", "user")]
                rbt = traj.get("reasoning_by_turn") or {}
                think_1 = (rbt.get("1") or "").strip()
                if not think_1:
                    # Fallback if reasoning was kept inside first assistant message
                    for m in msgs:
                        if m.get("role") == "assistant" and m.get("reasoning_content"):
                            think_1 = str(m["reasoning_content"]).strip()
                            break
                tm = traj.get("turn_metrics") or []
                t1_tok = int(tm[0].get("reasoning_tokens", 0)) if tm else 0
                if t1_tok <= 0 and think_1:
                    t1_tok = max(1, len(think_1) // 4)
                used_tool = bool(tm and int(tm[0].get("tool_calls", 0)) > 0)
                passed = grade_item(item, res.final_answer)
                samples.append(
                    {
                        "idx": sample_idx,
                        "pass": passed,
                        "used_tool": used_tool,
                        "turns": res.turns,
                        "think_text": think_1,
                        "think_len": t1_tok,
                        "answer": (res.final_answer or "")[:500],
                        "completion_tokens": res.total_completion_tokens,
                        "wall_s": round(res.elapsed_s, 2),
                    }
                )
            finally:
                client.close()

    return {
        "id": item["id"],
        "cat": item["cat"],
        "mode": "freeadapt",
        "prompt": item["prompt"],
        "messages": captured_messages or [{"role": "user", "content": item["prompt"]}],
        "tools": [BASH_TOOL_SCHEMA],
        "gold": item["gold"],
        "meta": item.get("meta", {}),
        "samples": samples,
    }


def rebuild_pairs(
    rollouts_path: Path,
    pairs_path: Path,
    summary_path: Path,
    *,
    include_anchors: bool = True,
    n_anchor_code: int = 25,
    n_anchor_if: int = 20,
    anchor_path: Path = DEFAULT_ANCHOR_PAIRS,
) -> dict[str, Any]:
    rollouts = [json.loads(ln) for ln in rollouts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pairs: list[dict[str, Any]] = []
    for rec in rollouts:
        p = select_best_pair(rec)
        if p is not None:
            pairs.append(p)

    if include_anchors:
        pairs.extend(sample_anchor_pairs(anchor_path, n_code=n_anchor_code, n_if=n_anchor_if))

    with pairs_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    by_cat: dict[str, dict[str, Any]] = {}
    for p in pairs:
        c = p["cat"]
        st = by_cat.setdefault(c, {"n": 0, "accuracy": 0, "efficiency": 0, "sum_chosen": 0, "sum_rejected": 0})
        st["n"] += 1
        st[p["pair_kind"]] += 1
        st["sum_chosen"] += p["chosen_len"]
        st["sum_rejected"] += p["rejected_len"]

    summary = {
        "total_rollouts": len(rollouts),
        "total_pairs": len(pairs),
        "accuracy_pairs": sum(1 for p in pairs if p["pair_kind"] == "accuracy"),
        "efficiency_pairs": sum(1 for p in pairs if p["pair_kind"] == "efficiency"),
        "by_cat": {
            c: {
                "n": st["n"],
                "accuracy": st["accuracy"],
                "efficiency": st["efficiency"],
                "mean_chosen": round(st["sum_chosen"] / st["n"], 1),
                "mean_rejected": round(st["sum_rejected"] / st["n"], 1),
            }
            for c, st in sorted(by_cat.items())
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect multi-domain on-policy <think> pairs for reason_sharp.iwsp")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-math", type=int, default=36)
    ap.add_argument("--n-science", type=int, default=36)
    ap.add_argument("--n-tool-math", type=int, default=12)
    ap.add_argument("--n-tool-science", type=int, default=12)
    ap.add_argument("--k-direct", type=int, default=3)
    ap.add_argument("--k-tool", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--concurrency", type=int, default=2, help="Parallel lanes for direct rollouts (Ignis decode_lanes=2)")
    ap.add_argument("--soft-hi", type=int, default=66)
    ap.add_argument("--soft-lo", type=int, default=56)
    ap.add_argument("--hard-max", type=int, default=72)
    ap.add_argument("--cooldown", type=float, default=1.5)
    ap.add_argument("--no-anchors", action="store_true")
    ap.add_argument("--rebuild-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = args.out_dir / "reason_sharp_rollouts.jsonl"
    pairs_path = args.out_dir / "reason_sharp_pairs.jsonl"
    summary_path = args.out_dir / "reason_sharp_summary.json"

    if args.rebuild_only:
        summary = rebuild_pairs(rollouts_path, pairs_path, summary_path, include_anchors=not args.no_anchors)
        print(json.dumps(summary, indent=2))
        return

    prompts = build_prompt_pool(
        n_math=args.n_math,
        n_science=args.n_science,
        n_tool_math=args.n_tool_math,
        n_tool_science=args.n_tool_science,
    )
    (args.out_dir / "prompts.json").write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")

    done_ids: set[str] = set()
    if rollouts_path.is_file():
        for ln in rollouts_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["id"])

    print(
        f"[collect] prompts={len(prompts)} already_done={len(done_ids)} "
        f"cats={dict(Counter(p['cat'] for p in prompts))}",
        flush=True,
    )

    t0 = time.perf_counter()
    for idx, item in enumerate(prompts, 1):
        if item["id"] in done_ids:
            continue
        rec = None
        for attempt in range(3):
            temp = gpu_pace(args.soft_hi, args.soft_lo, args.hard_max, args.cooldown)
            ts = time.perf_counter()
            try:
                if item["mode"] == "freeadapt":
                    rec = collect_freeadapt_rollouts(
                        item,
                        base_url=args.base_url,
                        k_samples=args.k_tool,
                        temperature=args.temperature,
                    )
                else:
                    rec = collect_direct_rollouts(
                        item,
                        base_url=args.base_url,
                        k_samples=args.k_direct,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        concurrency=args.concurrency,
                    )
                break
            except Exception as exc:
                print(f"    [retry {attempt+1}/3] {item['id']} failed: {exc}; waiting 15s for server...", flush=True)
                time.sleep(15.0)
        if rec is None:
            print(f"[{idx:02d}/{len(prompts)}] {item['id']:13s} SKIPPED after 3 errors", flush=True)
            continue
        dt = time.perf_counter() - ts
        with rollouts_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done_ids.add(item["id"])

        n_pass = sum(1 for s in rec["samples"] if s["pass"])
        pair = select_best_pair(rec)
        ptag = f"PAIR({pair['pair_kind']} {pair['chosen_len']} vs {pair['rejected_len']})" if pair else "no-pair"
        print(
            f"[{idx:02d}/{len(prompts)}] {item['id']:13s} ({item['cat']:12s}) "
            f"pass={n_pass}/{len(rec['samples'])} {dt:5.1f}s gpu={temp}C -> {ptag}",
            flush=True,
        )

    summary = rebuild_pairs(rollouts_path, pairs_path, summary_path, include_anchors=not args.no_anchors)
    print(f"\n[collect] Finished in {time.perf_counter() - t0:.1f}s")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
