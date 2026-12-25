"""Compare Ignis Track B .iwsp adapters on benchmarks/eval_general.py with McNemar stats.

Runs benchmarks/eval_general.py under a specified adapter label and `wsp_scale`, or compares two
completed summary/freeadapt JSONL directories (e.g., stock `wsp_scale=0.0` vs `reason_sharp.iwsp`)
to produce a clear GO/NO-GO verdict before patching Ignis for 2-slot `wsp_adapter` selection.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def load_run_rows(run_dir: Path, filename: str = "freeadapt.jsonl") -> dict[str, dict[str, Any]]:
    path = run_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    rows: dict[str, dict[str, Any]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            rows[r["task_id"]] = r
    return rows


def compare_runs(base_dir: Path, cand_dir: Path, filename: str = "freeadapt.jsonl") -> dict[str, Any]:
    base = load_run_rows(base_dir, filename)
    cand = load_run_rows(cand_dir, filename)
    shared = sorted(set(base) & set(cand))
    if not shared:
        raise ValueError("No overlapping task_ids between runs")

    b_pass = c_pass = both = gained = lost = 0
    b_time = c_time = 0.0
    b_out = c_out = 0
    by_track: dict[str, dict[str, Any]] = {}
    flips: list[dict[str, Any]] = []

    for tid in shared:
        rb, rc = base[tid], cand[tid]
        pb, pc = bool(rb["passed"]), bool(rc["passed"])
        b_pass += int(pb)
        c_pass += int(pc)
        if pb and pc:
            both += 1
        elif (not pb) and pc:
            gained += 1
            flips.append({"task_id": tid, "track": rc["track"], "flip": "FAIL->PASS"})
        elif pb and (not pc):
            lost += 1
            flips.append({"task_id": tid, "track": rc["track"], "flip": "PASS->FAIL"})

        b_time += float(rb.get("wall_s", 0.0))
        c_time += float(rc.get("wall_s", 0.0))
        b_out += int(rb.get("completion_tokens", 0))
        c_out += int(rc.get("completion_tokens", 0))

        tr = rc["track"]
        ts = by_track.setdefault(tr, {"n": 0, "base_pass": 0, "cand_pass": 0, "base_s": 0.0, "cand_s": 0.0, "base_out": 0, "cand_out": 0})
        ts["n"] += 1
        ts["base_pass"] += int(pb)
        ts["cand_pass"] += int(pc)
        ts["base_s"] += float(rb.get("wall_s", 0.0))
        ts["cand_s"] += float(rc.get("wall_s", 0.0))
        ts["base_out"] += int(rb.get("completion_tokens", 0))
        ts["cand_out"] += int(rc.get("completion_tokens", 0))

    n = len(shared)
    p_val = exact_mcnemar_p(gained, lost)
    speedup = b_time / c_time if c_time > 0 else 0.0
    tok_delta_pct = (100.0 * (c_out - b_out) / b_out) if b_out > 0 else 0.0

    # Gate rule: adopt 2-slot Ignis support only if no accuracy loss AND either accuracy improves
    # OR wall time drops >=15% at equal/better accuracy.
    go = (c_pass > b_pass) or (c_pass == b_pass and speedup >= 1.15)
    verdict = "GO (add 2-slot wsp_adapter to Ignis)" if go else "NO-GO (keep wsp_scale=0.0 default in FreeAdapt)"

    return {
        "n_tasks": n,
        "base_dir": str(base_dir),
        "cand_dir": str(cand_dir),
        "base_pass": b_pass,
        "cand_pass": c_pass,
        "delta_pp": round(100.0 * (c_pass - b_pass) / n, 1),
        "paired_gained": gained,
        "paired_lost": lost,
        "mcnemar_p": round(p_val, 4),
        "base_wall_s": round(b_time, 1),
        "cand_wall_s": round(c_time, 1),
        "speedup": round(speedup, 2),
        "base_out_tok": b_out,
        "cand_out_tok": c_out,
        "out_tok_delta_pct": round(tok_delta_pct, 1),
        "by_track": {
            k: {
                "pass": f"{v['cand_pass']}/{v['n']} (base {v['base_pass']}/{v['n']})",
                "speedup": round(v["base_s"] / v["cand_s"], 2) if v["cand_s"] > 0 else 0.0,
                "out_tok_delta_pct": round(100.0 * (v["cand_out"] - v["base_out"]) / v["base_out"], 1) if v["base_out"] > 0 else 0.0,
            }
            for k, v in sorted(by_track.items())
        },
        "flips": flips,
        "verdict": verdict,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run or compare Track B .iwsp adapters on eval_general.py")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run eval_general.py with a given wsp_scale")
    run_p.add_argument("--out-dir", type=Path, required=True)
    run_p.add_argument("--wsp-scale", type=float, required=True)
    run_p.add_argument("--tracks", default="G1_math,G2_algo,G3_science,G4_chem,G5_novel")
    run_p.add_argument("--max-gpu-temp", type=int, default=72)
    run_p.add_argument("--cooldown", type=float, default=3.5)

    cmp_p = sub.add_parser("compare", help="Compare two completed eval_general run dirs")
    cmp_p.add_argument("--base", type=Path, required=True)
    cmp_p.add_argument("--cand", type=Path, required=True)
    cmp_p.add_argument("--file", default="freeadapt.jsonl")

    args = ap.parse_args()
    if args.cmd == "run":
        repo_root = Path(__file__).resolve().parent.parent
        cmd = [
            sys.executable,
            str(repo_root / "benchmarks" / "eval_general.py"),
            "--modes",
            "freeadapt",
            "--tracks",
            args.tracks,
            "--wsp-scale",
            str(args.wsp_scale),
            "--max-gpu-temp",
            str(args.max_gpu_temp),
            "--cooldown",
            str(args.cooldown),
            "--out-dir",
            str(args.out_dir),
        ]
        print("[eval_wsp_adapter] running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=str(repo_root))
    else:
        report = compare_runs(args.base, args.cand, filename=args.file)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
