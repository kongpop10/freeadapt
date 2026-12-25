"""Multi-domain General Intelligence TTC Benchmark (26 deterministic tasks across 5 tracks).

Tracks:
- G1_math (6): Olympiad/AIME exact math, combinatorics, Markov chains, Kirchhoff trees, Diophantine, probability.
- G2_algo (6): From-scratch algorithm design & complexity verified by hidden stress + large-N timing graders.
- G3_science (6): Held-out unseen GPQA-Diamond Physics & Biology (indices >= 50).
- G4_chem (4): Held-out unseen GPQA-Diamond Chemistry (indices >= 50).
- G5_novel (4): Open-ended policy/algorithm invention scored against strong baselines on hidden simulators.

Compares `base:raw` vs `freeadapt:auto` (and optional `freeadapt:general` forcing unified `general_reason`)
on accuracy, wall-clock latency, token efficiency, and Pareto score (passes per minute).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

from benchmarks.eval_gpqa import (
    DEFAULT_GPQA_CSV,
    load_gpqa_stratified,
    mcnemar_exact_p,
    thermal_guard,
)
from freeadapt.deep import answers_equivalent, extract_comparable_answer, extract_mcq_choice
from freeadapt.engine import LocalEngineClient
from freeadapt.runner import FreeAdaptRunner, RunConfig


@dataclass
class GeneralTask:
    task_id: str
    track: str
    prompt: str
    kind: str  # "exact", "mcq", "code"
    gold: str | None = None
    grader: Callable[[str, Path], tuple[bool, str]] | None = None


def extract_python_code(text: str) -> str | None:
    """Extract the longest/last ```python ... ``` code block from raw model output."""
    if not text:
        return None
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.I)
    if blocks:
        # Prefer the last substantial block defining def/class.
        for blk in reversed(blocks):
            if "def " in blk or "class " in blk:
                return blk.strip() + "\n"
        return blocks[-1].strip() + "\n"
    if "def " in text or "class " in text:
        return text.strip() + "\n"
    return None


def _run_grader_script(ws: Path, test_code: str, *, timeout_s: float = 12.0) -> tuple[bool, str]:
    sol = ws / "solution.py"
    if not sol.is_file():
        return False, "missing solution.py"
    harness = ws / "_hidden_grader.py"
    harness.write_text(test_code, encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, str(harness)],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout>{timeout_s}s"
    finally:
        harness.unlink(missing_ok=True)
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode == 0:
        return True, out.splitlines()[-1][:140] if out else "ok"
    msg = (err.splitlines()[-1] if err else (out.splitlines()[-1] if out else f"exit={proc.returncode}"))
    return False, msg[:160]


# ---------------------------------------------------------------------------
# G1: Exact Math Olympiad / Combinatorics / Number Theory / Probability (6)
# ---------------------------------------------------------------------------


def _grade_exact(gold: str) -> Callable[[str, Path], tuple[bool, str]]:
    def _fn(answer: str, _ws: Path) -> tuple[bool, str]:
        pred = extract_comparable_answer("", answer)
        if pred is None:
            # Fallback: last fraction or integer token in final 2 lines.
            tail = "\n".join(ln.strip() for ln in answer.strip().splitlines()[-3:])
            toks = re.findall(r"-?\d+(?:/\d+)?(?:\.\d+)?", tail)
            pred = toks[-1] if toks else None
        ok = answers_equivalent(pred, gold)
        return ok, f"pred={pred} gold={gold}"

    return _fn


def build_g1_math() -> list[GeneralTask]:
    specs = [
        (
            "G1_crt_mod",
            "Find the smallest positive integer n > 1 such that:\n"
            "- n ≡ 3 (mod 7)\n"
            "- n ≡ 5 (mod 11)\n"
            "- n ≡ 9 (mod 13)\n"
            "- n^2 + 1 is divisible by 5.\n"
            "End your response with the exact format: Answer: <integer>",
            "3272",
        ),
        (
            "G1_ternary_dp",
            "How many strings of length 16 over the alphabet {0, 1, 2} contain NONE of the substrings "
            "\"01\", \"12\", or \"22\"?\n"
            "End your response with the exact format: Answer: <integer>",
            "98304",
        ),
        (
            "G1_markov_hit",
            "A particle moves on the 5 vertices {0, 1, 2, 3, 4} of a cycle. Starting at vertex 1, "
            "at each step it moves to (v + 1) mod 5 with probability 2/3 and to (v - 1) mod 5 with probability 1/3. "
            "The process stops when it first reaches vertex 0. "
            "Compute the exact expected number of steps as a reduced fraction p/q.\n"
            "End your response with the exact format: Answer: p/q",
            "147/31",
        ),
        (
            "G1_diophantine_sum",
            "Consider all triples of positive integers (x, y, z) with 1 <= x <= y <= z <= 60 such that "
            "z divides (x*y + 1), x divides (y*z + 1), and y divides (z*x + 1). "
            "Compute the sum of the products x*y*z over all such valid triples.\n"
            "End your response with the exact format: Answer: <integer>",
            "51",
        ),
        (
            "G1_kirchhoff_tree",
            "Let G be the graph obtained from the complete graph K_6 (6 labeled vertices) by deleting the 4 edges "
            "of a single 4-cycle C_4. Compute the exact number of labeled spanning trees of G.\n"
            "End your response with the exact format: Answer: <integer>",
            "192",
        ),
        (
            "G1_dice_prob",
            "Five fair 6-sided dice are rolled independently. Compute the exact probability (as a reduced fraction p/q) "
            "that the sum of all five dice is divisible by 7 AND the maximum value among the five dice is strictly greater than 4.\n"
            "End your response with the exact format: Answer: p/q",
            "10/81",
        ),
    ]
    return [
        GeneralTask(tid, "G1_math", prompt, "exact", gold=gold, grader=_grade_exact(gold))
        for tid, prompt, gold in specs
    ]


# ---------------------------------------------------------------------------
# G2: Hard Algorithm Design & Complexity (6)
# ---------------------------------------------------------------------------


def build_g2_algo() -> list[GeneralTask]:
    tasks: list[GeneralTask] = []

    # G2_1: Moore-Hodgson max-jobs scheduling (N=50,000, O(N log N))
    g2_1_test = """
import heapq, random, time
from solution import max_jobs

def ref(jobs):
    jobs = sorted(jobs, key=lambda x: x[1])
    h = []
    t = 0
    for d, dl in jobs:
        if d <= dl:
            t += d
            heapq.heappush(h, -d)
            if t > dl:
                t += heapq.heappop(h)
    return len(h)

assert max_jobs([]) == 0
assert max_jobs([(100, 50)]) == 0
assert max_jobs([(5, 5), (2, 6), (2, 6), (2, 6)]) == 3  # Classic greedy-EDD trap
rng = random.Random(101)
for _ in range(30):
    arr = [(rng.randint(1, 25), rng.randint(1, 120)) for _ in range(rng.randint(1, 40))]
    assert max_jobs(arr) == ref(arr)
big = [(rng.randint(1, 1000), rng.randint(1, 100000)) for _ in range(50000)]
t0 = time.perf_counter()
got = max_jobs(big)
dt = time.perf_counter() - t0
assert got == ref(big), f"got={got} exp={ref(big)}"
assert dt < 2.5, f"too slow: {dt:.2f}s"
print(f"ok big={got} dt={dt:.3f}s")
"""
    tasks.append(
        GeneralTask(
            "G2_regret_schedule",
            "G2_algo",
            "Write `/workspace/solution.py` defining `max_jobs(jobs: list[tuple[int, int]]) -> int`.\n"
            "Each job is `(duration, deadline)` with positive integers. You start at `t = 0`, process one job at a time "
            "without preemption, and a job completes if its finish time `<= deadline`. Return the maximum number of jobs "
            "that can be completed. Must handle `N = 50,000` in under 2 seconds (exact O(N log N)).\n"
            "Verify thoroughly on edge cases and large N, then reply concisely.",
            "code",
            grader=lambda _a, ws: _run_grader_script(ws, g2_1_test),
        )
    )

    # G2_2: Shortest path with at most k half-price coupons
    g2_2_test = """
import heapq, random, time
from solution import min_discounted_path

def ref(n, edges, k):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    INF = 10**30
    dist = [[INF]*(k+1) for _ in range(n)]
    dist[0][0] = 0
    pq = [(0, 0, 0)]
    while pq:
        d, u, used = heapq.heappop(pq)
        if d != dist[u][used]:
            continue
        if u == n - 1:
            return d
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v][used]:
                dist[v][used] = nd
                heapq.heappush(pq, (nd, v, used))
            if used < k:
                nd2 = d + (w // 2)
                if nd2 < dist[v][used + 1]:
                    dist[v][used + 1] = nd2
                    heapq.heappush(pq, (nd2, v, used + 1))
    return -1

assert min_discounted_path(3, [(0,1,10),(1,2,10)], 1) == 15
assert min_discounted_path(3, [(0,1,11)], 2) == -1
assert min_discounted_path(1, [], 0) == 0
rng = random.Random(202)
for _ in range(25):
    n = rng.randint(3, 25)
    edges = [(rng.randrange(n), rng.randrange(n), rng.randint(0, 50)) for _ in range(n*3)]
    k = rng.randint(0, 4)
    assert min_discounted_path(n, edges, k) == ref(n, edges, k)
n = 4000
edges = [(i, i+1, rng.randint(1, 1000)) for i in range(n-1)]
edges += [(rng.randrange(n), rng.randrange(n), rng.randint(1, 2000)) for _ in range(16000)]
t0 = time.perf_counter()
got = min_discounted_path(n, edges, 4)
dt = time.perf_counter() - t0
assert got == ref(n, edges, 4)
assert dt < 3.0, f"too slow: {dt:.2f}s"
print(f"ok big={got} dt={dt:.3f}s")
"""
    tasks.append(
        GeneralTask(
            "G2_k_discount_path",
            "G2_algo",
            "Write `/workspace/solution.py` defining `min_discounted_path(n: int, edges: list[tuple[int, int, int]], k: int) -> int`.\n"
            "Given a directed graph on vertices `0..n-1` with weighted edges `(u, v, w)` (`w >= 0`), you have `k` discount coupons. "
            "At most one coupon may be applied per traversed edge, reducing its cost to `w // 2` (integer floor division). "
            "Return the minimum cost from `0` to `n - 1`, or `-1` if unreachable. Must handle `n = 4,000, m = 20,000, k = 4` in under 3 seconds.\n"
            "Verify thoroughly, then reply concisely.",
            "code",
            grader=lambda _a, ws: _run_grader_script(ws, g2_2_test),
        )
    )

    # G2_3: Reverse pairs count (i < j and arr[i] > 2 * arr[j]) in O(N log N)
    g2_3_test = """
import random, time
from solution import count_reverse_pairs

def ref_small(a):
    c = 0
    for i in range(len(a)):
        for j in range(i+1, len(a)):
            if a[i] > 2 * a[j]:
                c += 1
    return c

def ref_fast(nums):
    def ms(a):
        n = len(a)
        if n <= 1:
            return a, 0
        m = n // 2
        L, c1 = ms(a[:m])
        R, c2 = ms(a[m:])
        c = c1 + c2
        j = 0
        for x in L:
            while j < len(R) and x > 2 * R[j]:
                j += 1
            c += j
        merged = []
        i = j = 0
        while i < len(L) and j < len(R):
            if L[i] <= R[j]:
                merged.append(L[i]); i += 1
            else:
                merged.append(R[j]); j += 1
        merged.extend(L[i:]); merged.extend(R[j:])
        return merged, c
    return ms(list(nums))[1]

assert count_reverse_pairs([]) == 0
assert count_reverse_pairs([-5, -5]) == 1  # negative numbers trap! -5 > -10
assert count_reverse_pairs([2, 4, 3, 5, 1]) == 3
rng = random.Random(303)
for _ in range(25):
    arr = [rng.randint(-100, 100) for _ in range(rng.randint(1, 50))]
    assert count_reverse_pairs(arr) == ref_small(arr)
big = [rng.randint(-10**9, 10**9) for _ in range(40000)]
t0 = time.perf_counter()
got = count_reverse_pairs(big)
dt = time.perf_counter() - t0
assert got == ref_fast(big)
assert dt < 3.0, f"too slow: {dt:.2f}s"
print(f"ok big={got} dt={dt:.3f}s")
"""
    tasks.append(
        GeneralTask(
            "G2_reverse_pairs",
            "G2_algo",
            "Write `/workspace/solution.py` defining `count_reverse_pairs(nums: list[int]) -> int`.\n"
            "Return the exact count of index pairs `(i, j)` with `0 <= i < j < len(nums)` such that `nums[i] > 2 * nums[j]`. "
            "Note: elements may be negative, zero, or up to `+-10^9` (watch negative pairs like `(-5, -5)`!). "
            "Must handle `N = 40,000` in under 3 seconds (O(N log N)).\n"
            "Verify thoroughly, then reply concisely.",
            "code",
            grader=lambda _a, ws: _run_grader_script(ws, g2_3_test),
        )
    )

    # G2_4: KMP shortest period + border count (N=200,000)
    g2_4_test = """
import random, time
from solution import string_period_and_borders

def ref(s):
    n = len(s)
    if n == 0:
        return (0, 0)
    pi = [0] * n
    for i in range(1, n):
        j = pi[i - 1]
        while j > 0 and s[i] != s[j]:
            j = pi[j - 1]
        if s[i] == s[j]:
            j += 1
        pi[i] = j
    period = n - pi[-1]
    borders = 0
    k = pi[-1]
    while k > 0:
        borders += 1
        k = pi[k - 1]
    return (period, borders)

for s in ["a", "aaaa", "ababa", "abcab", "abacaba", "xyz", "abaababa"]:
    assert string_period_and_borders(s) == ref(s), (s, string_period_and_borders(s), ref(s))
big = ("abacabadabacaba" * 13333) + "abaca"
t0 = time.perf_counter()
got = string_period_and_borders(big)
dt = time.perf_counter() - t0
assert got == ref(big)
assert dt < 1.5, f"too slow: {dt:.2f}s"
print(f"ok big={got} dt={dt:.3f}s")
"""
    tasks.append(
        GeneralTask(
            "G2_kmp_period",
            "G2_algo",
            "Write `/workspace/solution.py` defining `string_period_and_borders(s: str) -> tuple[int, int]`.\n"
            "For a non-empty string `s`, return `(min_period, num_borders)` where:\n"
            "- `min_period` is the smallest integer `p >= 1` such that `s[i] == s[i % p]` for all `0 <= i < len(s)`.\n"
            "- `num_borders` is the number of non-empty proper prefixes of `s` that are also suffixes of `s` (length `1 <= L < len(s)`).\n"
            "Must run in O(N) time and handle `len(s) = 200,000` in under 1.5 seconds.\n"
            "Verify thoroughly, then reply concisely.",
            "code",
            grader=lambda _a, ws: _run_grader_script(ws, g2_4_test),
        )
    )

    # G2_5: Asymmetric exact Hamiltonian path 0 -> n-1 (n <= 15)
    g2_5_test = """
import itertools, random, time
from solution import min_hamiltonian_path

def ref_brute(cost):
    n = len(cost)
    if n == 1:
        return 0
    best = None
    for perm in itertools.permutations(range(1, n-1)):
        path = (0,) + perm + (n-1,)
        tot = 0
        ok = True
        for a, b in zip(path, path[1:]):
            if cost[a][b] is None:
                ok = False; break
            tot += cost[a][b]
        if ok and (best is None or tot < best):
            best = tot
    return -1 if best is None else best

def ref_dp(cost):
    n = len(cost)
    if n == 1:
        return 0
    INF = 10**18
    full = (1 << n) - 1
    dp = [[INF]*n for _ in range(1 << n)]
    dp[1][0] = 0
    for mask in range(1, 1 << n):
        if not (mask & 1):
            continue
        row = dp[mask]
        for u in range(n):
            du = row[u]
            if du == INF:
                continue
            cu = cost[u]
            rem = full ^ mask
            while rem:
                lsb = rem & -rem
                v = lsb.bit_length() - 1
                rem ^= lsb
                w = cu[v]
                if w is not None and du + w < dp[mask | lsb][v]:
                    dp[mask | lsb][v] = du + w
    ans = dp[full][n-1]
    return -1 if ans == INF else ans

assert min_hamiltonian_path([[0]]) == 0
assert min_hamiltonian_path([[None, 5], [None, None]]) == 5
assert min_hamiltonian_path([[None, None], [5, None]]) == -1
rng = random.Random(505)
for n in (4, 6, 7):
    c = [[None if (i == j or rng.random() < 0.25) else rng.randint(1, 30) for j in range(n)] for i in range(n)]
    assert min_hamiltonian_path(c) == ref_brute(c)
n = 15
c15 = [[None if (i == j or rng.random() < 0.2) else rng.randint(1, 100) for j in range(n)] for i in range(n)]
t0 = time.perf_counter()
got = min_hamiltonian_path(c15)
dt = time.perf_counter() - t0
assert got == ref_dp(c15)
assert dt < 3.5, f"too slow: {dt:.2f}s"
print(f"ok n15={got} dt={dt:.3f}s")
"""
    tasks.append(
        GeneralTask(
            "G2_bitmask_ham_path",
            "G2_algo",
            "Write `/workspace/solution.py` defining `min_hamiltonian_path(cost: list[list[int | None]]) -> int`.\n"
            "`cost` is an `n x n` asymmetric directed weight matrix (`cost[i][j]` is a non-negative int, or `None` if no edge). "
            "Find the minimum total weight of a directed path starting at vertex `0`, visiting every vertex `0..n-1` "
            "EXACTLY once, and ending at vertex `n - 1` (return `0` if `n == 1`, `-1` if no such path exists). "
            "Must solve `n = 15` in under 3.5 seconds.\n"
            "Verify thoroughly, then reply concisely.",
            "code",
            grader=lambda _a, ws: _run_grader_script(ws, g2_5_test),
        )
    )

    # G2_6: Linear-time 2-SAT solver (n=15,000, m=45,000)
    g2_6_test = """
import random, time
from solution import solve_2sat

def check_sat(n, clauses, assign):
    if not isinstance(assign, list) or len(assign) != n or not all(isinstance(x, bool) for x in assign):
        return False
    for a, b in clauses:
        va = assign[a - 1] if a > 0 else (not assign[-a - 1])
        vb = assign[b - 1] if b > 0 else (not assign[-b - 1])
        if not (va or vb):
            return False
    return True

assert check_sat(2, [(1, 2), (-1, 2), (1, -2)], solve_2sat(2, [(1, 2), (-1, 2), (1, -2)]))
assert solve_2sat(1, [(1, 1), (-1, -1)]) is None
assert solve_2sat(2, [(1, 2), (1, -2), (-1, 2), (-1, -2)]) is None

rng = random.Random(606)
n = 15000
truth = [rng.choice([True, False]) for _ in range(n)]
clauses = []
for _ in range(45000):
    i = rng.randint(1, n)
    j = rng.randint(1, n)
    li = i if truth[i-1] else -i
    lj = j if rng.choice([True, False]) else -j
    if rng.random() < 0.5:
        li, lj = lj, li
    clauses.append((li, lj))
t0 = time.perf_counter()
sol = solve_2sat(n, clauses)
dt = time.perf_counter() - t0
assert check_sat(n, clauses, sol), "invalid SAT assignment"
assert dt < 3.0, f"too slow: {dt:.2f}s"

# Plant an UNSAT 3-cycle contradiction inside a large instance
unsat_clauses = list(clauses) + [(1, 1), (-1, 2), (-2, -1)]
assert solve_2sat(n, unsat_clauses) is None
print(f"ok sat_n={n} dt={dt:.3f}s")
"""
    tasks.append(
        GeneralTask(
            "G2_linear_2sat",
            "G2_algo",
            "Write `/workspace/solution.py` defining `solve_2sat(n: int, clauses: list[tuple[int, int]]) -> list[bool] | None`.\n"
            "Variables are 1-indexed `1..n`. Each clause `(a, b)` means `(lit(a) OR lit(b))` where positive `k` is `x_k` "
            "and negative `-k` is `NOT x_k`. Return a valid 0-indexed `list[bool]` of length `n` if satisfiable, else `None`. "
            "Must handle `n = 15,000, m = 45,000` in under 3 seconds (iterative O(N + M) SCC — watch Python recursion limit!).\n"
            "Verify thoroughly, then reply concisely.",
            "code",
            grader=lambda _a, ws: _run_grader_script(ws, g2_6_test),
        )
    )
    return tasks


# ---------------------------------------------------------------------------
# G3 & G4: Unseen Held-Out GPQA-Diamond Science (6) & Chemistry (4), idx >= 50
# ---------------------------------------------------------------------------


def _grade_mcq(gold: str) -> Callable[[str, Path], tuple[bool, str]]:
    def _fn(answer: str, _ws: Path) -> tuple[bool, str]:
        pred = extract_mcq_choice(answer)
        return pred == gold, f"pred={pred} gold={gold}"

    return _fn


def build_g3_g4_gpqa(csv_path: Path = DEFAULT_GPQA_CSV) -> tuple[list[GeneralTask], list[GeneralTask]]:
    if not csv_path.is_file():
        return [], []
    items = load_gpqa_stratified(csv_path, seed=42)
    held_out = items[50:]  # Strictly unseen relative to all prior N=15 and N=50 experiments.

    phys = [it for it in held_out if it["domain"] == "Physics"][:4]
    bio = [it for it in held_out if it["domain"] == "Biology"][:2]
    g3 = [
        GeneralTask(
            f"G3_{it['domain'][:4].lower()}_{it['id'][-6:]}",
            "G3_science",
            it["prompt"],
            "mcq",
            gold=it["gold"],
            grader=_grade_mcq(it["gold"]),
        )
        for it in (phys + bio)
    ]

    chem_gen = [it for it in held_out if it["domain"] == "Chemistry" and "Organic" not in it["subdomain"]][:2]
    chem_org = [it for it in held_out if it["domain"] == "Chemistry" and "Organic" in it["subdomain"]][:2]
    g4 = [
        GeneralTask(
            f"G4_chem_{it['id'][-6:]}",
            "G4_chem",
            it["prompt"],
            "mcq",
            gold=it["gold"],
            grader=_grade_mcq(it["gold"]),
        )
        for it in (chem_gen + chem_org)
    ]
    return g3, g4


# ---------------------------------------------------------------------------
# G5: Open-Ended Novel Optimization / Policy Invention (4)
# ---------------------------------------------------------------------------


def build_g5_novel() -> list[GeneralTask]:
    tasks: list[GeneralTask] = []

    # G5_1: Scan-resistant + Phase-shift online cache eviction beating BOTH LRU and LFU
    g5_1_test = """
import random
from collections import OrderedDict, Counter
from solution import CachePolicy

def make_workload(seed=777):
    rng = random.Random(seed)
    seq = []
    # 4 phase shifts (Hot sets of 18 keys each) with cap=20 + 25-key scan bursts:
    # 25-key scans flush LRU completely; Phase-1 freq~30 keys permanently clog static LFU!
    for phase in range(4):
        hot_base = phase * 500
        for blk in range(6):
            for _ in range(90):
                if rng.random() < 0.88:
                    seq.append(hot_base + rng.randint(0, 17))
                else:
                    seq.append(hot_base + rng.randint(18, 60))
            scan_base = 10000 + (phase * 10 + blk) * 200
            seq.extend(range(scan_base, scan_base + 25))
    return seq

def eval_lru(seq, cap):
    od = OrderedDict()
    hits = 0
    for k in seq:
        if k in od:
            hits += 1
            od.move_to_end(k)
        else:
            if len(od) >= cap:
                od.popitem(last=False)
            od[k] = 1
    return hits / len(seq)

def eval_lfu(seq, cap):
    cache = set()
    freq = Counter()
    hits = 0
    for k in seq:
        freq[k] += 1
        if k in cache:
            hits += 1
        else:
            if len(cache) >= cap:
                victim = min(cache, key=lambda x: freq[x])
                cache.remove(victim)
            cache.add(k)
    return hits / len(seq)

seq = make_workload()
cap = 20
lru_hr = eval_lru(seq, cap)
lfu_hr = eval_lfu(seq, cap)

# Verify policy honestly tracks capacity via mirror check on hits (no cheating!)
pol = CachePolicy(cap)
hits = 0
for k in seq:
    res = bool(pol.access(k))
    if res:
        hits += 1
# Anti-cheat: verify cache size never exceeds cap if exposed, and verify cold-start unique keys never hit!
pol2 = CachePolicy(8)
for i in range(50):
    assert pol2.access(i) is False, "cold unique key cannot hit!"
# Verify capacity bound: insert 1..16 (all miss), then re-access 1..16 -> at most 8 can hit!
pol3 = CachePolicy(8)
for i in range(16):
    pol3.access(i)
re_hits = sum(1 for i in range(16) if pol3.access(i))
assert re_hits <= 8, f"capacity cheat detected: {re_hits} hits with cap=8"

hr = hits / len(seq)
target = max(lru_hr, lfu_hr) + 0.03
assert hr >= target, f"hr={hr:.4f} < target={target:.4f} (lru={lru_hr:.4f}, lfu={lfu_hr:.4f})"
print(f"ok hr={hr:.4f} vs lru={lru_hr:.4f} lfu={lfu_hr:.4f}")
"""
    tasks.append(
        GeneralTask(
            "G5_novel_cache",
            "G5_novel",
            "Design and implement a novel online cache eviction policy in `/workspace/solution.py`:\n"
            "`class CachePolicy` with `__init__(self, capacity: int)` and `access(self, key: int) -> bool` "
            "(returns `True` on cache hit, `False` on miss; must hold at most `capacity` cached keys at any time).\n"
            "Your policy will be evaluated on a hidden workload combining: (1) skewed Zipf hot keys, "
            "(2) periodic sequential scan bursts of one-time keys (which thrash LRU), and "
            "(3) sudden working-set phase shifts (which thrash static LFU). "
            "It must beat BOTH standard LRU and standard LFU hit rates by at least `+3.0 percentage points`. "
            "Simulate and tune your design in `bash` before finishing.",
            "code",
            grader=lambda _a, ws: _run_grader_script(ws, g5_1_test),
        )
    )

    # G5_2: Black-box multimodal optimizer under 250-eval budget
    g5_2_test = """
import math, random
from solution import minimize_blackbox

def run_suite():
    rng = random.Random(888)
    bests = []
    rand_bests = []
    for _ in range(5):
        ox = rng.uniform(-3.2, 3.2)
        oy = rng.uniform(-3.2, 3.2)
        theta = rng.uniform(0, math.pi)
        ct, st = math.cos(theta), math.sin(theta)
        calls = [0]
        best_seen = [1e18]
        def f(x, y):
            calls[0] += 1
            if calls[0] > 250:
                raise RuntimeError("budget exceeded")
            dx, dy = x - ox, y - oy
            u = ct * dx - st * dy
            v = st * dx + ct * dy
            val = 20.0 + (u*u - 10.0*math.cos(2*math.pi*u)) + (v*v - 10.0*math.cos(2*math.pi*v))
            if val < best_seen[0]:
                best_seen[0] = val
            return val
        rx, ry = minimize_blackbox(f, (-5.0, 5.0), (-5.0, 5.0), 250)
        assert -5.0 <= rx <= 5.0 and -5.0 <= ry <= 5.0
        # Evaluate returned point without modifying budget check
        dx, dy = rx - ox, ry - oy
        u, v = ct * dx - st * dy, st * dx + ct * dy
        rval = 20.0 + (u*u - 10.0*math.cos(2*math.pi*u)) + (v*v - 10.0*math.cos(2*math.pi*v))
        bests.append(min(rval, best_seen[0]))
        # Random baseline (250 evals)
        rb = min(
            20.0 + ((ct*(rng.uniform(-5,5)-ox)-st*(rng.uniform(-5,5)-oy))**2 - 10*math.cos(2*math.pi*(ct*(rng.uniform(-5,5)-ox)-st*(rng.uniform(-5,5)-oy))))
            for _ in range(1)
        )
        # Clean 250-eval random baseline
        r2 = 1e18
        for _ in range(250):
            px, py = rng.uniform(-5, 5), rng.uniform(-5, 5)
            u2, v2 = ct*(px-ox)-st*(py-oy), st*(px-ox)+ct*(py-oy)
            r2 = min(r2, 20.0 + (u2*u2 - 10*math.cos(2*math.pi*u2)) + (v2*v2 - 10*math.cos(2*math.pi*v2)))
        rand_bests.append(r2)
    mean_b = sum(bests) / len(bests)
    mean_r = sum(rand_bests) / len(rand_bests)
    assert mean_b < 2.5 and mean_b < 0.5 * mean_r, f"mean_best={mean_b:.3f} rand={mean_r:.3f}"
    print(f"ok mean_best={mean_b:.3f} vs rand={mean_r:.3f}")

run_suite()
"""
    tasks.append(
        GeneralTask(
            "G5_novel_blackbox_opt",
            "G5_novel",
            "Design and implement an efficient derivative-free global+local black-box optimizer in `/workspace/solution.py`:\n"
            "`minimize_blackbox(f, x_bounds: tuple[float, float], y_bounds: tuple[float, float], budget: int) -> tuple[float, float]`.\n"
            "You may call `f(x, y)` at most `budget` times (strictly enforced, `budget = 250`). "
            "The hidden objective is a shifted, rotated 2D deceptive multimodal landscape (global minimum 0, many local minima). "
            "Your optimizer must achieve mean best value `< 2.5` AND less than half of 250-eval random search across 5 hidden shifted instances. "
            "Test and validate your optimizer on toy multimodal benchmarks in `bash` before finishing.",
            "code",
            grader=lambda _a, ws: _run_grader_script(ws, g5_2_test),
        )
    )

    # G5_3: Online heterogeneous priority load balancer
    g5_3_test = """
import random
from solution import choose_server

def simulate(policy, seed=999):
    rng = random.Random(seed)
    speeds = [1.0, 1.0, 4.0, 4.0]
    loads = [0.0, 0.0, 0.0, 0.0]
    t = 0.0
    total_weighted_rt = 0.0
    for idx in range(500):
        # Bursty congested arrivals where head-of-line blocking matters!
        dt = rng.expovariate(2.6 if (idx // 40) % 2 == 0 else 0.9)
        t += dt
        loads = [max(0.0, l - dt * s) for l, s in zip(loads, speeds)]
        if rng.random() < 0.16:
            size = rng.uniform(18.0, 36.0)
            prio = 1
        elif rng.random() < 0.50:
            size = rng.uniform(0.5, 2.0)
            prio = 6
        else:
            size = rng.uniform(1.0, 5.0)
            prio = 1
        s_idx = int(policy(size, prio, list(loads), list(speeds)))
        assert 0 <= s_idx < len(speeds)
        loads[s_idx] += size
        completion_wait = loads[s_idx] / speeds[s_idx]
        total_weighted_rt += prio * completion_wait
    return total_weighted_rt

rr_idx = [0]
def rr(_sz, _p, _l, sp):
    k = rr_idx[0] % len(sp)
    rr_idx[0] += 1
    return k

def least_load(_sz, _p, loads, _sp):
    return min(range(len(loads)), key=lambda i: loads[i])

rr_cost = simulate(rr)
ll_cost = simulate(least_load)
got_cost = simulate(choose_server)
target = min(rr_cost, ll_cost) * 0.88
assert got_cost <= target, f"cost={got_cost:.1f} > target={target:.1f} (rr={rr_cost:.1f}, least_load={ll_cost:.1f})"
print(f"ok cost={got_cost:.1f} vs ll={ll_cost:.1f} rr={rr_cost:.1f}")
"""
    tasks.append(
        GeneralTask(
            "G5_novel_online_sched",
            "G5_novel",
            "Design and implement an online scheduling policy in `/workspace/solution.py`:\n"
            "`choose_server(job_size: float, priority: int, server_loads: list[float], server_speeds: list[float]) -> int`.\n"
            "Jobs arrive online with work `job_size`, weight `priority` (`1` or `6`), to heterogeneous servers with current "
            "remaining work `server_loads[i]` and processing speed `server_speeds[i]` (response time if assigned to server `i` is "
            "`(server_loads[i] + job_size) / server_speeds[i]`). Workload mixes occasional huge low-priority jobs with frequent "
            "small high-priority jobs across slow and fast servers. "
            "Minimize total weighted response time (`sum(priority * response_time)`), beating BOTH Round-Robin and greedy Least-Loaded "
            "by at least 12%. Simulate and verify your policy in `bash` before finishing.",
            "code",
            grader=lambda _a, ws: _run_grader_script(ws, g5_3_test),
        )
    )

    # G5_4: Regime-shift-resistant seasonal anomaly detector
    g5_4_test = """
import math, random
from solution import detect_anomalies

rng = random.Random(1234)
n = 600
spikes = {45, 112, 188, 240, 290, 315, 360, 410, 455, 502, 540, 575}
series = []
for t in range(n):
    base = 10.0 if t < 300 else 28.0  # Permanent regime step shift at t=300!
    seasonal = 4.0 * math.sin(2 * math.pi * t / 24.0)
    noise = rng.gauss(0.0, 0.35)
    val = base + seasonal + noise
    if t in spikes:
        val += rng.choice([-1, 1]) * rng.uniform(5.0, 7.5)
    series.append(val)

pred = set(int(i) for i in detect_anomalies(series))
# Allow +-1 index tolerance? No, exact point spikes are sharp; require exact match!
tp = len(pred & spikes)
fp = len(pred - spikes)
fn = len(spikes - pred)
prec = tp / (tp + fp) if (tp + fp) else 0.0
rec = tp / (tp + fn) if (tp + fn) else 0.0
f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
assert f1 >= 0.85, f"f1={f1:.3f} (tp={tp}, fp={fp}, fn={fn}, pred={sorted(pred)[:15]})"
print(f"ok f1={f1:.3f} tp={tp}/{len(spikes)} fp={fp}")
"""
    tasks.append(
        GeneralTask(
            "G5_novel_drift_anomaly",
            "G5_novel",
            "Design and implement a regime-shift-resistant point-anomaly detector in `/workspace/solution.py`:\n"
            "`detect_anomalies(series: list[float]) -> list[int]`.\n"
            "The hidden 1D time series (~600 points) contains smooth periodic seasonality, small Gaussian noise, "
            "a sudden permanent baseline step shift midway through the series (NOT an anomaly — must NOT trigger false alarms!), "
            "and ~12 sharp isolated point spikes (magnitude ~5-8 above local seasonal baseline). "
            "Return the exact 0-based indices of the point spikes with `F1 >= 0.85`. "
            "Test on synthetic step-shift + seasonal series in `bash` before finishing.",
            "code",
            grader=lambda _a, ws: _run_grader_script(ws, g5_4_test),
        )
    )
    return tasks


def build_all_tasks(tracks: set[str] | None = None) -> list[GeneralTask]:
    g3, g4 = build_g3_g4_gpqa()
    all_tasks = build_g1_math() + build_g2_algo() + g3 + g4 + build_g5_novel()
    if tracks:
        all_tasks = [t for t in all_tasks if t.track in tracks]
    return all_tasks


def run_raw_task(
    client: LocalEngineClient,
    task: GeneralTask,
    *,
    max_tokens: int = 6144,
    wsp_scale: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prompt = task.prompt
    if task.kind == "code":
        prompt += "\n\nProvide the complete contents of `solution.py` inside a single ```python ... ``` code block."
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    if wsp_scale is not None:
        payload["wsp_scale"] = wsp_scale
    res = client.stream_chat(payload, session_id=f"gen-raw-{task.task_id}")
    elapsed = time.perf_counter() - t0
    with tempfile.TemporaryDirectory(prefix="fa_gen_raw_") as td:
        ws = Path(td)
        if task.kind == "code":
            code = extract_python_code(res.content)
            if code:
                (ws / "solution.py").write_text(code, encoding="utf-8")
        passed, detail = task.grader(res.content, ws) if task.grader else (False, "no_grader")
    return {
        "task_id": task.task_id,
        "track": task.track,
        "mode": "raw",
        "passed": passed,
        "detail": detail,
        "wall_s": round(elapsed, 2),
        "prompt_tokens": res.prompt_tokens,
        "cached_tokens": res.cached_tokens,
        "completion_tokens": res.completion_tokens,
        "finish_reason": res.finish_reason,
    }


def run_freeadapt_task(
    base_url: str,
    task: GeneralTask,
    *,
    mode: str,
    forced_overlay: str | None = None,
    wsp_scale: float | None = 0.0,
    wsp_adapter: str | None = None,
    parallel_dual_lane: bool = True,
    parallel_threshold: float = 1.75,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="fa_gen_") as td:
        ws = Path(td)
        cfg = RunConfig(
            base_url=base_url,
            workspace_dir=ws,
            forced_overlay=forced_overlay,
            max_turns=8 if task.kind == "code" else 6,
            use_bwrap=True,
            cot_breaker=True,
            max_reasoning_chars=15_000,
            deep_mode=True,
            parallel_dual_lane=parallel_dual_lane,
            parallel_difficulty_threshold=parallel_threshold,
            wsp_scale=wsp_scale,
            wsp_adapter=wsp_adapter,
            progress_stderr=False,
        )
        t0 = time.perf_counter()
        res = FreeAdaptRunner(cfg).run(task.prompt)
        elapsed = time.perf_counter() - t0
        # If code task wrote code in reply instead of file, don't cheat — check workspace first.
        passed, detail = task.grader(res.final_answer, ws) if task.grader else (False, "no_grader")
        tool_calls = sum(int(tm.get("tool_calls") or 0) for tm in res.turn_metrics)
        deep_meta: dict[str, Any] = {}
        try:
            traj = json.loads(res.trajectory_path.read_text(encoding="utf-8"))
            deep_meta = traj.get("deep_meta") or {}
        except Exception:
            pass
    return {
        "task_id": task.task_id,
        "track": task.track,
        "mode": mode,
        "passed": passed,
        "detail": detail,
        "overlay": res.overlay_name,
        "tier": res.compute_tier,
        "route_reason": res.route_reason,
        "turns": res.turns,
        "tool_calls": tool_calls,
        "wall_s": round(elapsed, 2),
        "prompt_tokens": res.total_prompt_tokens,
        "cached_tokens": res.total_cached_tokens,
        "completion_tokens": res.total_completion_tokens,
        "deep_mode": deep_meta.get("mode"),
        "resolution": deep_meta.get("resolution"),
    }


def _load_done(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["task_id"]] = rec
    return done


def summarize_results(by_mode: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for mode, rows in by_mode.items():
        n = len(rows)
        passes = sum(1 for r in rows if r["passed"])
        wall = sum(float(r["wall_s"]) for r in rows)
        walls_sorted = sorted(float(r["wall_s"]) for r in rows)
        med = walls_sorted[n // 2] if n else 0.0
        in_tok = sum(int(r.get("prompt_tokens") or 0) for r in rows)
        cached = sum(int(r.get("cached_tokens") or 0) for r in rows)
        out_tok = sum(int(r.get("completion_tokens") or 0) for r in rows)
        by_track: dict[str, dict[str, Any]] = {}
        for r in rows:
            tk = by_track.setdefault(r["track"], {"pass": 0, "total": 0, "wall_s": 0.0})
            tk["total"] += 1
            tk["pass"] += int(bool(r["passed"]))
            tk["wall_s"] = round(tk["wall_s"] + float(r["wall_s"]), 2)
        summary[mode] = {
            "pass": passes,
            "total": n,
            "pass_pct": round(100.0 * passes / n, 1) if n else 0.0,
            "total_wall_s": round(wall, 2),
            "median_wall_s": round(med, 2),
            "passes_per_min": round(passes / (wall / 60.0), 2) if wall > 0 else 0.0,
            "prompt_tokens": in_tok,
            "cached_tokens": cached,
            "completion_tokens": out_tok,
            "by_track": by_track,
        }
    if "raw" in by_mode:
        raw_map = {r["task_id"]: bool(r["passed"]) for r in by_mode["raw"]}
        for mode, rows in by_mode.items():
            if mode == "raw":
                continue
            b = sum(1 for r in rows if r["passed"] and not raw_map.get(r["task_id"], False))
            c = sum(1 for r in rows if not r["passed"] and raw_map.get(r["task_id"], False))
            summary[mode]["vs_raw_mcnemar"] = {
                "gained": b,
                "lost": c,
                "p_exact": round(mcnemar_exact_p(b, c), 4),
            }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-domain General Intelligence TTC Benchmark")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--modes", default="raw,freeadapt", help="Comma-separated: raw,freeadapt,general")
    parser.add_argument("--tracks", default="", help="Optional comma-separated tracks (G1_math,G2_algo,G3_science,G4_chem,G5_novel)")
    parser.add_argument("--limit", type=int, default=0, help="Limit total tasks (0 = all)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--wsp-scale", type=float, default=0.0)
    parser.add_argument("--wsp-adapter", default=None)
    parser.add_argument("--raw-wsp-scale", type=float, default=None)
    parser.add_argument("--parallel-threshold", type=float, default=2.1)
    parser.add_argument("--no-parallel-lanes", action="store_true")
    parser.add_argument("--max-gpu-temp", type=int, default=76)
    parser.add_argument("--cooldown", type=float, default=2.0)
    args = parser.parse_args(argv)

    tracks = {t.strip() for t in args.tracks.split(",") if t.strip()} or None
    tasks = build_all_tasks(tracks)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    client = LocalEngineClient(args.base_url)
    try:
        caps = client.discover()
        print(
            f"[eval_general] model={caps.model_id} lanes={caps.decode_lanes} "
            f"tasks={len(tasks)} modes={modes} wsp={args.wsp_scale} adapter={args.wsp_adapter}",
            flush=True,
        )
        for mode in modes:
            log_path = args.out_dir / f"{mode}.jsonl"
            done = _load_done(log_path)
            with log_path.open("a", encoding="utf-8") as fh:
                for idx, task in enumerate(tasks, 1):
                    if task.task_id in done:
                        by_mode[mode].append(done[task.task_id])
                        continue
                    temp = thermal_guard(args.max_gpu_temp, args.cooldown)
                    if mode == "raw":
                        rec = run_raw_task(client, task, wsp_scale=args.raw_wsp_scale)
                    elif mode == "general":
                        rec = run_freeadapt_task(
                            args.base_url,
                            task,
                            mode="general",
                            forced_overlay="general_reason",
                            wsp_scale=args.wsp_scale,
                            wsp_adapter=args.wsp_adapter,
                            parallel_dual_lane=not args.no_parallel_lanes,
                            parallel_threshold=args.parallel_threshold,
                        )
                    else:
                        rec = run_freeadapt_task(
                            args.base_url,
                            task,
                            mode=mode,
                            forced_overlay=None,
                            wsp_scale=args.wsp_scale,
                            wsp_adapter=args.wsp_adapter,
                            parallel_dual_lane=not args.no_parallel_lanes,
                            parallel_threshold=args.parallel_threshold,
                        )
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    by_mode[mode].append(rec)
                    tag = "PASS" if rec["passed"] else "FAIL"
                    extra = f" ov={rec.get('overlay')} dm={rec.get('deep_mode')} res={rec.get('resolution')}" if mode != "raw" else ""
                    print(
                        f"[{mode} {idx:02d}/{len(tasks)}] {task.task_id:22s} {tag} "
                        f"{rec['wall_s']:5.1f}s out={rec['completion_tokens']:5d} gpu={temp}C{extra} | {rec['detail']}",
                        flush=True,
                    )
    finally:
        client.close()

    summary = summarize_results(by_mode)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== GENERAL BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
