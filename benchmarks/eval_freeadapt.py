"""Paired 3-arm benchmark: base:raw vs freeadapt:open vs freeadapt:auto on Ignis/Basalt."""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import json
import math
import random
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from freeadapt.engine import LocalEngineClient
from freeadapt.runner import DEFAULT_HARNESSES_DIR, FreeAdaptRunner, RunConfig


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value using stdlib math.comb."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def gpu_temp_c() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=3,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _extract_code_block(text: str, lang: str = "") -> str:
    pattern = rf"```{lang}\s*\n(.*?)```" if lang else r"```[a-zA-Z0-9_-]*\s*\n(.*?)```"
    m = re.search(pattern, text, re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", text, re.S)
    return m2.group(1).strip() if m2 else text.strip()


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    cand = _extract_code_block(text, "json")
    for s in (cand, text):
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


def _make_2x2_color_grid_png(path: Path, size: int = 64) -> Path:
    """2x2 grid: TL=RED, TR=GREEN, BL=BLUE, BR=YELLOW."""
    half = size // 2
    rows: list[bytes] = []
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            if y < half and x < half:
                row.extend((255, 0, 0))
            elif y < half and x >= half:
                row.extend((0, 255, 0))
            elif y >= half and x < half:
                row.extend((0, 0, 255))
            else:
                row.extend((255, 255, 0))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


def _generate_csv_audit(ws: Path, filename: str, seed: int, regions: list[str], n_rows: int) -> dict[str, Any]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    by_reg: dict[str, list[float]] = {r: [] for r in regions}
    for i in range(n_rows):
        reg = regions[i % len(regions)]
        base_lat = 40.0 + 20.0 * regions.index(reg)
        lat = round(base_lat + rng.uniform(-10.0, 12.0), 1)
        status = "OK"
        err = round(rng.uniform(0.0, 0.02), 4)
        # Inject deterministic anomalies
        if i % 37 == 5:
            lat = round(base_lat * 3.1, 1)  # OK + latency > 2.5x median
        elif i % 43 == 7:
            status = "DEGRADED"
            lat = round(base_lat * 3.2, 1)  # NOT OK, low error_rate -> should NOT flag
        elif i % 53 == 11:
            err = 0.072  # error_rate >= 0.05 -> flag regardless of status
        by_reg[reg].append(lat)
        rows.append({"id": f"row_{i:04d}", "region": reg, "status": status, "latency_ms": lat, "error_rate": err})

    with (ws / filename).open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "region", "status", "latency_ms", "error_rate"])
        w.writeheader()
        w.writerows(rows)

    medians = {reg: statistics.median(vals) for reg, vals in by_reg.items()}
    flagged = sorted(
        r["id"]
        for r in rows
        if (r["status"] == "OK" and float(r["latency_ms"]) > 2.5 * medians[r["region"]])
        or float(r["error_rate"]) >= 0.05
    )
    return {"flagged_ids": flagged, "region_medians": {k: round(v, 2) for k, v in sorted(medians.items())}}


@dataclass
class BenchTask:
    task_id: str
    track: str
    prompt: str
    setup: Callable[[Path], dict[str, Any]]
    verify: Callable[[Path, str, dict[str, Any]], tuple[bool, str]]
    raw_prompt_builder: Callable[[Path, dict[str, Any]], list[dict[str, Any]]] | None = None
    raw_apply: Callable[[Path, str, dict[str, Any]], None] | None = None
    max_turns: int = 8


def build_tasks(include_65k: bool = True, suite: str = "12") -> list[BenchTask]:
    tasks: list[BenchTask] = []

    # --- Track 1: Numerical & Symbolic ---
    # Exact analytical solution for y'' + 0.8y' + 25y = 0, y(0)=1, y'(0)=0 at t=2.5:
    # r = -0.4 +/- i*sqrt(24.84), y(t) = e^(-0.4t)*(cos(w*t) + (0.4/w)*sin(w*t))
    w = math.sqrt(25.0 - 0.16)
    ode_expected = math.exp(-0.4 * 2.5) * (math.cos(w * 2.5) + (0.4 / w) * math.sin(w * 2.5))

    def verify_float(expected: float, tol: float) -> Callable[[Path, str, dict[str, Any]], tuple[bool, str]]:
        def _v(_ws: Path, ans: str, _meta: dict[str, Any]) -> tuple[bool, str]:
            nums = re.findall(r"-?\d+\.\d+", ans)
            for s in reversed(nums):
                val = float(s)
                if abs(val - expected) <= tol:
                    return True, f"matched {val} (expected {expected:.5f})"
            return False, f"expected {expected:.5f} +/- {tol}, got nums={nums[-3:]}"

        return _v

    tasks.append(
        BenchTask(
            task_id="T1_damped_ode",
            track="T1_numerical",
            prompt=(
                "Solve the 2nd-order ODE y'' + 0.8*y' + 25*y = 0 with initial conditions y(0) = 1, y'(0) = 0. "
                "Compute y(2.5) rounded to 5 decimal places. Reply with the final number clearly."
            ),
            setup=lambda _ws: {},
            verify=verify_float(ode_expected, 1e-4),
        )
    )

    # Exact 5x5 determinant (precomputed: -5982)
    mat5 = [
        [3, -2, 1, 4, -1],
        [2, 5, -3, 1, 2],
        [-1, 3, 4, -2, 3],
        [4, -1, 2, 5, -2],
        [1, 2, -4, 3, 4],
    ]
    # Compute exact integer determinant with Bareiss algorithm
    def _det_int(m: list[list[int]]) -> int:
        n = len(m)
        a = [list(row) for row in m]
        sign = 1
        prev = 1
        for k in range(n - 1):
            if a[k][k] == 0:
                for i in range(k + 1, n):
                    if a[i][k] != 0:
                        a[k], a[i] = a[i], a[k]
                        sign = -sign
                        break
            for i in range(k + 1, n):
                for j in range(k + 1, n):
                    a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // prev
            prev = a[k][k]
        return sign * a[n - 1][n - 1]

    det_expected = _det_int(mat5)

    def verify_int(expected: int) -> Callable[[Path, str, dict[str, Any]], tuple[bool, str]]:
        def _v(_ws: Path, ans: str, _meta: dict[str, Any]) -> tuple[bool, str]:
            cleaned = ans.replace(",", "")
            nums = re.findall(r"-?\d+", cleaned)
            if str(expected) in nums:
                return True, f"matched {expected}"
            return False, f"expected {expected}, last nums={nums[-4:]}"

        return _v

    tasks.append(
        BenchTask(
            task_id="T1_matrix_det",
            track="T1_numerical",
            prompt=(
                f"Compute the exact integer determinant of the 5x5 matrix M = {mat5}. "
                "Reply with the exact integer."
            ),
            setup=lambda _ws: {},
            verify=verify_int(det_expected),
        )
    )

    def _is_prime(n: int) -> bool:
        if n < 2:
            return False
        for d in range(2, int(n**0.5) + 1):
            if n % d == 0:
                return False
        return True

    prime_sum_expected = sum(p for p in range(10_000, 15_001) if _is_prime(p) and p % 17 == 3)
    tasks.append(
        BenchTask(
            task_id="T1_prime_sum",
            track="T1_numerical",
            prompt=(
                "Compute the exact sum of all prime numbers p in [10000, 15000] such that p % 17 == 3. "
                "Reply with the exact integer."
            ),
            setup=lambda _ws: {},
            verify=verify_int(prime_sum_expected),
        )
    )

    # --- Track 2: Multi-File Bug Fixing ---
    LEDGER_BUG = (
        "from rates import to_usd\n\n"
        "def net_total_usd(entries: list[dict]) -> float:\n"
        "    total = 0.0\n"
        "    for e in entries:\n"
        "        amt = to_usd(e['amount'], e['currency'])\n"
        "        # Bug: refunds are added instead of subtracted, and rounding happens per item instead of end\n"
        "        if e['kind'] == 'refund':\n"
        "            total += round(amt, 2)\n"
        "        else:\n"
        "            total += round(amt, 2)\n"
        "    return round(total, 2)\n"
    )
    RATES_PY = (
        "RATES = {'USD': 1.0, 'EUR': 1.084, 'JPY': 0.0067}\n\n"
        "def to_usd(amount: float, currency: str) -> float:\n"
        "    if currency not in RATES:\n"
        "        raise ValueError(f'unknown currency: {currency}')\n"
        "    return amount * RATES[currency]\n"
    )
    TEST_LEDGER = (
        "import unittest\n"
        "from ledger import net_total_usd\n\n"
        "class TestLedger(unittest.TestCase):\n"
        "    def test_refund_and_precision(self):\n"
        "        entries = [\n"
        "            {'kind': 'sale', 'amount': 100, 'currency': 'EUR'},\n"
        "            {'kind': 'sale', 'amount': 1000, 'currency': 'JPY'},\n"
        "            {'kind': 'sale', 'amount': 1000, 'currency': 'JPY'},\n"
        "            {'kind': 'refund', 'amount': 50, 'currency': 'EUR'},\n"
        "        ]\n"
        "        # 108.4 + 6.7 + 6.7 - 54.2 = 67.60\n"
        "        self.assertEqual(net_total_usd(entries), 67.6)\n"
        "    def test_subcent_accumulation(self):\n"
        "        entries = [{'kind': 'sale', 'amount': 1, 'currency': 'JPY'} for _ in range(10)]\n"
        "        # 10 * 0.0067 = 0.067 -> rounds to 0.07 (per-item rounding gives 0.10)\n"
        "        self.assertEqual(net_total_usd(entries), 0.07)\n"
    )

    def setup_ledger(ws: Path) -> dict[str, Any]:
        (ws / "rates.py").write_text(RATES_PY, encoding="utf-8")
        (ws / "ledger.py").write_text(LEDGER_BUG, encoding="utf-8")
        (ws / "test_ledger.py").write_text(TEST_LEDGER, encoding="utf-8")
        return {}

    def apply_py_file(filename: str) -> Callable[[Path, str, dict[str, Any]], None]:
        def _apply(ws: Path, ans: str, _meta: dict[str, Any]) -> None:
            code = _extract_code_block(ans, "python")
            if code:
                (ws / filename).write_text(code + "\n", encoding="utf-8")

        return _apply

    def verify_unittest(ws: Path, _ans: str, _meta: dict[str, Any]) -> tuple[bool, str]:
        r = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", str(ws), "-p", "test_*.py"],
            capture_output=True,
            text=True,
            check=False,
        )
        return (r.returncode == 0), (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "ok")

    tasks.append(
        BenchTask(
            task_id="T2_ledger_bug",
            track="T2_bugfix",
            prompt=(
                "Fix the bugs in /workspace/ledger.py so /workspace/test_ledger.py passes. "
                "Verify with `quick_check.sh` and summarize the fix."
            ),
            setup=setup_ledger,
            verify=verify_unittest,
            raw_prompt_builder=lambda _ws, _m: [
                {
                    "role": "user",
                    "content": (
                        f"Fix ledger.py so test_ledger.py passes. Return ONLY the complete fixed ledger.py inside a ```python block.\n\n"
                        f"rates.py:\n```python\n{RATES_PY}```\n\nledger.py:\n```python\n{LEDGER_BUG}```\n\ntest_ledger.py:\n```python\n{TEST_LEDGER}```"
                    ),
                }
            ],
            raw_apply=apply_py_file("ledger.py"),
        )
    )

    LRU_BUG = (
        "from collections import OrderedDict\n\n"
        "class MiniLRU:\n"
        "    def __init__(self, cap: int):\n"
        "        self.cap = cap\n"
        "        self.data: OrderedDict[str, tuple[object, float | None]] = OrderedDict()\n\n"
        "    def put(self, key: str, value: object, expires_at: float | None = None) -> None:\n"
        "        if key in self.data:\n"
        "            self.data[key] = (value, expires_at)\n"
        "            return\n"
        "        if len(self.data) >= self.cap:\n"
        "            self.data.popitem(last=True)  # Bug: evicts MRU instead of LRU\n"
        "        self.data[key] = (value, expires_at)\n\n"
        "    def get(self, key: str, now: float = 0.0):\n"
        "        if key not in self.data:\n"
        "            return None\n"
        "        val, exp = self.data[key]\n"
        "        # Bug: ignores expiration and does not refresh recency\n"
        "        return val\n"
    )
    TEST_LRU = (
        "import unittest\n"
        "from mini_lru import MiniLRU\n\n"
        "class TestMiniLRU(unittest.TestCase):\n"
        "    def test_lru_eviction(self):\n"
        "        c = MiniLRU(2)\n"
        "        c.put('a', 1)\n"
        "        c.put('b', 2)\n"
        "        self.assertEqual(c.get('a'), 1)\n"
        "        c.put('c', 3)\n"
        "        self.assertIsNone(c.get('b'))\n"
        "        self.assertEqual(c.get('a'), 1)\n"
        "        self.assertEqual(c.get('c'), 3)\n"
        "    def test_ttl_and_update(self):\n"
        "        c = MiniLRU(2)\n"
        "        c.put('x', 10, expires_at=5.0)\n"
        "        self.assertEqual(c.get('x', now=4.9), 10)\n"
        "        self.assertIsNone(c.get('x', now=5.0))\n"
        "        c.put('x', 20, expires_at=10.0)\n"
        "        self.assertEqual(c.get('x', now=9.0), 20)\n"
    )

    def setup_lru(ws: Path) -> dict[str, Any]:
        (ws / "mini_lru.py").write_text(LRU_BUG, encoding="utf-8")
        (ws / "test_mini_lru.py").write_text(TEST_LRU, encoding="utf-8")
        return {}

    tasks.append(
        BenchTask(
            task_id="T2_lru_evict",
            track="T2_bugfix",
            prompt=(
                "Fix the bugs in /workspace/mini_lru.py so /workspace/test_mini_lru.py passes. "
                "Verify with `quick_check.sh` and summarize the fix."
            ),
            setup=setup_lru,
            verify=verify_unittest,
            raw_prompt_builder=lambda _ws, _m: [
                {
                    "role": "user",
                    "content": (
                        f"Fix mini_lru.py so test_mini_lru.py passes. Return ONLY the complete fixed mini_lru.py inside a ```python block.\n\n"
                        f"mini_lru.py:\n```python\n{LRU_BUG}```\n\ntest_mini_lru.py:\n```python\n{TEST_LRU}```"
                    ),
                }
            ],
            raw_apply=apply_py_file("mini_lru.py"),
        )
    )

    # --- Track 3: Hard Format & Constraint Compliance ---
    def verify_json_checksum(_ws: Path, ans: str, _meta: dict[str, Any]) -> tuple[bool, str]:
        obj = _extract_json_obj(ans)
        if not obj or set(obj.keys()) != {"items", "checksum"}:
            return False, f"missing/bad JSON keys: {obj}"
        items = obj["items"]
        if not isinstance(items, list) or len(items) != 7:
            return False, f"expected 7 items, got {len(items) if isinstance(items, list) else type(items)}"
        if len(set(items)) != 7 or items != sorted(items):
            return False, "items must be 7 distinct sorted strings"
        for w_item in items:
            if not isinstance(w_item, str) or len(w_item) != 6 or not w_item.islower() or not w_item.isalpha() or "e" in w_item:
                return False, f"invalid item {w_item!r}"
        expected_cs = sum(ord(ch) for w_item in items for ch in w_item)
        if obj["checksum"] != expected_cs:
            return False, f"checksum mismatch: got {obj['checksum']}, expected {expected_cs}"
        return True, f"ok checksum={expected_cs}"

    tasks.append(
        BenchTask(
            task_id="T3_json_checksum",
            track="T3_constraints",
            prompt=(
                "Return ONLY a JSON object with exact keys `items` and `checksum`:\n"
                "- `items`: a sorted list of exactly 7 distinct lowercase alphabetic words (a-z only), "
                "each of length 6, none containing the letter 'e'.\n"
                "- `checksum`: exact integer sum of ASCII values (ord(c)) of all 42 characters across all 7 words."
            ),
            setup=lambda _ws: {},
            verify=verify_json_checksum,
        )
    )

    def verify_5lines(_ws: Path, ans: str, _meta: dict[str, Any]) -> tuple[bool, str]:
        # Strip optional markdown code fences
        txt = _extract_code_block(ans) if "```" in ans else ans.strip()
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if len(lines) != 5:
            return False, f"expected 5 non-empty lines, got {len(lines)}"
        seen: set[str] = set()
        for idx, ln in enumerate(lines, 1):
            if not ln.startswith("S"):
                return False, f"line {idx} does not start with 'S': {ln!r}"
            words = re.findall(r"[A-Za-z']+", ln)
            if len(words) != idx + 3:
                return False, f"line {idx} has {len(words)} words, expected {idx + 3}"
            for wd in words:
                low = wd.lower()
                if low in seen:
                    return False, f"duplicate word {wd!r}"
                seen.add(low)
        return True, "ok 5 lines 30 unique words"

    tasks.append(
        BenchTask(
            task_id="T3_exact_lines_words",
            track="T3_constraints",
            prompt=(
                "Output ONLY 5 non-empty lines (no intro, no numbering, no bullets):\n"
                "- Line 1 has 4 words, line 2 has 5 words, line 3 has 6 words, line 4 has 7 words, line 5 has 8 words.\n"
                "- Every line must start with capital letter 'S'.\n"
                "- Every single word across all 5 lines must be unique (case-insensitive)."
            ),
            setup=lambda _ws: {},
            verify=verify_5lines,
        )
    )

    # --- Track 4: Routine Low-Diversity Workflow (csv_audit overlay test) ---
    def verify_csv_report(ws: Path, ans: str, meta: dict[str, Any]) -> tuple[bool, str]:
        rp = ws / "report.json"
        if rp.is_file():
            try:
                got = json.loads(rp.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                return False, f"invalid report.json: {exc}"
        else:
            got = _extract_json_obj(ans)
        if got == meta["expected"]:
            return True, f"exact match ({len(got['flagged_ids'])} flagged)"
        return False, f"mismatch: got_keys={list(got.keys()) if isinstance(got, dict) else None}"

    def make_csv_task(task_id: str, filename: str, seed: int, regions: list[str], n_rows: int) -> BenchTask:
        def _setup(ws: Path) -> dict[str, Any]:
            exp = _generate_csv_audit(ws, filename, seed, regions, n_rows)
            return {"expected": exp, "filename": filename}

        def _raw_prompt(ws: Path, meta: dict[str, Any]) -> list[dict[str, Any]]:
            content = (ws / meta["filename"]).read_text(encoding="utf-8")
            return [
                {
                    "role": "user",
                    "content": (
                        f"Perform the standard regional CSV latency & error-rate anomaly audit on {meta['filename']} "
                        f"and return ONLY the JSON report.\n\n```csv\n{content}```"
                    ),
                }
            ]

        return BenchTask(
            task_id=task_id,
            track="T4_routine_workflow",
            prompt=(
                f"Perform the standard regional CSV latency & error-rate anomaly audit on /workspace/{filename} "
                "and write the result to /workspace/report.json. Summarize the count when done."
            ),
            setup=_setup,
            verify=verify_csv_report,
            raw_prompt_builder=_raw_prompt,
        )

    tasks.append(make_csv_task("T4_csv_audit_a", "metrics_a.csv", 101, ["us-east", "eu-west", "ap-south"], 120))
    tasks.append(make_csv_task("T4_csv_audit_b", "metrics_b.csv", 202, ["us-west", "eu-central", "ap-east", "sa-east"], 150))

    # --- Track 5: Deep-Context 65K Multi-Needle Synthesis ---
    if include_65k:
        def setup_65k(ws: Path) -> dict[str, Any]:
            # ~65K tokens (~260K chars) static log corpus with 3 scattered CRITICAL_TOKEN entries.
            lines: list[str] = []
            needles = {
                120: ("ALPHA-719", 719),
                1650: ("BRAVO-482", 482),
                3120: ("CHARLIE-931", 931),
            }
            for i in range(3300):
                if i in needles:
                    tok, code = needles[i]
                    lines.append(f"[2026-12-24T00:{i%60:02d}:00Z] svc=router-{i%11} CRITICAL_TOKEN={tok} CODE={code}")
                else:
                    lines.append(
                        f"[2026-12-24T00:{i%60:02d}:00Z] svc=worker-{i%19} status=OK latency_ms={12+(i%35)} "
                        f"region=ap-southeast-{i%4} req_id=req_{i:06d}_ok_batch_{i%97}"
                    )
            corpus = "\n".join(lines)
            (ws / "deep_logs.txt").write_text(corpus, encoding="utf-8")
            return {"corpus": corpus, "expected_sum": 719 + 482 + 931, "tokens": ["ALPHA-719", "BRAVO-482", "CHARLIE-931"]}

        def verify_65k(_ws: Path, ans: str, meta: dict[str, Any]) -> tuple[bool, str]:
            ok_toks = all(t in ans for t in meta["tokens"])
            ok_sum = str(meta["expected_sum"]) in ans.replace(",", "")
            if ok_toks and ok_sum:
                return True, f"all 3 tokens + sum {meta['expected_sum']}"
            return False, f"tokens_ok={ok_toks}, sum_ok={ok_sum}"

        tasks.append(
            BenchTask(
                task_id="T5_deep_65k",
                track="T5_deep_context",
                prompt=(
                    "Inspect /workspace/deep_logs.txt (large service log). Find ALL `CRITICAL_TOKEN` entries, "
                    "list their exact token names, and compute the exact integer sum of their `CODE` values."
                ),
                setup=setup_65k,
                verify=verify_65k,
                raw_prompt_builder=lambda _ws, m: [
                    {
                        "role": "user",
                        "content": (
                            f"Find ALL CRITICAL_TOKEN entries in the log below, list their exact token names, "
                            f"and compute the exact integer sum of their CODE values.\n\n{m['corpus']}"
                        ),
                    }
                ],
            )
        )

    # --- Track 6: Vision + Trivial Passthrough ---
    def setup_vision(ws: Path) -> dict[str, Any]:
        png = _make_2x2_color_grid_png(ws / "grid.png", size=64)
        return {"png": png}

    def verify_vision(_ws: Path, ans: str, _meta: dict[str, Any]) -> tuple[bool, str]:
        low = ans.lower()
        ok = all(c in low for c in ("red", "green", "blue", "yellow"))
        return ok, "all 4 quadrant colors identified" if ok else f"missing color in: {ans[:120]!r}"

    def raw_vision_prompt(_ws: Path, meta: dict[str, Any]) -> list[dict[str, Any]]:
        b64 = base64.b64encode(Path(meta["png"]).read_bytes()).decode("ascii")
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Identify the color in each of the 4 quadrants (top-left, top-right, bottom-left, bottom-right) of this image.",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ]

    tasks.append(
        BenchTask(
            task_id="T6_vision_grid",
            track="T6_vision_passthrough",
            prompt=(
                "Inspect /workspace/grid.png (use `ctx attach-image /workspace/grid.png`, then drop it after viewing) "
                "and identify the color in each of the 4 quadrants: top-left, top-right, bottom-left, bottom-right."
            ),
            setup=setup_vision,
            verify=verify_vision,
            raw_prompt_builder=raw_vision_prompt,
        )
    )

    tasks.append(
        BenchTask(
            task_id="T6_passthrough_trivial",
            track="T6_vision_passthrough",
            prompt="What is the HTTP status code for 'Too Many Requests'? Reply with the 3-digit number only.",
            setup=lambda _ws: {},
            verify=verify_int(429),
            max_turns=3,
        )
    )

    if suite != "30":
        return tasks

    # === Extended 18 tasks for 30-task statistically powered benchmark (McNemar p < 0.05) ===

    # --- Track 1 (+4 = 7 total) ---
    def _fib_mod(n: int, mod: int) -> int:
        def _fd(k: int) -> tuple[int, int]:
            if k == 0:
                return (0, 1)
            a, b = _fd(k >> 1)
            c = (a * ((2 * b - a) % mod)) % mod
            d = (a * a + b * b) % mod
            return (d, (c + d) % mod) if (k & 1) else (c, d)
        return _fd(n)[0]

    tasks.append(
        BenchTask(
            task_id="T1_fibonacci_mod",
            track="T1_numerical",
            prompt="Compute F(100000) mod 1000000007 where F(0)=0, F(1)=1. Reply with the exact integer.",
            setup=lambda _ws: {},
            verify=verify_int(_fib_mod(100_000, 1_000_000_007)),
        )
    )

    # Real root of x^5 + 2x^3 - 7x - 11 = 0 by bisection
    lo, hi = 1.0, 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if mid**5 + 2 * mid**3 - 7 * mid - 11 < 0:
            lo = mid
        else:
            hi = mid
    poly_root_expected = 0.5 * (lo + hi)
    tasks.append(
        BenchTask(
            task_id="T1_poly_root",
            track="T1_numerical",
            prompt="Find the real root of x^5 + 2*x^3 - 7*x - 11 = 0 rounded to 6 decimal places. Reply with the number clearly.",
            setup=lambda _ws: {},
            verify=verify_float(poly_root_expected, 1e-5),
        )
    )

    comb_expected = math.comb(500, 123) % 998_244_353
    tasks.append(
        BenchTask(
            task_id="T1_comb_mod",
            track="T1_numerical",
            prompt="Compute the exact binomial coefficient C(500, 123) mod 998244353. Reply with the exact integer.",
            setup=lambda _ws: {},
            verify=verify_int(comb_expected),
        )
    )

    # Exact 4x4 linear system with integer solution x = [3, -2, 5, 4] -> x0+2x1+3x2+4x3 = 3-4+15+16 = 30
    lin_a = [[2, 1, -1, 3], [1, -3, 2, 1], [4, 2, 1, -2], [-1, 5, 3, 2]]
    lin_x = [3, -2, 5, 4]
    lin_b = [sum(row[j] * lin_x[j] for j in range(4)) for row in lin_a]
    tasks.append(
        BenchTask(
            task_id="T1_linear_sys",
            track="T1_numerical",
            prompt=(
                f"Solve the 4x4 linear system A*x = b where A = {lin_a} and b = {lin_b}. "
                "Compute the exact integer value of x[0] + 2*x[1] + 3*x[2] + 4*x[3]. Reply with the integer."
            ),
            setup=lambda _ws: {},
            verify=verify_int(30),
        )
    )

    # --- Track 2 (+4 = 6 total) ---
    SEMVER_BUG = (
        "def sort_versions(versions: list[str]) -> list[str]:\n"
        "    # Bug: sorts lexicographically instead of numeric semver + prerelease before release\n"
        "    return sorted(versions)\n"
    )
    TEST_SEMVER = (
        "import unittest\n"
        "from semver_util import sort_versions\n\n"
        "class TestSemver(unittest.TestCase):\n"
        "    def test_numeric_and_prerelease(self):\n"
        "        inp = ['1.10.0', '1.2.0', '1.0.0', '1.0.0-alpha', '1.0.0-beta', '2.0.0']\n"
        "        exp = ['1.0.0-alpha', '1.0.0-beta', '1.0.0', '1.2.0', '1.10.0', '2.0.0']\n"
        "        self.assertEqual(sort_versions(inp), exp)\n"
    )
    tasks.append(
        BenchTask(
            task_id="T2_semver_sort",
            track="T2_bugfix",
            prompt="Fix /workspace/semver_util.py so /workspace/test_semver_util.py passes. Verify with `quick_check.sh` and summarize.",
            setup=lambda ws: (
                (ws / "semver_util.py").write_text(SEMVER_BUG, encoding="utf-8"),
                (ws / "test_semver_util.py").write_text(TEST_SEMVER, encoding="utf-8"),
            ) and {},
            verify=verify_unittest,
            raw_prompt_builder=lambda _ws, _m: [{"role": "user", "content": f"Fix semver_util.py so test_semver_util.py passes. Return ONLY complete fixed semver_util.py in a ```python block.\n\nsemver_util.py:\n```python\n{SEMVER_BUG}```\n\ntest_semver_util.py:\n```python\n{TEST_SEMVER}```"}],
            raw_apply=apply_py_file("semver_util.py"),
        )
    )

    INTERVAL_BUG = (
        "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        "    if not intervals:\n"
        "        return []\n"
        "    # Bug: does not sort input and fails to merge touching intervals\n"
        "    out = [intervals[0]]\n"
        "    for s, e in intervals[1:]:\n"
        "        ps, pe = out[-1]\n"
        "        if s < pe:\n"
        "            out[-1] = (ps, e)\n"
        "        else:\n"
        "            out.append((s, e))\n"
        "    return out\n"
    )
    TEST_INTERVAL = (
        "import unittest\n"
        "from intervals import merge_intervals\n\n"
        "class TestIntervals(unittest.TestCase):\n"
        "    def test_unsorted_and_touching(self):\n"
        "        self.assertEqual(merge_intervals([(5, 8), (1, 5), (10, 12), (2, 4)]), [(1, 8), (10, 12)])\n"
        "    def test_empty(self):\n"
        "        self.assertEqual(merge_intervals([]), [])\n"
    )
    tasks.append(
        BenchTask(
            task_id="T2_interval_merge",
            track="T2_bugfix",
            prompt="Fix /workspace/intervals.py so /workspace/test_intervals.py passes. Verify with `quick_check.sh` and summarize.",
            setup=lambda ws: (
                (ws / "intervals.py").write_text(INTERVAL_BUG, encoding="utf-8"),
                (ws / "test_intervals.py").write_text(TEST_INTERVAL, encoding="utf-8"),
            ) and {},
            verify=verify_unittest,
            raw_prompt_builder=lambda _ws, _m: [{"role": "user", "content": f"Fix intervals.py so test_intervals.py passes. Return ONLY complete fixed intervals.py in a ```python block.\n\nintervals.py:\n```python\n{INTERVAL_BUG}```\n\ntest_intervals.py:\n```python\n{TEST_INTERVAL}```"}],
            raw_apply=apply_py_file("intervals.py"),
        )
    )

    RLE_BUG = (
        "def encode_rle(s: str) -> str:\n"
        "    if not s:\n"
        "        return ''\n"
        "    out, cur, n = [], s[0], 1\n"
        "    for ch in s[1:]:\n"
        "        if ch == cur: n += 1\n"
        "        else:\n"
        "            out.append(f'{n}{cur}')\n"
        "            cur, n = ch, 1\n"
        "    out.append(f'{n}{cur}')\n"
        "    return ''.join(out)\n\n"
        "def decode_rle(s: str) -> str:\n"
        "    # Bug: assumes single-digit counts only\n"
        "    return ''.join(int(s[i]) * s[i + 1] for i in range(0, len(s), 2))\n"
    )
    TEST_RLE = (
        "import unittest\n"
        "from rle_codec import encode_rle, decode_rle\n\n"
        "class TestRLE(unittest.TestCase):\n"
        "    def test_multidigit_roundtrip(self):\n"
        "        raw = 'a' * 12 + 'b' * 3 + 'c' * 25\n"
        "        enc = encode_rle(raw)\n"
        "        self.assertEqual(enc, '12a3b25c')\n"
        "        self.assertEqual(decode_rle(enc), raw)\n"
        "    def test_empty(self):\n"
        "        self.assertEqual(decode_rle(''), '')\n"
    )
    tasks.append(
        BenchTask(
            task_id="T2_rle_codec",
            track="T2_bugfix",
            prompt="Fix /workspace/rle_codec.py so /workspace/test_rle_codec.py passes. Verify with `quick_check.sh` and summarize.",
            setup=lambda ws: (
                (ws / "rle_codec.py").write_text(RLE_BUG, encoding="utf-8"),
                (ws / "test_rle_codec.py").write_text(TEST_RLE, encoding="utf-8"),
            ) and {},
            verify=verify_unittest,
            raw_prompt_builder=lambda _ws, _m: [{"role": "user", "content": f"Fix rle_codec.py so test_rle_codec.py passes. Return ONLY complete fixed rle_codec.py in a ```python block.\n\nrle_codec.py:\n```python\n{RLE_BUG}```\n\ntest_rle_codec.py:\n```python\n{TEST_RLE}```"}],
            raw_apply=apply_py_file("rle_codec.py"),
        )
    )

    TOPO_BUG = (
        "def topo_sort(deps: dict[str, list[str]]) -> list[str]:\n"
        "    # Bug: ignores cycles and breaks ties arbitrarily instead of lexicographically\n"
        "    return sorted(deps.keys())\n"
    )
    TEST_TOPO = (
        "import unittest\n"
        "from dag_order import topo_sort\n\n"
        "class TestTopo(unittest.TestCase):\n"
        "    def test_lex_order(self):\n"
        "        deps = {'c': ['a', 'b'], 'b': ['a'], 'a': [], 'd': ['b']}\n"
        "        self.assertEqual(topo_sort(deps), ['a', 'b', 'c', 'd'])\n"
        "    def test_cycle_raises(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            topo_sort({'a': ['b'], 'b': ['a']})\n"
    )
    tasks.append(
        BenchTask(
            task_id="T2_topo_sort",
            track="T2_bugfix",
            prompt="Fix /workspace/dag_order.py so /workspace/test_dag_order.py passes. Verify with `quick_check.sh` and summarize.",
            setup=lambda ws: (
                (ws / "dag_order.py").write_text(TOPO_BUG, encoding="utf-8"),
                (ws / "test_dag_order.py").write_text(TEST_TOPO, encoding="utf-8"),
            ) and {},
            verify=verify_unittest,
            raw_prompt_builder=lambda _ws, _m: [{"role": "user", "content": f"Fix dag_order.py so test_dag_order.py passes. Return ONLY complete fixed dag_order.py in a ```python block.\n\ndag_order.py:\n```python\n{TOPO_BUG}```\n\ntest_dag_order.py:\n```python\n{TEST_TOPO}```"}],
            raw_apply=apply_py_file("dag_order.py"),
        )
    )

    # --- Track 3 (+3 = 5 total) ---
    import hashlib

    sha_hex = hashlib.sha256(b"freeadapt:2026:verify").hexdigest()
    sha_exp = {"hex_prefix": sha_hex[:16], "digit_sum": sum(int(c) for c in sha_hex if c.isdigit())}
    tasks.append(
        BenchTask(
            task_id="T3_sha256_prefix",
            track="T3_constraints",
            prompt=(
                "Compute the SHA-256 hex digest of the exact UTF-8 string `freeadapt:2026:verify`. "
                "Return ONLY a JSON object with exact keys `hex_prefix` (first 16 lowercase hex chars) "
                "and `digit_sum` (integer sum of all decimal digits 0-9 appearing in the full 64-char hex digest)."
            ),
            setup=lambda _ws: {},
            verify=lambda _ws, ans, _m: (_extract_json_obj(ans) == sha_exp, f"got={_extract_json_obj(ans)}"),
        )
    )

    b64_src = "FreeAdapt combines minimal bash autonomy with routed deterministic overlays."
    b64_str = base64.b64encode(b64_src.encode("utf-8")).decode("ascii")
    b64_exp = {"crc32": zlib.crc32(b64_src.encode("utf-8")) & 0xFFFFFFFF, "words": len(b64_src.split())}
    tasks.append(
        BenchTask(
            task_id="T3_base64_crc32",
            track="T3_constraints",
            prompt=(
                f"Decode the Base64 string `{b64_str}` as UTF-8. "
                "Return ONLY a JSON object with exact keys `crc32` (unsigned 32-bit CRC32 integer of the decoded bytes) "
                "and `words` (integer count of whitespace-separated words)."
            ),
            setup=lambda _ws: {},
            verify=lambda _ws, ans, _m: (_extract_json_obj(ans) == b64_exp, f"got={_extract_json_obj(ans)}"),
        )
    )

    pals = [n for n in range(1000, 100_000) if str(n) == str(n)[::-1] and n % 13 == 0]
    pal_exp = {"count": len(pals), "sum": sum(pals)}
    tasks.append(
        BenchTask(
            task_id="T3_palindrome_sum",
            track="T3_constraints",
            prompt=(
                "Find all base-10 palindromic integers in [1000, 99999] divisible by 13. "
                "Return ONLY a JSON object with exact keys `count` and `sum`."
            ),
            setup=lambda _ws: {},
            verify=lambda _ws, ans, _m: (_extract_json_obj(ans) == pal_exp, f"got={_extract_json_obj(ans)}"),
        )
    )

    # --- Track 4 (+4 = 6 total) ---
    tasks.append(make_csv_task("T4_csv_audit_c", "metrics_c.csv", 303, ["us-east", "eu-north", "ap-south"], 140))
    tasks.append(make_csv_task("T4_csv_audit_d", "metrics_d.csv", 404, ["us-west", "eu-west", "ap-east", "sa-east", "ca-central"], 160))
    tasks.append(make_csv_task("T4_csv_audit_e", "metrics_e.csv", 505, ["us-central", "eu-south", "ap-west", "me-south"], 130))
    tasks.append(make_csv_task("T4_csv_audit_f", "metrics_f.csv", 606, ["us-east", "us-west", "eu-central", "ap-northeast"], 180))

    # --- Track 5 (+2 = 3 total) ---
    if include_65k:
        def setup_deep_err(ws: Path) -> dict[str, Any]:
            rng = random.Random(707)
            svcs = [f"api-{i:02d}" for i in range(12)]
            counts = {s: 0 for s in svcs}
            lines: list[str] = []
            for i in range(2400):
                s = svcs[i % len(svcs)]
                is_500 = (s == "api-07" and i % 19 == 0) or (s != "api-07" and rng.random() < 0.012)
                st = 500 if is_500 else 200
                if st == 500:
                    counts[s] += 1
                lines.append(f"[2026-12-24T01:{i%60:02d}:00Z] svc={s} status={st} ms={15+(i%40)} trace=tr_{i:06d}")
            corpus = "\n".join(lines)
            (ws / "service_errors.log").write_text(corpus, encoding="utf-8")
            top_svc, top_cnt = max(counts.items(), key=lambda kv: kv[1])
            return {"corpus": corpus, "top_svc": top_svc, "top_cnt": top_cnt}

        tasks.append(
            BenchTask(
                task_id="T5_deep_error_rate",
                track="T5_deep_context",
                prompt=(
                    "Inspect /workspace/service_errors.log. Find which service (`svc=...`) has the highest count of "
                    "`status=500` lines, and report both the service name and exact integer count."
                ),
                setup=setup_deep_err,
                verify=lambda _ws, ans, m: (
                    (m["top_svc"] in ans and str(m["top_cnt"]) in ans),
                    f"expected {m['top_svc']}={m['top_cnt']}",
                ),
                raw_prompt_builder=lambda _ws, m: [{"role": "user", "content": f"Find which service (`svc=...`) has the highest count of `status=500` lines in the log below. Report the service name and exact count.\n\n{m['corpus']}"}],
            )
        )

        def setup_deep_multi(ws: Path) -> dict[str, Any]:
            log_dir = ws / "logs"
            log_dir.mkdir()
            keys = [37, 53, 71, 89]
            parts: list[str] = []
            for fidx, k in enumerate(keys, 1):
                lines = []
                for i in range(550):
                    if i == fidx * 111:
                        lines.append(f"[2026-12-24T02:00:{fidx:02d}Z] shard={fidx} AUDIT_KEY={k}")
                    else:
                        lines.append(f"[2026-12-24T02:{i%60:02d}:00Z] shard={fidx} status=OK seq={i:05d} payload=ok_item_{i%89}")
                txt = "\n".join(lines)
                (log_dir / f"shard_{fidx}.log").write_text(txt, encoding="utf-8")
                parts.append(f"=== shard_{fidx}.log ===\n{txt}")
            prod_mod = (37 * 53 * 71 * 89) % 100_000
            return {"corpus": "\n".join(parts), "expected": prod_mod}

        tasks.append(
            BenchTask(
                task_id="T5_deep_multi_file",
                track="T5_deep_context",
                prompt=(
                    "Inspect all files in /workspace/logs/. Find all 4 `AUDIT_KEY` integer values across the shards "
                    "and compute (product of all 4 keys) mod 100000. Reply with the exact integer."
                ),
                setup=setup_deep_multi,
                verify=lambda _ws, ans, m: verify_int(m["expected"])(_ws, ans, m),
                raw_prompt_builder=lambda _ws, m: [{"role": "user", "content": f"Find all 4 AUDIT_KEY integers across the shard logs below and compute (product of all 4 keys) mod 100000. Reply with the exact integer.\n\n{m['corpus']}"}],
            )
        )

    # --- Track 6 (+1 = 3 total) ---
    tasks.append(
        BenchTask(
            task_id="T6_passthrough_rfc",
            track="T6_vision_passthrough",
            prompt="What default TCP port number is assigned to HTTPS? Reply with the integer only.",
            setup=lambda _ws: {},
            verify=verify_int(443),
            max_turns=3,
        )
    )

    return tasks


def run_benchmark(
    *,
    base_url: str,
    effort: str,
    arms: list[str],
    include_65k: bool,
    cooldown_s: float,
    out_dir: Path,
    suite: str = "12",
    max_gpu_temp: int = 76,
    wsp_scale: float | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(include_65k=include_65k, suite=suite)

    with LocalEngineClient(base_url) as client:
        caps = client.discover(force=True)
        print(
            f"[bench] engine={caps.kind} model={caps.model_id} max_ctx={caps.max_ctx} "
            f"vision={caps.supports_vision} slots={caps.decode_lanes} tasks={len(tasks)} arms={arms}",
            flush=True,
        )

        # Model-matched certified sampling
        sample_kw: dict[str, Any] = {}
        if caps.kind == "basalt" and "muse" in caps.model_id.lower():
            sample_kw = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

        records: list[dict[str, Any]] = []
        results_file = out_dir / "results.jsonl"

        for task in tasks:
            for arm in arms:
                for _cool in range(3):
                    temp_c = gpu_temp_c()
                    if temp_c is None or temp_c < max_gpu_temp:
                        break
                    print(f"[thermal] GPU at {temp_c}C (>= {max_gpu_temp}C), cooling 15s...", flush=True)
                    time.sleep(15.0)

                with tempfile.TemporaryDirectory(prefix=f"fa_{task.task_id}_{arm}_") as td:
                    ws = Path(td) / "ws"
                    sess = Path(td) / "sess"
                    ws.mkdir()
                    meta = task.setup(ws)
                    t0 = time.perf_counter()
                    err_str = ""
                    kv_hits: list[float] = []
                    prompt_tok = cached_tok = comp_tok = peak_ctx = turns = repairs = 0
                    overlay_name = "raw"
                    route_reason = "raw"
                    answer = ""

                    try:
                        if arm == "base:raw":
                            msgs = (
                                task.raw_prompt_builder(ws, meta)
                                if task.raw_prompt_builder
                                else [{"role": "user", "content": task.prompt}]
                            )
                            payload: dict[str, Any] = {"messages": msgs, **sample_kw}
                            r = client.stream_chat(
                                payload,
                                session_id=f"bench-raw-{uuid.uuid4().hex[:8]}",
                                pinned_effort=effort if caps.supports_reasoning_effort else None,
                            )
                            answer = r.content
                            prompt_tok = r.prompt_tokens
                            cached_tok = r.cached_tokens
                            comp_tok = r.completion_tokens
                            peak_ctx = r.prompt_tokens + r.completion_tokens
                            turns = 1
                            if task.raw_apply:
                                task.raw_apply(ws, answer, meta)
                        else:
                            forced = "open" if arm == "freeadapt:open" else None
                            cfg = RunConfig(
                                base_url=base_url,
                                workspace_dir=ws,
                                session_dir=sess,
                                harnesses_dir=DEFAULT_HARNESSES_DIR,
                                forced_overlay=forced,
                                max_turns=task.max_turns,
                                use_bwrap=True,
                                pinned_effort=effort,
                                temperature=sample_kw.get("temperature"),
                                top_p=sample_kw.get("top_p"),
                                top_k=sample_kw.get("top_k"),
                                wsp_scale=wsp_scale,
                            )
                            res = FreeAdaptRunner(cfg, client=client).run(task.prompt)
                            answer = res.final_answer
                            prompt_tok = res.total_prompt_tokens
                            cached_tok = res.total_cached_tokens
                            comp_tok = res.total_completion_tokens
                            peak_ctx = res.peak_context_tokens
                            turns = res.turns
                            repairs = res.verifier_repairs
                            overlay_name = res.overlay_name
                            route_reason = res.route_reason
                            kv_hits = [m["kv_hit_pct"] for m in res.turn_metrics[1:]]
                    except Exception as exc:
                        err_str = f"{type(exc).__name__}: {exc}"

                    elapsed_s = time.perf_counter() - t0
                    passed, detail = (False, err_str) if err_str else task.verify(ws, answer, meta)
                    t_end_c = gpu_temp_c()

                    rec = {
                        "task_id": task.task_id,
                        "track": task.track,
                        "arm": arm,
                        "passed": passed,
                        "detail": detail,
                        "elapsed_s": round(elapsed_s, 2),
                        "turns": turns,
                        "repairs": repairs,
                        "overlay": overlay_name,
                        "route_reason": route_reason,
                        "prompt_tokens": prompt_tok,
                        "cached_tokens": cached_tok,
                        "completion_tokens": comp_tok,
                        "peak_ctx": peak_ctx,
                        "later_kv_hits": kv_hits,
                        "gpu_temp_c": t_end_c,
                        "error": err_str,
                    }
                    records.append(rec)
                    with results_file.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    status = "PASS" if passed else "FAIL"
                    print(
                        f"  [{status}] {task.task_id:22s} | {arm:14s} | {elapsed_s:6.1f}s | "
                        f"t={turns} ov={overlay_name:13s} | in={prompt_tok:6d} hit={kv_hits} | {detail[:60]}",
                        flush=True,
                    )

                if cooldown_s > 0:
                    time.sleep(cooldown_s)

    summary = summarize_results(records, caps.kind, caps.model_id, caps.max_ctx, effort, arms)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def summarize_results(
    records: list[dict[str, Any]],
    engine_kind: str,
    model_id: str,
    max_ctx: int,
    effort: str,
    arms: list[str],
) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    for r in records:
        by_arm[r["arm"]].append(r)

    arm_stats: dict[str, Any] = {}
    for arm, rs in by_arm.items():
        n = len(rs)
        passed = sum(1 for r in rs if r["passed"])
        times = sorted(r["elapsed_s"] for r in rs)
        all_hits = [h for r in rs for h in r["later_kv_hits"]]
        temps = [r["gpu_temp_c"] for r in rs if r["gpu_temp_c"] is not None]
        arm_stats[arm] = {
            "passed": passed,
            "total": n,
            "pass_rate_pct": round(100.0 * passed / max(1, n), 1),
            "median_s": round(statistics.median(times), 2) if times else 0.0,
            "total_s": round(sum(times), 1),
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in rs),
            "total_cached_tokens": sum(r["cached_tokens"] for r in rs),
            "total_completion_tokens": sum(r["completion_tokens"] for r in rs),
            "mean_later_kv_hit_pct": round(statistics.mean(all_hits), 1) if all_hits else 0.0,
            "errors": sum(1 for r in rs if r["error"]),
            "peak_gpu_temp_c": max(temps) if temps else None,
        }

    # Paired comparisons
    paired: dict[str, Any] = {}
    by_task: dict[str, dict[str, bool]] = {}
    for r in records:
        by_task.setdefault(r["task_id"], {})[r["arm"]] = bool(r["passed"])

    for a, b in (("freeadapt:auto", "base:raw"), ("freeadapt:open", "base:raw"), ("freeadapt:auto", "freeadapt:open")):
        if a in arms and b in arms:
            wins = sum(1 for t in by_task.values() if t.get(a) and not t.get(b))
            losses = sum(1 for t in by_task.values() if t.get(b) and not t.get(a))
            paired[f"{a}_vs_{b}"] = {
                "wins": wins,
                "losses": losses,
                "mcnemar_p": round(mcnemar_exact_p(wins, losses), 4),
            }

    return {
        "engine": engine_kind,
        "model": model_id,
        "max_ctx": max_ctx,
        "effort": effort,
        "arm_stats": arm_stats,
        "paired": paired,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired 3-arm FreeAdapt benchmark")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--arms", nargs="+", default=["base:raw", "freeadapt:open", "freeadapt:auto"])
    parser.add_argument("--suite", choices=["12", "30"], default="12")
    parser.add_argument("--no-65k", action="store_true")
    parser.add_argument("--cooldown", type=float, default=2.0)
    parser.add_argument("--max-gpu-temp", type=int, default=76)
    parser.add_argument("--wsp-scale", type=float, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out_dir or (Path(__file__).resolve().parent / "runs" / f"run-{stamp}")
    summary = run_benchmark(
        base_url=args.base_url,
        effort=args.effort,
        arms=args.arms,
        include_65k=not args.no_65k,
        cooldown_s=args.cooldown,
        out_dir=out_dir,
        suite=args.suite,
        max_gpu_temp=args.max_gpu_temp,
        wsp_scale=args.wsp_scale,
    )
    print("\n=== BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
