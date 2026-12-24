# FreeAdapt

**Minimalist, KV-cache-aware agent harness combining Freehand autonomy with per-model Mixture-of-Harnesses overlays for local 16 GB inference (Ignis & Basalt, up to 262K context).**

FreeAdapt combines two complementary research results into one lightweight local runtime:

1. **Freehand ([arXiv:2612.02442v2](https://arxiv.org/abs/2612.02442)):** ~250-token descriptive base prompt, single JSON tool schema `bash(command, timeout_s)` inside zero-daemon `bubblewrap` (`bwrap --unshare-all`), editable native `transcript.json` with atomic `ctx` CLI, and a KV-aware turn meter.
2. **Better Harnesses, Smaller Models ([arXiv:2607.08938v1](https://arxiv.org/abs/2607.08938)):** Lightweight per-model task-cluster overlays (<=1.2K tokens, CLI scripts on `PATH`, deterministic hooks, no sub-agents for 26B–30B SLMs) plus offline GEPA Pareto evolution with Subtract-Before-Add pruning.

See [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) for full methodology, per-track breakdowns, and reproducibility logs.

## Key Results (RTX 5060 Ti 16 GB, 262K Context, 0 Errors)

**30-Task Statistically Powered Suite — DaisyRose Heretic V2 27B (Ignis `v0.11.2`, Runtime v1.1 + GEPA):**

| Arm | Pass Rate | McNemar `p` vs Raw | Wall Time | Prompt Tokens | Completion Tokens | Mean Turn-2+ KV Hit |
|---|---:|---:|---:|---:|---:|---:|
| `base:raw` | 18/30 (60.0%) | — | 4,864.1s | 431,748 | 440,628 | 0.0% |
| `freeadapt:open` | 26/30 (86.7%) | 0.0078 (+8/-0) | 936.1s (5.20x) | 297,461 (-31%) | 81,828 (-81%) | 71.6% |
| **`freeadapt:auto`** | **29/30 (96.7%)** | **0.0034 (+12/-1)** | **310.7s (15.66x)** | **116,844 (-73%)** | **25,950 (-94%)** | **73.7%** |

**12-Task Cross-Engine Baseline (Pooled: DaisyRose 27B Ignis + Muse Glimmer 1.5 30B Basalt):**
- `base:raw`: 18/24 (75.0%), 2,559.4s
- `freeadapt:open`: 20/24 (83.3%), 530.6s (4.82x faster)
- `freeadapt:auto`: **23/24 (95.8%)**, **376.9s (6.79x faster)**, -69% prompt tokens, -89% completion tokens

## Architecture

- `freeadapt/engine.py` — Auto-discovering dual-engine streaming client for **Ignis** and **Basalt** on `127.0.0.1:8080`. Sanitizes HTTP 400 triggers, handles `x-session-id` affinity, `POST /v1/systemone` (Ignis), `POST /tokenize` and grammar-constrained `response_format: json_schema` routing (Basalt), and `KvRoomError` recovery.
- `freeadapt/sandbox.py` — Zero-daemon `bwrap --unshare-all` bash runner with `/workspace`, `/freehand`, overlay `$HARNESS_BIN`, sequential `turn_XXX_call_YY.log` output logs, and stdlib-only `ctx` shim.
- `freeadapt/ctx.py` — Atomic `transcript.json` manager, positional tool-call/result validator, 260K Prefix Break-Even Guard, and 88% zero-LLM overflow masking net.
- `freeadapt/overlays.py` — Per-model overlay loader (`harnesses/<model_id>/` overriding `harnesses/_default/`), 0-VRAM ingress router (Ignis `/v1/systemone` -> Basalt `json_schema` -> word-boundary regex fallback), anti-loop detector, and response-aware on-stop `verifier.py` gate (stages `/freehand/candidate_answer.txt` and `/freehand/task.txt`).
- `freeadapt/runner.py` — Freehand loop with engine-aware reasoning history retention (omits stale `reasoning_content` on Ignis while preserving CoT in `trajectory.json`), `--resume` warm-KV sessions, stderr prefill progress, and `tool_choice="none"` synthesis on `max_turns`.
- `freeadapt/optimize.py` — Offline GEPA Pareto optimizer (`freeadapt-opt`) with Subtract-Before-Add pruning, AST verification, train screening, and atomic per-model promotion.

## Included Overlays

| Overlay | Scope | Purpose |
|---|---|---|
| `harnesses/_default/python_verify` | Default | Python editing/verification with `quick_check.sh` and unittest on-stop verifier |
| `harnesses/_default/csv_audit` | Default | Routine regional CSV anomaly audit with `audit_csv.py` and `report.json` schema gate |
| `harnesses/_default/constraint_verify` | Default | Response-aware verifier for strict line/word counts, prefixes, uniqueness, and exact JSON keys |
| `harnesses/daisyrose-heretic-v2-27b-ignis-16g/python_verify` | GEPA-evolved | Bans mental math in `<think>`, enforces `head -n 200` + `quick_check.sh` |
| `harnesses/muse-glimmer-1.5-30b-unbound/python_verify` | GEPA-evolved | Splits standalone math from workspace edits, cuts held-out latency by 26.1% |

## Requirements

- Linux with `bubblewrap` (`/usr/bin/bwrap`)
- Python >= 3.11
- Local OpenAI-compatible Ignis or Basalt server on `http://127.0.0.1:8080`

## Installation & Usage

```bash
pip install -e .

# Run a single task (auto-discovers Ignis vs Basalt on :8080)
freeadapt "Fix the bug in /workspace/app.py and verify with quick_check.sh" --workspace /path/to/repo

# Resume an existing warm-KV session
freeadapt "Now add edge-case tests." --workspace /path/to/repo --resume /path/to/repo/.freeadapt/<session_id>

# Evolve a per-model overlay offline with GEPA
freeadapt-opt --cluster python_verify \
  --train-tasks T2_ledger_bug,T1_damped_ode \
  --val-tasks T2_lru_evict,T1_prime_sum \
  --generations 2 --promote
```

Optional remote frontier meta-agent flags for `freeadapt-opt`: `--meta-url`, `--meta-api-key`, `--meta-model`.

## Verification & Benchmarks

```bash
# Offline unit suite (no GPU required)
PYTHONPATH=. pytest -v tests/test_unit.py

# Live engine verification suites (auto-skip whichever engine is not active)
PYTHONPATH=. pytest -v -s tests/test_live_ignis.py
PYTHONPATH=. pytest -v -s tests/test_live_basalt.py

# Paired 3-arm benchmark (12-task quick or 30-task statistically powered suite)
PYTHONPATH=. python3 benchmarks/eval_freeadapt.py --suite 30 --effort low --cooldown 2.0 --max-gpu-temp 76
```

## License

MIT — see [LICENSE](LICENSE).

## References

- C. Yang, X. Zhao, T. Wu, and C. Kästner, *Better Harnesses, Smaller Models: Building 90% Cheaper Agents via Automated Harness Adaptation*, arXiv:2607.08938v1, 2026.
- Z. Zeng et al., *Freehand: The Bitter Lesson Comes to Agent Harnesses*, arXiv:2612.02442v2, 2026.
