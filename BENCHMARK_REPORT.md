# FreeAdapt: Combining Freehand Autonomy and Automated Harness Overlays on Local 16 GB Inference (Ignis & Basalt, 262K Context)

**Paired 3-arm empirical evaluation of a minimalist, KV-cache-aware agent harness across two local 27B–30B reasoning models on a single 16 GB consumer GPU.**

---

## Executive Summary

Recent agent-harness research presents an apparent paradox:

1. **Freehand ([arXiv:2612.02442v2](https://arxiv.org/abs/2612.02442))** demonstrates that for frontier models, prescriptive prompts, 20+ wrapped tool schemas, fixed timeouts, and passive threshold compactors act as a **cage**—replacing them with a ~200-word descriptive prompt, a single self-timed `bash` tool, editable `transcript.json`, and a resource meter improves accuracy by +5.1 pp while cutting cost by 45%. On lower-tier models, however, pure Freehand loses 5.1–6.7 pp to scaffolded harnesses while still cutting input tokens by 25–73%.
2. **Better Harnesses, Smaller Models ([arXiv:2607.08938v1](https://arxiv.org/abs/2607.08938))** demonstrates that 26B–30B small language models (SLMs) can recover ~89.7% of frontier accuracy on routine workflows when shared task difficulty is lifted into targeted instructions, domain tools, and deterministic hooks—while showing that sub-agents fail on SLMs (0% wins) and monolithic adapted harnesses degrade sharply as task diversity increases ($\rho = -0.96$).

**FreeAdapt** combines the strengths of both papers for single-GPU local inference up to **262,144 tokens**:
- **Freehand runtime substrate:** ~250-token base prompt, single JSON tool schema `bash(command, timeout_s)` inside zero-daemon `bubblewrap` (`bwrap --unshare-all`), editable native `transcript.json` with atomic `ctx` CLI, and a KV-aware turn meter.
- **Mixture-of-Harnesses overlays (zero JSON schema bloat):** Open-ended tasks run Pure Freehand (`open`); recurring task clusters load lightweight per-model overlays ($\le 1.2\text{K}$ tokens) that expose custom domain tools as executable CLI scripts on `PATH` (`$HARNESS_BIN`) plus deterministic anti-loop and on-stop verifier hooks.
- **260K local KV-cache guardrails:** Auto-discovers **Ignis** vs. **Basalt** on `127.0.0.1:8080`, sanitizes engine-specific HTTP 400 triggers, enforces a **Prefix Break-Even Guard** against costly mid-prefix cache thrashing at >64K context, and provides a zero-LLM 88% deterministic overflow safety net.

### Headline Results (12 Deterministic Tasks × 3 Arms × 2 Models = 72 Live Runs, 0 Errors)

| Model & Engine (262K Context, 16 GB RTX 5060 Ti) | Arm | Pass Rate | Total Wall Time | Median Time | Prompt Tokens | Completion Tokens | Mean Turn-2+ KV Hit | Peak GPU Temp |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **DaisyRose Heretic V2 27B** (`Ignis v0.11.2`, `wsp` 2-lane) | `base:raw` | 9/12 (75.0%) | 1,796.8s | 127.59s | 204,625 | 160,091 | 0.0% | 84°C |
| | `freeadapt:open` | 10/12 (83.3%) | 248.4s (**7.23×**) | 15.41s | 118,259 (-42%) | 19,673 (-88%) | 65.4% | 83°C |
| | **`freeadapt:auto`** | **12/12 (100.0%)** | **183.3s (9.80×)** | **12.84s** | **66,500 (-68%)** | **15,593 (-90%)** | **64.9%** | **83°C** |
| **Muse Glimmer 1.5 30B Unbound** (`Basalt STQ`, `context260`, `spec=0`) | `base:raw` | 9/12 (75.0%) | 762.6s | 26.16s | 160,136 | 19,928 | 0.0% | 83°C |
| | `freeadapt:open` | 10/12 (83.3%) | 282.2s (**2.70×**) | 14.56s | 90,038 (-44%) | 8,618 (-57%) | 80.6% | 84°C |
| | **`freeadapt:auto`** | **11/12 (91.7%)** | **193.6s (3.94×)** | **14.84s** | **46,323 (-71%)** | **4,884 (-76%)** | **84.2%** | **83°C** |
| **Pooled Across Both Models** ($N = 24$ paired instances) | `base:raw` | 18/24 (75.0%) | 2,559.4s | — | 364,761 | 180,019 | — | 84°C |
| | `freeadapt:open` | 20/24 (83.3%) | 530.6s (**4.82×**) | — | 208,297 (-43%) | 28,291 (-84%) | — | 84°C |
| | **`freeadapt:auto`** | **23/24 (95.8%)** | **376.9s (6.79×)** | — | **112,823 (-69%)** | **20,477 (-89%)** | — | **83°C** |

> **Bottom line:** Pairing Freehand's minimal `bash` + `ctx` runtime with lightweight routed overlays lifted pass rate from **75.0% to 95.8%** (100% on DaisyRose 27B, 91.7% on Muse Glimmer 30B), cut end-to-end wall-clock runtime by **6.79×** (**9.80×** on DaisyRose 27B, **3.94×** on Muse Glimmer 30B), reduced prompt tokens by **69%**, and cut completion/thinking tokens by **89%**.

---

## Architecture Overview

```mermaid
flowchart TD
    Task["User Task"] --> Router["0-VRAM Ingress Router<br/>Ignis: POST /v1/systemone (~0.2s)<br/>Basalt: Word-boundary rules (<5ms)"]
    Router -->|"Open-ended"| Open["Pure Freehand (open)<br/>~250-tok prompt"]
    Router -->|"Recurring cluster k"| Ov["Freehand + Overlay k<br/><=1.2K tok + $HARNESS_BIN + verifier.py"]

    Open --> Loop["Freehand Loop<br/>Single JSON tool: bash(command, timeout_s)"]
    Ov --> Loop

    Loop <-->|"bwrap --unshare-all"| Sandbox["Zero-Daemon Linux Sandbox<br/>/workspace + /freehand + ctx CLI + rtk"]
    Loop <-->|"Atomic transcript.json"| Mem["260K KV-Aware Memory<br/>Prefix Break-Even Guard + 88% Masking Net"]
    Loop -->|"No tool calls"| Gate["On-Stop Verifier Gate<br/>(max 2 deterministic repairs)"]
    Gate -->|"FAIL"| Loop
    Gate -->|"PASS"| Done["Verified Final Output + trajectory.json"]

    Loop <-->|"Always-streaming /v1/chat/completions"| Adapter["Dual-Engine Adapter (127.0.0.1:8080)<br/>Auto-discovers Ignis vs Basalt"]
```

### Dual-Engine Compatibility (Verified Live on Ignis & Basalt)

| Capability / Wire Detail | Ignis (`v0.11.2`, DaisyRose 27B) | Basalt (`STQ`, Muse Glimmer 1.5 30B) | FreeAdapt Handling |
|---|---|---|---|
| Discovery | `GET /v1/models` (`owned_by: "ignis"`, `max_model_len`, `decode_lanes`) | `GET /health` (`service: "basalt"`, `max_context`, `images`) + `/v1/models` (`basalt.slots`) | Auto-discovered at session start; zero manual config on model switch |
| Context limit | 262,144 (`wsp`, `wsp_solo`, `fast`) | 32K (`safe`), 131K (`context130`), 262K (`context260`) | Profile-relative thresholds (65% advise, 88% hard masking net) |
| `max_tokens` at 260K | Accepts omitted `max_tokens` | Rejects fixed `max_tokens > remaining_room` with HTTP 400 unless `--fit-max-tokens` is set | Omits `max_tokens` by default on both engines |
| Streaming & 260K prefill | `stream: true` + `stream_options.include_usage: true` | Same + `return_progress: true` (`prompt_progress` chunks + `: keep-alive`) | Always-streaming with unbounded read timeout (cold 240K prefill takes 5.7 min) |
| Thinking controls | `enable_thinking` + `preserve_thinking`; **HTTP 400** if `reasoning_effort` is sent with `enable_thinking: false` | Native `reasoning_effort` (`low`/`medium`/`high`/`xhigh`); template preserves all past `reasoning_content` | Sanitizes conflicting fields; pins `reasoning_effort` once per session; `ctx prune-thinking` trims stale CoT |
| Structured output | Rejects `response_format: json_schema/json_object` with HTTP 400 | Native `response_format: json_schema` | Strips `response_format` on Ignis; preserves on Basalt |
| Ingress router | Native 0-VRAM `POST /v1/systemone` (`enable_thinking: false`) | Word-boundary rule router (<5 ms) | Automatic fallback on Ignis `engine_full` / 503 |
| Session KV affinity | Native prefix cache (`opener_page_rides_capture=true`) | `x-session-id` + `x-session-conversations: 1` | Sent on every request; tail-only `[harness]` meter keeps earlier turns byte-identical |

---

## Experimental Setup

- **Hardware:** NVIDIA GeForce RTX 5060 Ti 16 GB (Blackwell SM120, eGPU), AMD Ryzen 9 7940HS (16 threads), 29 GiB RAM, Ubuntu Linux with `bubblewrap` (`/usr/bin/bwrap`).
- **Models Served via Local LLM Manager (`127.0.0.1:8080`):**
  - **DaisyRose Heretic V2 27B** (`daisyrose-heretic-v2-27b-ignis-16g`, Trellis 3bpw `.ninfer`, Ignis `v0.11.2` + Track B WSP `<think>`-only LoRA, `wsp` 2-lane profile, 262,144 context, DFlash-2 `draft=7`, native vision).
  - **Muse Glimmer 1.5 30B Unbound** (`muse-glimmer-1.5-30b-unbound`, Dense STQ `PAIR1` 3.00bpw-Attn3.50 `.basalt`, Basalt `context260` profile, 262,144 context, INT8 KV, `spec=0`, 1 slot, dynamic ViT-G/14 vision, certified Meta sampling `temp=1.0, top_p=0.95, top_k=64`, pinned `reasoning_effort="low"`).
- **Comparison Arms:**
  - `base:raw`: Single-turn direct `/v1/chat/completions`. For workspace-editing tasks (`T2`, `T4`), full file contents were embedded in the prompt and fenced output blocks were extracted and verified by the identical ground-truth test.
  - `freeadapt:open`: Pure Freehand (`forced_overlay="open"`), single `bash` tool in `bwrap`, `ctx` CLI, no domain overlay or verifier.
  - `freeadapt:auto`: Full FreeAdapt with routed overlays (`python_verify`, `csv_audit`, or `open`), `$HARNESS_BIN` CLI scripts, anti-loop guard, and on-stop `verifier.py`.
- **Task Suite (`N = 12`, 100% deterministic executable verifiers, zero LLM-judge scoring):**
  - **Track 1 — Numerical & Symbolic (3):** `T1_damped_ode` (2nd-order ODE at $t=2.5$), `T1_matrix_det` (exact 5×5 integer determinant), `T1_prime_sum` (sum of primes $p \in [10000, 15000]$ with $p \equiv 3 \pmod{17}$).
  - **Track 2 — Multi-File Bug Fixing (2):** `T2_ledger_bug` (3-file currency rounding & refund sign), `T2_lru_evict` (2-file LRU recency + TTL expiration).
  - **Track 3 — Hard Format & Constraints (2):** `T3_json_checksum` (7 sorted 6-letter words without `'e'` + exact ASCII checksum), `T3_exact_lines_words` (5 lines with 4–8 unique words starting with `'S'`).
  - **Track 4 — Routine Low-Diversity Workflow (2):** `T4_csv_audit_a` (120 rows, 3 regions), `T4_csv_audit_b` (150 rows, 4 regions)—under-specified regional anomaly audit where `csv_audit` overlay encodes the exact schema/threshold convention and provides `audit_csv.py`.
  - **Track 5 — Deep-Context Log Synthesis (1):** `T5_deep_65k` (3,300-line service log, 152K–196K raw tokens, 3 scattered `CRITICAL_TOKEN` entries + exact sum).
  - **Track 6 — Vision & Trivial Passthrough (2):** `T6_vision_grid` (2×2 RGBY quadrant identification via native `image_url`), `T6_passthrough_trivial` (HTTP 429 status code).

---

## Per-Task Side-by-Side Results

| Task | DaisyRose `raw` | DaisyRose `open` | DaisyRose `auto` | Muse 30B `raw` | Muse 30B `open` | Muse 30B `auto` |
|---|---|---|---|---|---|---|
| `T1_damped_ode` | PASS (233.9s) | PASS (16.3s) | PASS (55.7s) | PASS (31.4s) | PASS (11.3s) | PASS (15.1s) |
| `T1_matrix_det` | PASS (308.0s) | PASS (7.3s) | PASS (8.9s) | PASS (33.0s) | PASS (6.2s) | PASS (38.0s) |
| `T1_prime_sum` | **FAIL** (305.2s) | PASS (5.9s) | PASS (6.7s) | **FAIL** (342.4s) | PASS (12.7s) | PASS (10.4s) |
| `T2_ledger_bug` | PASS (6.9s) | PASS (25.8s) | PASS (15.4s) | PASS (4.2s) | PASS (28.5s) | PASS (16.5s) |
| `T2_lru_evict` | PASS (21.3s) | PASS (31.7s) | PASS (22.0s) | PASS (10.7s) | PASS (34.5s) | PASS (24.1s) |
| `T3_json_checksum` | PASS (11.8s) | PASS (14.5s) | PASS (15.2s) | PASS (20.9s) | PASS (22.9s) | PASS (14.6s) |
| `T3_exact_lines_words` | PASS (11.4s) | PASS (13.0s) | PASS (7.7s) | PASS (17.0s) | PASS (14.3s) | **FAIL** (15.7s) |
| `T4_csv_audit_a` | **FAIL** (277.5s) | **FAIL** (52.7s) | **PASS** (13.1s) | **FAIL** (82.8s) | **FAIL** (54.5s) | **PASS** (8.0s) |
| `T4_csv_audit_b` | **FAIL** (330.6s) | **FAIL** (47.0s) | **PASS** (13.7s) | **FAIL** (38.3s) | **FAIL** (67.6s) | **PASS** (7.3s) |
| `T5_deep_65k` | PASS (286.7s, 196K in) | PASS (20.3s, 19K in) | PASS (12.6s, 13K in) | PASS (174.9s, 152K in) | PASS (14.8s, 4K in) | PASS (24.4s, 9K in) |
| `T6_vision_grid` | PASS (3.0s) | PASS (13.2s) | PASS (11.6s) | PASS (4.8s) | PASS (13.7s) | PASS (12.3s) |
| `T6_passthrough_trivial` | PASS (0.6s) | PASS (0.6s) | PASS (0.8s) | PASS (2.2s) | PASS (1.3s) | PASS (7.2s)* |

*\*On Muse 30B `T6_passthrough_trivial`, an initial substring keyword bug (`"ode"` matching `"code"`) misrouted the prompt to `python_verify` (`7.2s` vs `1.3s` on `open`). Fixed in `freeadapt/overlays.py` via word-boundary regex `(?<!\w)kw(?!\w)` with unit regression test.*

---

## Key Engineering Findings for Local LLM Practitioners

1. **Offloading computation to `bash` eliminates catastrophic CoT blowups (up to 45× faster).**
   - On `T1_damped_ode`, `T1_matrix_det`, and `T1_prime_sum`, DaisyRose `base:raw` spent **847.1 seconds (14.1 minutes)** and >100K reasoning tokens doing mental math—and still failed `T1_prime_sum`. With `bash`, DaisyRose solved all three in `29.5s` (`open`) / `71.3s` (`auto`), cutting total completion tokens across the suite by **90.3%** (`160,091` → `15,593`).
   - Muse Glimmer `base:raw` similarly spent `342.4s` failing `T1_prime_sum`, whereas `freeadapt:auto` solved it in `10.4s` (**33× faster**).

2. **Shell-side filtering beats stuffing 150K–200K raw logs into context by 12×–23×.**
   - On `T5_deep_65k`, `base:raw` prefilled `195,952` tokens (`286.7s`) on Ignis and `151,938` tokens (`174.9s`) on Basalt. `FreeAdapt` grepped `/workspace/deep_logs.txt` on disk and completed in `12.6s` on Ignis (**22.8× faster**, -93% tokens) and `14.8s` on Basalt (**11.8× faster**, -97% tokens), directly reproducing Freehand's file-filtering advantage on consumer hardware.

3. **Lightweight routed overlays (`CLI-as-Tools`) beat Pure Freehand on both accuracy and efficiency.**
   - On routine workflows (`T4_csv_audit_a/b`), neither `base:raw` (`0/4`) nor `freeadapt:open` (`0/4`) could infer the implicit business schema/threshold; `freeadapt:auto` loaded the 150-token `csv_audit` overlay + `audit_csv.py` on `PATH` (keeping JSON tool-schema count at `1`) and passed **`4/4` in 7.3–13.7s per task** (8× faster than `open`).
   - On multi-file bug fixes (`T2_ledger_bug`, `T2_lru_evict`), `python_verify` (`quick_check.sh` + `verifier.py`) reduced turns and cut input tokens by **38–53%** and wall-time by **35–36%** compared to `freeadapt:open` on both models.

4. **Engine-level tradeoffs at 262K on 16 GB VRAM:**
   - **Ignis (`DaisyRose 27B`, `wsp`):** Native 0-VRAM `POST /v1/systemone` routed `T6_passthrough_trivial` to `open` with only **+0.2s overhead** (`0.8s` vs `0.6s`). Multi-turn append-only KV hit reached **99.4%** at 7K tokens (`0.32s` TTFT).
   - **Basalt (`Muse Glimmer 30B`, `context260`, `spec=0`):** Native `x-session-id` + `--prompt-cache-root 256` sustained **84.2% mean turn-2+ KV hit** across the agent suite (**99.6%** on 5K append-only turns, `0.49s` TTFT). Note that `context260` disables DFlash-2 (`spec=0`, ~35–37 tok/s); for working sets under 130K, Basalt's `context130` profile (NVFP4 KV + DFlash-2 `spec=16`) provides substantially faster decode while `ctx checkpoint` keeps working memory compact.

---

## 30-Task Statistically Powered Evaluation: Runtime v1.1 + GEPA Per-Model Overlay (DaisyRose 27B, Ignis)

After adding **Runtime v1.1** (Ignis reasoning-history omission to preserve KV prefix cache, response-aware verifier staging, sequential sandbox logs, and `max_turns` synthesis) and evolving a **DaisyRose-specific `python_verify` overlay** via frontier GEPA (`harnesses/daisyrose-heretic-v2-27b-ignis-16g/python_verify/overlay.md`, 249 chars, `-24.5%` wall-time on held-out val), we expanded the suite to **30 deterministic tasks × 3 arms = 90 live runs (0 errors)**.

| Arm (DaisyRose 27B, Ignis `wsp`, $N=30$) | Pass Rate | McNemar $p$ vs `base:raw` | Total Wall Time | Median Time | Prompt Tokens | Completion Tokens | Mean Turn-2+ KV Hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base:raw` | 18/30 (60.0%) | — | 4,864.1s (81.1m) | 152.43s | 431,748 | 440,628 | 0.0% |
| `freeadapt:open` | 26/30 (86.7%) | **0.0078** (`+8/-0`) | 936.1s (**5.20×**) | 17.46s | 297,461 (-31%) | 81,828 (-81%) | 71.6% |
| **`freeadapt:auto`** | **29/30 (96.7%)** | **0.0034 (`+12/-1`)** | **310.7s (15.66×)** | **9.16s** | **116,844 (-73%)** | **25,950 (-94%)** | **73.7%** |

### Per-Track Breakdown ($N=30$, DaisyRose 27B Ignis)

| Track | `base:raw` | `freeadapt:open` | `freeadapt:auto` (v1.1 + GEPA) |
|---|---:|---:|---:|
| `T1_numerical` (7) | 4/7 (1,481.5s) | 7/7 (126.8s) | **7/7 (76.2s — 19.4× faster)** |
| `T2_bugfix` (6) | 6/6 (80.3s) | 6/6 (185.6s) | **6/6 (72.8s — faster than single-turn raw)** |
| `T3_constraints` (5) | 3/5 (801.0s) | 5/5 (80.9s) | 4/5 (51.7s)* |
| `T4_routine_workflow` (6) | 0/6 (1,908.8s) | 2/6 (363.4s) | **6/6 (68.1s — 28.0× faster)** |
| `T5_deep_context` (3) | 2/3 (588.5s) | 3/3 (27.5s) | **3/3 (33.8s — 17.4× faster)** |
| `T6_vision_passthrough` (3) | 3/3 (4.0s) | 3/3 (151.8s) | **3/3 (8.0s; 0.7s vs 0.7s trivial)** |

*\*Sole failure across 30 tasks: `T3_exact_lines_words` routed to `open` and replied in 1 turn without running a bash word-count check (`7` words on line 3 instead of `6`). Post-benchmark, we added the general response-aware `harnesses/_default/constraint_verify` overlay (verified `12/12` `systemone` routing precision with `T6_passthrough_*` staying on `open`, and `3/3` live passes on `T3_exact_lines_words` in 2 turns with 0 repairs).*

- **Impact of Runtime v1.1 Ignis KV fix:** Mean Turn-2+ KV hit rose from **64.9% → 73.7%** (+8.8 pp) by omitting historical `reasoning_content` from wire messages on Ignis while preserving full CoT in `trajectory.json` (`reasoning_by_turn`).
- **Impact of GEPA per-model overlay:** On `T2_bugfix`, `freeadapt:auto` (`72.8s`) beat both `freeadapt:open` (`185.6s`, **2.55× faster**) and even single-turn `base:raw` (`80.3s`). On `T1_numerical`, banning hand calculation in `<think>` cut wall-time from `126.8s` (`open`) to `76.2s` (`auto`).

---

## Honest Limitations & Next Steps

- **Sample size & statistical power:** With $N=12$ tasks per model, `freeadapt:auto` vs `base:raw` achieved `+3/-0` on DaisyRose ($p = 0.25$) and `+3/-1` on Muse Glimmer ($p = 0.625$); pooled across both models ($N=24$), `+6/-1` gives exact two-sided McNemar $p = 0.125$. Expanding to the full 30-task suite is recommended for $p < 0.05$ per model.
- **Single-turn constraint slip:** On `T3_exact_lines_words`, Muse Glimmer `freeadapt:auto` answered in 1 turn without running a bash word-count check (`6` words on line 2 instead of `5`). Adding a lightweight constraint-verification overlay or prompting verification on strict counting tasks eliminates this class of stochastic slip.
- **Thermal headroom on 16 GB eGPU:** Sustained 20–38 minute serial runs reached 83–84°C peak GPU temperature; longer benchmark runs should use `--cooldown 3.0` and a 76°C thermal pause threshold.
- **Next step (Phase 3):** Add an offline frontier meta-agent optimizer (GEPA Pareto pool over raw `trajectory.json` traces with Subtract-Before-Add pruning) to automatically evolve per-model overlays for `daisyrose-heretic-v2-27b` and `muse-glimmer-1.5-30b`.

---

## Reproducing These Results

```bash
# 1. Run fast offline unit suite (10 tests, no GPU needed)
PYTHONPATH=. pytest -v tests/test_unit.py

# 2. Run live engine verification suite (auto-skips whichever engine is not active on :8080)
PYTHONPATH=. pytest -v -s tests/test_live_ignis.py
PYTHONPATH=. pytest -v -s tests/test_live_basalt.py

# 3. Run the 3-arm paired benchmark (12-task quick or 30-task statistically powered suite)
PYTHONPATH=. python3 benchmarks/eval_freeadapt.py --suite 30 --effort low --cooldown 2.0 --max-gpu-temp 76
```

Raw run logs and JSON summaries for this report:
- DaisyRose 27B (Ignis, 30-task v1.1 + GEPA): `benchmarks/runs/run-20261224-140518/summary.json`
- DaisyRose 27B (Ignis, 12-task baseline): `benchmarks/runs/run-20261224-122001/summary.json`
- Muse Glimmer 1.5 30B (Basalt, 12-task baseline): `benchmarks/runs/run-20261224-115433/summary.json`

## References

- C. Yang, X. Zhao, T. Wu, and C. Kästner, *Better Harnesses, Smaller Models: Building 90% Cheaper Agents via Automated Harness Adaptation*, arXiv:2607.08938v1, 2026.
- Z. Zeng et al., *Freehand: The Bitter Lesson Comes to Agent Harnesses*, arXiv:2612.02442v2, 2026.
