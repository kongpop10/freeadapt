"""FreeAdapt runner: Freehand core loop + dual-engine adapter + 260K KV-aware memory + hooks."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from freeadapt.ctx import (
    ContextGuardError,
    ContextManager,
    check_prefix_guard,
    enforce_overflow_net,
    estimate_tokens,
    validate_messages,
)
from freeadapt.deep import run_ideate_bisociation, run_science_dual_path
from freeadapt.engine import (
    ChatTurnResult,
    CoTBreakerConfig,
    CoTCircuitBreaker,
    EngineCapabilities,
    KvRoomError,
    LocalEngineClient,
)
from freeadapt.overlays import HookEngine, IngressRouter, Overlay
from freeadapt.sandbox import BwrapBashSandbox

DEFAULT_HARNESSES_DIR = Path(__file__).resolve().parent.parent / "harnesses"

BASH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a shell command via `bash -lc` in /workspace and return stdout, stderr, and exit code.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Bash command to execute."},
                "timeout_s": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 3600,
                    "description": "Timeout in seconds for this command (default 120).",
                },
            },
            "required": ["command"],
        },
    },
}

FREEHAND_BASE_PROMPT = """You are a problem-solving agent running inside a minimal loop that sends this conversation to you, executes the single tool you call, and appends its output. Nothing else is decided for you: how you approach the task and manage context are yours to decide.

Tool: bash(command, timeout_s?).

Your editable conversation history is stored at /freehand/transcript.json (updated after every turn). Use the `ctx` CLI (or edit /freehand/transcript.json directly) to manage context cleanly at subtask boundaries:
- `ctx status`
- `ctx prune-thinking --keep-last 2`
- `ctx drop-output <msg_idx...>`
- `ctx checkpoint "<summary>"` (recommended reset when context grows large)
- `ctx attach-image <path>` / `ctx drop-images` (inspect images natively when vision is enabled)

Avoid editing early turns in large (>64K) contexts unless running `ctx checkpoint`, so the local KV prefix cache stays warm. After each turn, a one-line `[harness]` meter reports turn, context tokens vs window cap, KV cache hit %, timing, and elapsed time. When the task is complete, reply cleanly without calling bash."""


@dataclass(slots=True)
class RunConfig:
    base_url: str = "http://127.0.0.1:8080"
    workspace_dir: Path = field(default_factory=lambda: Path.cwd())
    session_dir: Path | None = None
    resume_session_dir: Path | None = None
    harnesses_dir: Path = DEFAULT_HARNESSES_DIR
    forced_overlay: str | None = None
    forced_tier: str | None = None
    max_turns: int = 24
    use_bwrap: bool = True
    allow_network: bool = False
    pinned_effort: str | None = "medium"
    enable_thinking: bool | None = None
    keep_reasoning_in_history: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    default_timeout_s: int = 120
    max_verifier_repairs: int = 2
    progress_stderr: bool = False
    cot_breaker: bool = True
    max_reasoning_chars: int = 15_000
    max_tokens: int | None = None
    deep_mode: bool = True
    wsp_scale: float | None = None
    deep_wsp_scale: float | None = 0.0
    tool_wsp_scale: float | None = 0.0


@dataclass(slots=True)
class RunResult:
    final_answer: str
    turns: int
    overlay_name: str
    route_reason: str
    capabilities: EngineCapabilities
    session_dir: Path
    trajectory_path: Path
    total_prompt_tokens: int
    total_cached_tokens: int
    total_completion_tokens: int
    peak_context_tokens: int
    verifier_repairs: int
    elapsed_s: float
    turn_metrics: list[dict[str, Any]] = field(default_factory=list)
    compute_tier: str = "tool"


def build_system_prompt(overlay: Overlay, caps: EngineCapabilities) -> str:
    prompt = FREEHAND_BASE_PROMPT
    if not caps.supports_vision:
        prompt += "\nNote: vision is disabled on the active model; do not call `ctx attach-image`."
    delta = overlay.render_prompt_delta()
    if delta:
        prompt += f"\n\n[Overlay: {overlay.name}]\n{delta}"
    return prompt


class FreeAdaptRunner:
    """Runs one FreeAdapt agent session with full raw trajectory logging."""

    def __init__(self, config: RunConfig, *, client: LocalEngineClient | None = None) -> None:
        self.config = config
        self._owns_client = client is None
        self.client = client or LocalEngineClient(config.base_url)

    def run(self, task: str) -> RunResult:
        try:
            caps = self.client.discover()
            router = IngressRouter(self.config.harnesses_dir)
            resuming = self.config.resume_session_dir is not None

            if resuming:
                session_dir = self.config.resume_session_dir.resolve()
                ctx_mgr = ContextManager(session_dir)
                if not ctx_mgr.transcript_path.is_file():
                    raise FileNotFoundError(f"Cannot resume: missing {ctx_mgr.transcript_path}")
                prev_meta = ctx_mgr.read_meta()
                prev_overlay = self.config.forced_overlay or str(prev_meta.get("overlay") or "open")
                overlay, compute_tier, _ = router.route_2d(
                    task,
                    self.client,
                    forced_overlay=prev_overlay,
                    forced_tier=self.config.forced_tier or "tool",
                )
                return self._run_single_loop(
                    task,
                    overlay=overlay,
                    route_reason=f"resumed:{overlay.name}",
                    compute_tier=compute_tier,
                    caps=caps,
                    session_dir=session_dir,
                    resuming=True,
                )

            session_id = f"fa-{uuid.uuid4().hex[:12]}"
            session_dir = (
                self.config.session_dir
                or (self.config.workspace_dir / ".freeadapt" / session_id)
            ).resolve()
            session_dir.mkdir(parents=True, exist_ok=True)

            overlay, compute_tier, route_reason = router.route_2d(
                task,
                self.client,
                forced_overlay=self.config.forced_overlay,
                forced_tier=self.config.forced_tier,
            )

            if compute_tier == "direct" and self.config.enable_thinking is not True:
                return self._run_direct_fast(task, overlay, route_reason, caps, session_dir, session_id)

            if compute_tier == "deep" and self.config.deep_mode:
                if overlay.name == "ideate_novel":
                    return run_ideate_bisociation(self, task, overlay, route_reason, caps, session_dir)
                return run_science_dual_path(self, task, overlay, route_reason, caps, session_dir)

            return self._run_single_loop(
                task,
                overlay=overlay,
                route_reason=route_reason,
                compute_tier=compute_tier,
                caps=caps,
                session_dir=session_dir,
                session_id_override=session_id,
            )
        finally:
            if self._owns_client:
                self.client.close()

    def _resolve_wsp_scale(self, compute_tier: str, override: float | None = None) -> float | None:
        if override is not None:
            return override
        if self.config.wsp_scale is not None:
            return self.config.wsp_scale
        if compute_tier == "deep":
            return self.config.deep_wsp_scale
        if compute_tier == "tool":
            return self.config.tool_wsp_scale
        if compute_tier == "direct":
            return 0.0
        return None

    def _run_direct_fast(
        self,
        task: str,
        overlay: Overlay,
        route_reason: str,
        caps: EngineCapabilities,
        session_dir: Path,
        session_id: str,
    ) -> RunResult:
        """Zero-CoT fast path for Tier-0 trivial factual lookups."""
        t_start = time.perf_counter()
        messages = [
            {"role": "system", "content": "Answer accurately and concisely."},
            {"role": "user", "content": task},
        ]
        payload: dict[str, Any] = {
            "messages": messages,
            "enable_thinking": False,
        }
        eff_wsp = self._resolve_wsp_scale("direct")
        if eff_wsp is not None and caps.supports_wsp_scale:
            payload["wsp_scale"] = eff_wsp
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        turn_res = self.client.stream_chat(
            payload,
            session_id=session_id,
            pinned_effort="low" if caps.supports_reasoning_effort else None,
            pinned_date=dt.date.today().isoformat(),
        )
        elapsed_s = time.perf_counter() - t_start
        kv_hit_pct = 100.0 * turn_res.cached_tokens / turn_res.prompt_tokens if turn_res.prompt_tokens > 0 else 0.0
        tm = [
            {
                "turn": 1,
                "prompt_tokens": turn_res.prompt_tokens,
                "cached_tokens": turn_res.cached_tokens,
                "kv_hit_pct": round(kv_hit_pct, 1),
                "completion_tokens": turn_res.completion_tokens,
                "reasoning_tokens": turn_res.reasoning_tokens,
                "ttft_s": round(turn_res.ttft_s, 3),
                "total_s": round(turn_res.total_s, 3),
                "decode_tok_s": round(turn_res.decode_tok_s, 1),
                "tool_calls": 0,
                "finish_reason": turn_res.finish_reason,
                "overflow_actions": [],
            }
        ]
        final_answer = turn_res.content or ""
        messages.append({"role": "assistant", "content": final_answer})
        traj_path = session_dir / "trajectory.json"
        traj_path.write_text(
            json.dumps(
                {
                    "session_id": session_id,
                    "engine_kind": caps.kind,
                    "model_id": caps.model_id,
                    "max_ctx": caps.max_ctx,
                    "overlay": overlay.name,
                    "compute_tier": "direct",
                    "route_reason": route_reason,
                    "elapsed_s": round(elapsed_s, 3),
                    "total_prompt_tokens": turn_res.prompt_tokens,
                    "total_cached_tokens": turn_res.cached_tokens,
                    "total_completion_tokens": turn_res.completion_tokens,
                    "peak_context_tokens": turn_res.prompt_tokens + turn_res.completion_tokens,
                    "verifier_repairs": 0,
                    "turn_metrics": tm,
                    "messages": messages,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return RunResult(
            final_answer=final_answer,
            turns=1,
            overlay_name=overlay.name,
            route_reason=route_reason,
            compute_tier="direct",
            capabilities=caps,
            session_dir=session_dir,
            trajectory_path=traj_path,
            total_prompt_tokens=turn_res.prompt_tokens,
            total_cached_tokens=turn_res.cached_tokens,
            total_completion_tokens=turn_res.completion_tokens,
            peak_context_tokens=turn_res.prompt_tokens + turn_res.completion_tokens,
            verifier_repairs=0,
            elapsed_s=elapsed_s,
            turn_metrics=tm,
        )

    def _run_single_loop(
        self,
        task: str,
        *,
        overlay: Overlay,
        route_reason: str,
        compute_tier: str,
        caps: EngineCapabilities,
        session_dir: Path,
        resuming: bool = False,
        session_id_override: str | None = None,
        max_turns_override: int | None = None,
        temperature_override: float | None = None,
        max_reasoning_chars_override: int | None = None,
        tool_choice_override: str | None = None,
        max_tokens_override: int | None = None,
        wsp_scale_override: float | None = None,
    ) -> RunResult:
        t_start = time.perf_counter()
        session_dir = session_dir.resolve()
        session_dir.mkdir(parents=True, exist_ok=True)
        ctx_mgr = ContextManager(session_dir)

        if resuming:
            prev_meta = ctx_mgr.read_meta()
            session_id = str(prev_meta.get("session_id") or f"fa-{uuid.uuid4().hex[:12]}")
            messages = ctx_mgr.load()
            messages.append({"role": "user", "content": task})
            last_prefill_tok_s = float(prev_meta.get("prefill_tok_s") or 800.0)
            peak_ctx = int(prev_meta.get("prompt_tokens") or 0)
        else:
            session_id = session_id_override or f"fa-{uuid.uuid4().hex[:12]}"
            messages = [
                {"role": "system", "content": build_system_prompt(overlay, caps)},
                {"role": "user", "content": task},
            ]
            last_prefill_tok_s = 800.0
            peak_ctx = 0

        sandbox = BwrapBashSandbox(
            self.config.workspace_dir,
            session_dir,
            overlay_bin_dir=overlay.bin_dir,
            allow_network=self.config.allow_network,
            default_timeout_s=self.config.default_timeout_s,
            use_bwrap=self.config.use_bwrap,
        )
        hooks = HookEngine(overlay, max_verifier_repairs=self.config.max_verifier_repairs)

        pinned_date = dt.date.today().isoformat()
        pinned_effort = self.config.pinned_effort if caps.supports_reasoning_effort else None
        keep_reasoning = (
            self.config.keep_reasoning_in_history
            if self.config.keep_reasoning_in_history is not None
            else caps.preserves_reasoning_in_template
        )
        eff_max_turns = max_turns_override if max_turns_override is not None else self.config.max_turns
        eff_max_r_chars = (
            max_reasoning_chars_override
            if max_reasoning_chars_override is not None
            else self.config.max_reasoning_chars
        )
        eff_wsp_scale = self._resolve_wsp_scale(compute_tier, wsp_scale_override)

        ctx_mgr.save(messages)
        ctx_mgr.write_meta(
            {
                "session_id": session_id,
                "engine_kind": caps.kind,
                "model_id": caps.model_id,
                "max_ctx": caps.max_ctx,
                "prompt_tokens": max(peak_ctx, estimate_tokens(messages)),
                "prefill_tok_s": last_prefill_tok_s,
                "supports_vision": caps.supports_vision,
                "overlay": overlay.name,
            }
        )

        total_in = 0
        total_cached = 0
        total_out = 0
        turn_metrics: list[dict[str, Any]] = []
        reasoning_by_turn: dict[str, str] = {}
        final_answer = ""
        completed = False

        def _on_progress(prog: dict[str, Any]) -> None:
            if not self.config.progress_stderr:
                return
            processed = prog.get("processed")
            total = prog.get("total")
            if isinstance(processed, (int, float)) and isinstance(total, (int, float)) and total > 0:
                pct = 100.0 * processed / total
                print(
                    f"\r[freeadapt] prefill {int(processed)}/{int(total)} ({pct:.0f}%)",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )

        for turn in range(1, eff_max_turns + 1):
            # 88% profile-relative deterministic safety net before dispatch.
            messages, guard_actions = enforce_overflow_net(
                messages,
                max_ctx=caps.max_ctx,
                measured_tokens=peak_ctx if (turn > 1 or resuming) else None,
                threshold=0.88,
            )
            if guard_actions:
                ctx_mgr.save(messages)

            breaker = (
                CoTCircuitBreaker(CoTBreakerConfig(enabled=True, max_reasoning_chars=eff_max_r_chars))
                if self.config.cot_breaker
                else None
            )
            turn_max_tok = max_tokens_override
            if max_tokens_override is not None and max_tokens_override > 0 and turn > 1:
                remaining_tok = max_tokens_override - total_out
                turn_max_tok = max(3072, remaining_tok) if remaining_tok > 0 else 3072

            turn_res = self._call_model_with_kv_recovery(
                messages,
                caps=caps,
                ctx_mgr=ctx_mgr,
                session_id=session_id,
                pinned_effort=pinned_effort,
                pinned_date=pinned_date,
                tool_choice=tool_choice_override or "auto",
                temperature_override=temperature_override,
                max_tokens_override=turn_max_tok,
                wsp_scale_override=eff_wsp_scale,
                on_progress=_on_progress if self.config.progress_stderr else None,
                cot_breaker=breaker,
            )

            total_in += turn_res.prompt_tokens
            total_cached += turn_res.cached_tokens
            total_out += turn_res.completion_tokens
            peak_ctx = max(peak_ctx, turn_res.prompt_tokens + turn_res.completion_tokens)
            if turn_res.prefill_tok_s > 100.0 and (turn_res.prompt_tokens - turn_res.cached_tokens) >= 256:
                last_prefill_tok_s = turn_res.prefill_tok_s

            kv_hit_pct = (
                100.0 * turn_res.cached_tokens / turn_res.prompt_tokens
                if turn_res.prompt_tokens > 0
                else 0.0
            )
            tm_entry: dict[str, Any] = {
                "turn": turn,
                "prompt_tokens": turn_res.prompt_tokens,
                "cached_tokens": turn_res.cached_tokens,
                "kv_hit_pct": round(kv_hit_pct, 1),
                "completion_tokens": turn_res.completion_tokens,
                "reasoning_tokens": turn_res.reasoning_tokens,
                "ttft_s": round(turn_res.ttft_s, 3),
                "total_s": round(turn_res.total_s, 3),
                "decode_tok_s": round(turn_res.decode_tok_s, 1),
                "tool_calls": len(turn_res.tool_calls),
                "finish_reason": turn_res.finish_reason,
                "overflow_actions": guard_actions,
            }
            if turn_res.cot_breaker_reason:
                tm_entry["cot_breaker_reason"] = turn_res.cot_breaker_reason
            if eff_wsp_scale is not None and caps.supports_wsp_scale:
                tm_entry["wsp_scale"] = eff_wsp_scale
            turn_metrics.append(tm_entry)

            # If CoT circuit-breaker or max_tokens length cap stopped a runaway <think> before any answer/tool call,
            # synthesize a clean final reply immediately without extra CoT.
            if (
                (turn_res.cot_breaker_reason or turn_res.finish_reason == "length")
                and not turn_res.content
                and not turn_res.tool_calls
            ):
                stop_tag = turn_res.cot_breaker_reason or "max_tokens_length"
                if turn_res.reasoning_content:
                    reasoning_by_turn[str(turn)] = turn_res.reasoning_content
                tail_note = turn_res.reasoning_content[-2000:].strip()
                conv_match = re.match(r"^answer_converged\(([A-D])\)$", stop_tag)
                if conv_match:
                    conv_opt = conv_match.group(1)
                    synth_instr = (
                        f"[harness] Thinking stopped early ({stop_tag}): your derivation already "
                        f"converged twice on option {conv_opt} before starting a redundant re-check. "
                        "Tools are disabled — output that converged final answer cleanly in the user's exact requested format now."
                    )
                else:
                    synth_instr = (
                        f"[harness] Thinking stopped early ({stop_tag}). "
                        "Tools are disabled for this final reply — do NOT say you will run a command or check. "
                        "Using your scratchpad notes below, output the complete, concise final answer now.\n\n"
                        f"Scratchpad tail:\n{tail_note}"
                    )
                synth_msgs = list(messages) + [{"role": "user", "content": synth_instr}]
                synth = self._call_model_with_kv_recovery(
                    synth_msgs,
                    caps=caps,
                    ctx_mgr=ctx_mgr,
                    session_id=session_id,
                    pinned_effort="low" if caps.supports_reasoning_effort else None,
                    pinned_date=pinned_date,
                    tool_choice="none",
                    enable_thinking_override=False if caps.kind == "ignis" else None,
                    temperature_override=0.2,
                )
                total_in += synth.prompt_tokens
                total_cached += synth.cached_tokens
                total_out += synth.completion_tokens
                peak_ctx = max(peak_ctx, synth.prompt_tokens + synth.completion_tokens)
                turn_res.content = synth.content or ""
                tm_entry["breaker_synth_s"] = round(synth.total_s, 3)

            # Record assistant message; keep reasoning_content in history only when engine preserves/caches it.
            asst_msg: dict[str, Any] = {"role": "assistant", "content": turn_res.content or None}
            if turn_res.reasoning_content:
                if keep_reasoning:
                    asst_msg["reasoning_content"] = turn_res.reasoning_content
                else:
                    reasoning_by_turn[str(turn)] = turn_res.reasoning_content
            if turn_res.tool_calls:
                asst_msg["tool_calls"] = turn_res.tool_calls

            # No tool calls => candidate completion; check overlay on-stop verifier gate.
            if not turn_res.tool_calls:
                messages.append(asst_msg)
                ctx_mgr.save(messages)
                allow_stop, v_feedback = hooks.run_on_stop_verifier(
                    sandbox,
                    turn=turn,
                    candidate_answer=turn_res.content or "",
                    task=task,
                )
                if allow_stop:
                    final_answer = turn_res.content or ""
                    completed = True
                    break
                messages.append({"role": "user", "content": v_feedback})
                ctx_mgr.save(messages)
                continue

            # Snapshot transcript before bash execution so we can detect/validate direct edits.
            ctx_mgr.save(messages)
            ctx_mgr.write_meta(
                {
                    "session_id": session_id,
                    "engine_kind": caps.kind,
                    "model_id": caps.model_id,
                    "max_ctx": caps.max_ctx,
                    "prompt_tokens": turn_res.prompt_tokens,
                    "prefill_tok_s": last_prefill_tok_s,
                    "supports_vision": caps.supports_vision,
                    "overlay": overlay.name,
                }
            )
            before_hash = ctx_mgr.sha256()
            before_snapshot = copy.deepcopy(messages)

            tool_outputs: list[tuple[dict[str, Any], str]] = []
            loop_notice: str | None = None
            for tc in turn_res.tool_calls:
                fn = tc.get("function") or {}
                name = fn.get("name")
                raw_args = fn.get("arguments") or "{}"
                if name != "bash":
                    tool_outputs.append((tc, f"error: unknown tool {name!r}; only 'bash' is available"))
                    continue
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    command = str(parsed["command"])
                    timeout_s = parsed.get("timeout_s")
                except (ValueError, KeyError, TypeError) as exc:
                    tool_outputs.append((tc, f"error: malformed bash arguments ({exc})"))
                    continue

                res = sandbox.run_bash(command, timeout_s=timeout_s, turn=turn)
                body = f"exit_code={res.exit_code}\n{res.combined}".strip()
                tool_outputs.append((tc, body))
                sig = hooks.check_post_command(command, res.exit_code)
                if sig:
                    loop_notice = sig

            # Detect direct edits to transcript.json during bash execution; validate or rollback.
            edit_notice: str | None = None
            if ctx_mgr.sha256() != before_hash:
                try:
                    edited = ctx_mgr.load()
                    errs = validate_messages(edited)
                    if errs:
                        raise ContextGuardError("; ".join(errs))
                    rep = check_prefix_guard(
                        before_snapshot,
                        edited,
                        prefill_tok_s=last_prefill_tok_s,
                        measured_old_tokens=turn_res.prompt_tokens or None,
                    )
                    if not rep.allowed:
                        raise ContextGuardError(rep.reason)
                    messages = edited
                except (ContextGuardError, OSError, json.JSONDecodeError) as exc:
                    messages = before_snapshot
                    ctx_mgr.save(messages)
                    edit_notice = f"[harness] transcript.json edit reverted: {exc}"

            # Append assistant + positional tool results, attaching meter ONLY to the last tool result.
            messages.append(asst_msg)
            elapsed_min = (time.perf_counter() - t_start) / 60.0
            active_ctx = turn_res.prompt_tokens + turn_res.completion_tokens
            ctx_pct = 100.0 * active_ctx / max(1, caps.max_ctx)
            meter = (
                f"[harness] turn {turn} | ctx {active_ctx/1000:.1f}k/{caps.max_ctx/1000:.0f}k ({ctx_pct:.0f}%) "
                f"| kv_hit {kv_hit_pct:.0f}% | ttft {turn_res.ttft_s:.2f}s | dec {turn_res.decode_tok_s:.0f} tok/s "
                f"| {elapsed_min:.2f}m"
            )
            if turn_res.reasoning_tokens:
                meter += f" | r_tok {turn_res.reasoning_tokens}"
            if ctx_pct >= 65.0:
                meter += " | checkpoint_advised"

            for idx, (tc, out_text) in enumerate(tool_outputs):
                content = out_text
                if idx == len(tool_outputs) - 1:
                    extras = [x for x in (edit_notice, loop_notice, meter) if x]
                    content = f"{content}\n" + "\n".join(extras)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": "bash",
                        "content": content,
                    }
                )

            # Inject any images staged via `ctx attach-image` as a valid trailing user turn.
            for img in ctx_mgr.pop_staged_images():
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": img["caption"]},
                            {"type": "image_url", "image_url": {"url": img["data_url"]}},
                        ],
                    }
                )

            ctx_mgr.save(messages)

        # If max_turns expired during tool execution, run one KV-preserving final synthesis turn.
        if not completed:
            messages.append(
                {
                    "role": "user",
                    "content": "[harness] max_turns reached. Provide your concise final answer now without calling bash.",
                }
            )
            ctx_mgr.save(messages)
            synth = self._call_model_with_kv_recovery(
                messages,
                caps=caps,
                ctx_mgr=ctx_mgr,
                session_id=session_id,
                pinned_effort=pinned_effort,
                pinned_date=pinned_date,
                tool_choice="none",
                enable_thinking_override=False,
                max_tokens_override=1024,
                wsp_scale_override=eff_wsp_scale,
                on_progress=_on_progress if self.config.progress_stderr else None,
            )
            total_in += synth.prompt_tokens
            total_cached += synth.cached_tokens
            total_out += synth.completion_tokens
            peak_ctx = max(peak_ctx, synth.prompt_tokens + synth.completion_tokens)
            kv_hit_pct = (
                100.0 * synth.cached_tokens / synth.prompt_tokens if synth.prompt_tokens > 0 else 0.0
            )
            synth_turn = len(turn_metrics) + 1
            turn_metrics.append(
                {
                    "turn": synth_turn,
                    "prompt_tokens": synth.prompt_tokens,
                    "cached_tokens": synth.cached_tokens,
                    "kv_hit_pct": round(kv_hit_pct, 1),
                    "completion_tokens": synth.completion_tokens,
                    "reasoning_tokens": synth.reasoning_tokens,
                    "ttft_s": round(synth.ttft_s, 3),
                    "total_s": round(synth.total_s, 3),
                    "decode_tok_s": round(synth.decode_tok_s, 1),
                    "tool_calls": 0,
                    "finish_reason": synth.finish_reason,
                    "overflow_actions": ["max_turns_synthesis"],
                }
            )
            synth_msg: dict[str, Any] = {"role": "assistant", "content": synth.content or None}
            if synth.reasoning_content:
                if keep_reasoning:
                    synth_msg["reasoning_content"] = synth.reasoning_content
                else:
                    reasoning_by_turn[str(synth_turn)] = synth.reasoning_content
            messages.append(synth_msg)
            ctx_mgr.save(messages)
            final_answer = synth.content or ""

        ctx_mgr.write_meta(
            {
                "session_id": session_id,
                "engine_kind": caps.kind,
                "model_id": caps.model_id,
                "max_ctx": caps.max_ctx,
                "prompt_tokens": peak_ctx,
                "prefill_tok_s": last_prefill_tok_s,
                "supports_vision": caps.supports_vision,
                "overlay": overlay.name,
            }
        )
        elapsed_s = time.perf_counter() - t_start
        traj_path = session_dir / "trajectory.json"
        traj_payload: dict[str, Any] = {
            "session_id": session_id,
            "engine_kind": caps.kind,
            "model_id": caps.model_id,
            "max_ctx": caps.max_ctx,
            "overlay": overlay.name,
            "compute_tier": compute_tier,
            "route_reason": route_reason,
            "keep_reasoning_in_history": keep_reasoning,
            "elapsed_s": round(elapsed_s, 3),
            "total_prompt_tokens": total_in,
            "total_cached_tokens": total_cached,
            "total_completion_tokens": total_out,
            "peak_context_tokens": peak_ctx,
            "verifier_repairs": hooks.repair_cycles,
            "turn_metrics": turn_metrics,
            "messages": messages,
        }
        if reasoning_by_turn:
            traj_payload["reasoning_by_turn"] = reasoning_by_turn
        traj_path.write_text(
            json.dumps(traj_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return RunResult(
            final_answer=final_answer,
            turns=len(turn_metrics),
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
            verifier_repairs=hooks.repair_cycles,
            elapsed_s=elapsed_s,
            turn_metrics=turn_metrics,
        )

    def _call_model_with_kv_recovery(
        self,
        messages: list[dict[str, Any]],
        *,
        caps: EngineCapabilities,
        ctx_mgr: ContextManager,
        session_id: str,
        pinned_effort: str | None,
        pinned_date: str,
        tool_choice: str = "auto",
        on_progress: Any = None,
        cot_breaker: CoTCircuitBreaker | None = None,
        enable_thinking_override: bool | None = None,
        temperature_override: float | None = None,
        max_tokens_override: int | None = None,
        wsp_scale_override: float | None = None,
    ) -> ChatTurnResult:
        payload: dict[str, Any] = {
            "messages": messages,
            "tools": [BASH_TOOL_SCHEMA],
            "tool_choice": tool_choice,
        }
        eff_max_tok = max_tokens_override if max_tokens_override is not None else self.config.max_tokens
        if eff_max_tok is not None and eff_max_tok > 0 and caps.kind == "ignis":
            payload["max_tokens"] = eff_max_tok
        if wsp_scale_override is not None and caps.supports_wsp_scale:
            payload["wsp_scale"] = wsp_scale_override
        eff_think = enable_thinking_override if enable_thinking_override is not None else self.config.enable_thinking
        if eff_think is not None:
            payload["enable_thinking"] = eff_think
        eff_temp = temperature_override if temperature_override is not None else self.config.temperature
        if eff_temp is not None:
            payload["temperature"] = eff_temp
        if self.config.top_p is not None:
            payload["top_p"] = self.config.top_p
        if self.config.top_k is not None:
            payload["top_k"] = self.config.top_k

        try:
            return self.client.stream_chat(
                payload,
                session_id=session_id,
                pinned_effort=pinned_effort,
                pinned_date=pinned_date,
                on_progress=on_progress,
                cot_breaker=cot_breaker,
            )
        except KvRoomError:
            # Emergency deterministic compaction + single retry on Basalt context_kv_room / finish="room".
            compacted, _ = enforce_overflow_net(messages, max_ctx=caps.max_ctx, force_compact=True)
            messages[:] = compacted
            ctx_mgr.save(messages)
            payload["messages"] = messages
            return self.client.stream_chat(
                payload,
                session_id=session_id,
                pinned_effort=pinned_effort,
                pinned_date=pinned_date,
                on_progress=on_progress,
                cot_breaker=cot_breaker,
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="freeadapt", description="Run FreeAdapt agent against local Ignis/Basalt")
    parser.add_argument("task", help="Task prompt for the agent")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--overlay", default=None, help="Force a specific overlay (or 'open')")
    parser.add_argument("--tier", choices=["direct", "tool", "deep"], default=None, help="Force compute tier")
    parser.add_argument("--resume", type=Path, default=None, help="Resume an existing session directory")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--no-bwrap", action="store_true")
    parser.add_argument("--no-cot-breaker", action="store_true", help="Disable streaming CoT circuit-breaker")
    parser.add_argument("--max-reasoning-chars", type=int, default=15_000)
    parser.add_argument("--no-deep", action="store_true", help="Disable dual-path/bisociation deep orchestration")
    parser.add_argument("--wsp-scale", type=float, default=None, help="Per-request Ignis WSP adapter scale override")
    parser.add_argument("--deep-wsp-scale", type=float, default=0.0, help="Per-request Ignis WSP scale for deep tier (default 0.0)")
    parser.add_argument("--tool-wsp-scale", type=float, default=0.0, help="Per-request Ignis WSP scale for tool tier (default 0.0)")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--quiet", action="store_true", help="Suppress stderr prefill progress output")
    args = parser.parse_args(argv)

    cfg = RunConfig(
        base_url=args.base_url,
        workspace_dir=args.workspace,
        resume_session_dir=args.resume,
        forced_overlay=args.overlay,
        forced_tier=args.tier,
        max_turns=args.max_turns,
        use_bwrap=not args.no_bwrap,
        pinned_effort=args.effort,
        progress_stderr=not args.quiet,
        cot_breaker=not args.no_cot_breaker,
        max_reasoning_chars=args.max_reasoning_chars,
        deep_mode=not args.no_deep,
        wsp_scale=args.wsp_scale,
        deep_wsp_scale=args.deep_wsp_scale,
        tool_wsp_scale=args.tool_wsp_scale,
    )
    res = FreeAdaptRunner(cfg).run(args.task)
    print(res.final_answer)
    print(
        f"\n[freeadapt] engine={res.capabilities.kind} model={res.capabilities.model_id} "
        f"overlay={res.overlay_name} tier={res.compute_tier} ({res.route_reason}) turns={res.turns} "
        f"in={res.total_prompt_tokens} cached={res.total_cached_tokens} out={res.total_completion_tokens} "
        f"elapsed={res.elapsed_s:.1f}s traj={res.trajectory_path}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
