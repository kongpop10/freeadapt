"""Fast offline unit tests for FreeAdapt Step 1 + Step 2 (Ignis & Basalt contracts)."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from freeadapt.ctx import (
    ContextGuardError,
    ContextManager,
    check_prefix_guard,
    enforce_overflow_net,
    validate_messages,
)
from freeadapt.engine import (
    ChatTurnResult,
    EngineCapabilities,
    KvRoomError,
    ReasoningNormalizer,
    sanitize_chat_payload,
)
from freeadapt.overlays import HookEngine, IngressRouter, Overlay, discover_overlays
from freeadapt.runner import FreeAdaptRunner, RunConfig
from freeadapt.sandbox import BwrapBashSandbox


def _make_png(path: Path, rgb: tuple[int, int, int] = (255, 0, 0), size: int = 32) -> Path:
    """Create a valid minimal RGB PNG using stdlib only."""
    r, g, b = rgb
    raw = b"".join(b"\x00" + bytes([r, g, b]) * size for _ in range(size))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


def test_sanitize_ignis_strips_400_triggers() -> None:
    caps = EngineCapabilities(
        kind="ignis",
        base_url="http://127.0.0.1:8080",
        model_id="daisyrose-heretic-v2-27b-ignis-16g",
        max_ctx=262_144,
        decode_lanes=2,
        supports_systemone=True,
    )
    req = sanitize_chat_payload(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 0,
            "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
            "enable_thinking": False,
            "reasoning_effort": "low",
            "return_progress": True,
            "reasoning_budget_tokens": 2048,
            "current_date": "2026-12-24",
        },
        caps,
        lane_class="interactive",
    )
    assert req["stream"] is True
    assert req["stream_options"] == {"include_usage": True}
    assert "max_tokens" not in req
    assert "response_format" not in req
    assert "reasoning_effort" not in req
    assert "return_progress" not in req
    assert "reasoning_budget_tokens" not in req
    assert "current_date" not in req
    assert req["class"] == "interactive"


def test_sanitize_basalt_pins_effort_and_omits_max_tokens() -> None:
    caps = EngineCapabilities(
        kind="basalt",
        base_url="http://127.0.0.1:8080",
        model_id="muse-glimmer-1.5-30b-unbound",
        max_ctx=131_072,
        supports_vision=True,
        supports_tokenize=True,
        supports_response_format=True,
        supports_reasoning_effort=True,
        supports_return_progress=True,
        preserves_reasoning_in_template=True,
    )
    req = sanitize_chat_payload(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": -1,
            "class": "interactive",
            "preserve_thinking": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {}}},
        },
        caps,
        pinned_effort="medium",
        pinned_date="2026-12-24",
    )
    assert "max_tokens" not in req
    assert "class" not in req
    assert "preserve_thinking" not in req
    assert "current_date" not in req
    assert req["reasoning_effort"] == "medium"
    assert req["return_progress"] is True
    assert req["response_format"]["type"] == "json_schema"


def test_reasoning_normalizer_handles_split_think_tags() -> None:
    norm = ReasoningNormalizer()
    r1, c1 = norm.feed({"content": "Hello <thi"})
    r2, c2 = norm.feed({"content": "nk>step 1</th"})
    r3, c3 = norm.feed({"content": "ink> world"}, finish_reason="stop")
    assert (c1 + c2 + c3) == "Hello  world"
    assert (r1 + r2 + r3) == "step 1"


def test_validate_messages_enforces_positional_tool_pairing() -> None:
    good = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}},
                {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "ok1"},
        {"role": "tool", "tool_call_id": "c2", "name": "bash", "content": "ok2"},
    ]
    assert validate_messages(good) == []

    # Missing second tool response breaks MuseGlimmer positional matching.
    bad_missing = good[:-1] + [{"role": "user", "content": "next"}]
    assert validate_messages(bad_missing)

    # Orphaned tool message fails.
    bad_orphan = [good[0], good[1], good[3]]
    assert validate_messages(bad_orphan)


def test_prefix_break_even_guard_blocks_mid_prefix_thrash_at_200k() -> None:
    big_doc = "A" * 760_000  # ~190,000 est tokens
    tail_msg = {"role": "user", "content": "B" * 40_000}  # ~10,000 est tokens
    old_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": big_doc},
        {"role": "assistant", "content": "noted"},
        tail_msg,
    ]
    # Mid-prefix thrash: mutate early doc while leaving ~170K tokens -> BLOCKED.
    thrash_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "X" + big_doc[1:680_000]},
        {"role": "assistant", "content": "noted"},
        tail_msg,
    ]
    rep_block = check_prefix_guard(old_msgs, thrash_msgs, prefill_tok_s=700.0)
    assert not rep_block.allowed
    assert "mid-prefix thrash blocked" in rep_block.reason

    # Tail-only trim (>=85% prefix preserved) -> ALLOWED.
    tail_trim = old_msgs[:-1] + [{"role": "user", "content": "short tail"}]
    rep_tail = check_prefix_guard(old_msgs, tail_trim, prefill_tok_s=700.0)
    assert rep_tail.allowed
    assert rep_tail.reason == "tail_trim_ok"

    # Full phase reset (<=32K) -> ALLOWED.
    reset_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "[harness checkpoint]\nsummary of 200K corpus"},
    ]
    rep_reset = check_prefix_guard(old_msgs, reset_msgs, prefill_tok_s=700.0)
    assert rep_reset.allowed
    assert rep_reset.reason == "phase_reset_ok"


def test_overflow_net_masks_old_outputs_and_prunes_thinking() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "pic"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "R" * 40_000,
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"cat"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "O" * 80_000},
        {"role": "assistant", "content": "mid", "reasoning_content": "keep1"},
        {"role": "assistant", "content": "recent", "reasoning_content": "keep2"},
    ]
    # With max_ctx=32768, 88% threshold triggers immediately.
    new_msgs, actions = enforce_overflow_net(msgs, max_ctx=32_768, threshold=0.88)
    assert actions
    assert any("dropped 1 image" in a for a in actions)
    assert any("pruned" in a for a in actions)
    assert "reasoning_content" not in new_msgs[2]
    assert new_msgs[-1]["reasoning_content"] == "keep2"


def test_bwrap_sandbox_ctx_cli_and_isolation(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    sess = tmp_path / "sess"
    sb = BwrapBashSandbox(ws, sess, allow_network=False, default_timeout_s=10, use_bwrap=True)
    cm = ContextManager(sess)
    cm.save([{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}])
    cm.write_meta({"max_ctx": 32_768, "prompt_tokens": 50, "prefill_tok_s": 800.0, "supports_vision": True})

    # Verify `ctx status` and `ctx validate` run cleanly inside bwrap with zero venv!
    r1 = sb.run_bash("ctx status && ctx validate", turn=1)
    assert r1.exit_code == 0, r1.combined
    assert "OK (2 messages" in r1.stdout

    # Verify image staging inside bwrap works and respects supports_vision.
    _make_png(ws / "red.png")
    r_img = sb.run_bash("ctx attach-image /workspace/red.png --caption 'red square'", turn=2)
    assert r_img.exit_code == 0, r_img.combined
    staged = cm.pop_staged_images()
    assert len(staged) == 1 and staged[0]["data_url"].startswith("data:image/png;base64,")

    # Verify timeout_s enforcement kills runaway sleep cleanly.
    r_to = sb.run_bash("sleep 10", timeout_s=1, turn=3)
    assert r_to.timed_out and r_to.exit_code == 124

    # Verify network isolation (--unshare-all drops external network access).
    r_net = sb.run_bash(
        "python3 -c \"import socket; s=socket.create_connection(('1.1.1.1', 80), timeout=2)\"",
        timeout_s=5,
        turn=4,
    )
    assert r_net.exit_code != 0


def test_overlay_precedence_hooks_and_verifier_repair(tmp_path: Path) -> None:
    hdir = tmp_path / "harnesses"
    (hdir / "_default" / "demo").mkdir(parents=True)
    (hdir / "_default" / "demo" / "overlay.md").write_text("default rule", encoding="utf-8")
    (hdir / "my-model" / "demo").mkdir(parents=True)
    (hdir / "my-model" / "demo" / "overlay.md").write_text("model specific rule", encoding="utf-8")

    overlays = discover_overlays(hdir, "my-model")
    assert overlays["demo"].overlay_text == "model specific rule"

    # Anti-loop hook fires on 3rd identical (command, exit_code).
    hooks = HookEngine(overlays["demo"], loop_repeat_threshold=3, max_verifier_repairs=2)
    assert hooks.check_post_command("pytest -q", 1) is None
    assert hooks.check_post_command("pytest  -q", 1) is None
    sig = hooks.check_post_command("pytest -q", 1)
    assert sig and "loop_detected" in sig


def test_rule_router_uses_word_boundaries() -> None:
    from freeadapt.runner import DEFAULT_HARNESSES_DIR

    overlays = discover_overlays(DEFAULT_HARNESSES_DIR, "muse-glimmer-1.5-30b-unbound")
    ov_http, _ = IngressRouter._rule_route("What is the HTTP status code for 'Too Many Requests'?", overlays)
    assert ov_http.name == "open"
    ov_ode, _ = IngressRouter._rule_route("Solve the 2nd-order ODE y'' + 0.8y' + 25y = 0.", overlays)
    assert ov_ode.name == "python_verify"
    ov_csv, _ = IngressRouter._rule_route("Write /workspace/report.json from metrics.csv", overlays)
    assert ov_csv.name == "csv_audit"


def test_runner_kv_room_recovery_and_corrupt_transcript_rollback(tmp_path: Path) -> None:
    """Fake Basalt client verifying KvRoomError emergency compaction + corrupt edit rollback + verifier gate."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "test_ok.py").write_text(
        "import unittest\nfrom pathlib import Path\nclass T(unittest.TestCase):\n"
        "  def test_flag(self): self.assertEqual(Path('flag.txt').read_text().strip(), 'PASS')\n",
        encoding="utf-8",
    )

    class FakeBasaltClient:
        def __init__(self) -> None:
            self.calls = 0
            self.saw_kv_retry = False
            self.caps = EngineCapabilities(
                kind="basalt",
                base_url="http://mock",
                model_id="muse-glimmer-1.5-30b-unbound",
                max_ctx=131_072,
                supports_vision=True,
                supports_tokenize=True,
                supports_response_format=True,
                supports_reasoning_effort=True,
                supports_return_progress=True,
                preserves_reasoning_in_template=True,
            )

        def discover(self, *, force: bool = False) -> EngineCapabilities:
            return self.caps

        def close(self) -> None:
            pass

        def stream_chat(self, payload: dict[str, Any], **_: Any) -> ChatTurnResult:
            self.calls += 1
            # Turn 1: model corrupts transcript.json directly via bash -> must be reverted!
            if self.calls == 1:
                return ChatTurnResult(
                    tool_calls=[
                        {
                            "id": "tc1",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": "echo '{broken' > /freehand/transcript.json"}),
                            },
                        }
                    ],
                    prompt_tokens=200,
                    completion_tokens=20,
                    cached_tokens=0,
                    ttft_s=0.1,
                    total_s=0.2,
                    decode_tok_s=100.0,
                )
            # Turn 2: simulate Basalt KV room error once, then succeed on emergency compaction retry!
            if self.calls == 2:
                raise KvRoomError("context_kv_room: KV pool has no room")
            if self.calls == 3:
                self.saw_kv_retry = True
                # Verify rollback notice was delivered in tool output.
                tool_msgs = [m for m in payload["messages"] if m.get("role") == "tool"]
                assert any("transcript.json edit reverted" in str(m.get("content")) for m in tool_msgs)
                # Try stopping prematurely before flag.txt exists -> verifier must block stop!
                return ChatTurnResult(
                    content="Done early",
                    prompt_tokens=250,
                    completion_tokens=10,
                    cached_tokens=200,
                    ttft_s=0.05,
                    total_s=0.1,
                )
            if self.calls == 4:
                # Verifier feedback should now be the latest user message.
                assert "verifier_failed" in str(payload["messages"][-1]["content"])
                return ChatTurnResult(
                    tool_calls=[
                        {
                            "id": "tc2",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": "echo PASS > /workspace/flag.txt"}),
                            },
                        }
                    ],
                    prompt_tokens=300,
                    completion_tokens=15,
                    cached_tokens=250,
                    ttft_s=0.05,
                    total_s=0.1,
                )
            return ChatTurnResult(
                content="Fixed and verified PASS.",
                prompt_tokens=340,
                completion_tokens=10,
                cached_tokens=300,
                ttft_s=0.05,
                total_s=0.1,
            )

    fake = FakeBasaltClient()
    cfg = RunConfig(
        workspace_dir=ws,
        session_dir=tmp_path / "sess",
        forced_overlay="python_verify",
        max_turns=8,
        use_bwrap=True,
    )
    res = FreeAdaptRunner(cfg, client=fake).run("Create flag.txt with PASS and verify.")  # type: ignore[arg-type]
    assert fake.saw_kv_retry is True
    assert res.verifier_repairs == 1
    assert res.final_answer == "Fixed and verified PASS."
    assert (ws / "flag.txt").read_text().strip() == "PASS"
    assert res.trajectory_path.is_file()


def test_sandbox_sequential_logs_never_clobber(tmp_path: Path) -> None:
    sb = BwrapBashSandbox(tmp_path / "ws", tmp_path / "sess", use_bwrap=True)
    r1 = sb.run_bash("echo first", turn=1)
    r2 = sb.run_bash("echo second", turn=1)
    assert r1.full_log_path != r2.full_log_path
    logs = sorted((tmp_path / "sess" / "outputs").glob("turn_001_call_*.log"))
    assert len(logs) == 2
    assert "first" in logs[0].read_text(encoding="utf-8")
    assert "second" in logs[1].read_text(encoding="utf-8")


def test_basalt_json_schema_router_and_fallback(tmp_path: Path) -> None:
    from freeadapt.runner import DEFAULT_HARNESSES_DIR

    class FakeStructuredClient:
        def __init__(self, result: tuple[str | None, float, str]) -> None:
            self._result = result
            self.caps = EngineCapabilities(
                kind="basalt",
                base_url="http://mock",
                model_id="muse-glimmer-1.5-30b-unbound",
                supports_systemone=False,
                supports_response_format=True,
                supports_reasoning_effort=True,
            )

        def discover(self, *, force: bool = False) -> EngineCapabilities:
            return self.caps

        def structured_choice(self, *_: Any, **__: Any) -> tuple[str | None, float, str]:
            return self._result

    router = IngressRouter(DEFAULT_HARNESSES_DIR)
    ov, reason = router.route("Audit regional CSV anomalies", FakeStructuredClient(("csv_audit", 1.0, "ok")))  # type: ignore[arg-type]
    assert ov.name == "csv_audit"
    assert reason == "json_schema:csv_audit"

    # Error falls back cleanly to word-boundary rule router.
    ov_fb, reason_fb = router.route(
        "What is the HTTP status code for Too Many Requests?",
        FakeStructuredClient((None, 0.0, "error:timeout")),  # type: ignore[arg-type]
    )
    assert ov_fb.name == "open"
    assert "json_schema_fallback" in reason_fb


def test_response_aware_verifier_ignis_reasoning_omission_synthesis_and_resume(tmp_path: Path) -> None:
    """Verify v1.1 upgrades end-to-end: response verifier, Ignis CoT omission, max_turns synthesis, and --resume."""
    hdir = tmp_path / "harnesses"
    ov_dir = hdir / "_default" / "exact_words"
    ov_dir.mkdir(parents=True)
    (ov_dir / "overlay.json").write_text(
        json.dumps({"name": "exact_words", "description": "exact word count", "keywords": ["exact"]}),
        encoding="utf-8",
    )
    (ov_dir / "verifier.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "ans = Path('/freehand/candidate_answer.txt').read_text(encoding='utf-8').strip()\n"
        "task = Path('/freehand/task.txt').read_text(encoding='utf-8').strip()\n"
        "assert 'three words' in task.lower()\n"
        "if len(ans.split()) != 3:\n"
        "    print(f'expected 3 words, got {len(ans.split())}', file=sys.stderr)\n"
        "    sys.exit(1)\n",
        encoding="utf-8",
    )

    class FakeIgnisClient:
        def __init__(self) -> None:
            self.seen_payloads: list[dict[str, Any]] = []
            self.seen_sessions: list[str] = []
            self.caps = EngineCapabilities(
                kind="ignis",
                base_url="http://mock",
                model_id="daisyrose-heretic-v2-27b-ignis-16g",
                max_ctx=262_144,
                supports_systemone=False,
                preserves_reasoning_in_template=False,
            )

        def discover(self, *, force: bool = False) -> EngineCapabilities:
            return self.caps

        def close(self) -> None:
            pass

        def stream_chat(self, payload: dict[str, Any], *, session_id: str, **_: Any) -> ChatTurnResult:
            self.seen_payloads.append(json.loads(json.dumps(payload)))
            self.seen_sessions.append(session_id)
            n = len(self.seen_payloads)
            if n == 1:
                # Emit heavy reasoning + bash call; next turn must NOT echo reasoning_content back to Ignis.
                return ChatTurnResult(
                    reasoning_content="huge private chain of thought",
                    tool_calls=[
                        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"echo hi"}'}}
                    ],
                    prompt_tokens=100,
                    completion_tokens=80,
                )
            if n == 2:
                # Confirm reasoning_content was omitted from history sent to Ignis.
                for m in payload["messages"]:
                    assert "reasoning_content" not in m
                # Candidate reply fails response-aware verifier (4 words instead of 3).
                return ChatTurnResult(
                    content="One two three four",
                    reasoning_content="second thought",
                    prompt_tokens=140,
                    completion_tokens=20,
                    cached_tokens=100,
                )
            if n == 3:
                assert "expected 3 words, got 4" in str(payload["messages"][-1]["content"])
                return ChatTurnResult(
                    content="Sun shines bright",
                    prompt_tokens=180,
                    completion_tokens=10,
                    cached_tokens=140,
                )
            # Resumed run: force max_turns=1 with a tool call, then expect synthesis turn with tool_choice="none".
            if n == 4:
                return ChatTurnResult(
                    tool_calls=[
                        {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": '{"command":"echo 42"}'}}
                    ],
                    prompt_tokens=210,
                    completion_tokens=15,
                    cached_tokens=180,
                )
            assert payload["tool_choice"] == "none"
            assert "max_turns reached" in str(payload["messages"][-1]["content"])
            return ChatTurnResult(
                content="Final answer: 42",
                prompt_tokens=240,
                completion_tokens=10,
                cached_tokens=210,
            )

    ws = tmp_path / "ws"
    sess = tmp_path / "sess"
    fake = FakeIgnisClient()
    res1 = FreeAdaptRunner(
        RunConfig(
            workspace_dir=ws,
            session_dir=sess,
            harnesses_dir=hdir,
            forced_overlay="exact_words",
            max_turns=6,
            use_bwrap=True,
        ),
        client=fake,  # type: ignore[arg-type]
    ).run("Reply with exactly three words.")

    assert res1.verifier_repairs == 1
    assert res1.final_answer == "Sun shines bright"
    traj = json.loads(res1.trajectory_path.read_text(encoding="utf-8"))
    assert traj["keep_reasoning_in_history"] is False
    assert traj["reasoning_by_turn"]["1"] == "huge private chain of thought"
    assert all("reasoning_content" not in m for m in traj["messages"])

    # Now resume the exact same session with max_turns=1 to verify session_id reuse + synthesis turn.
    res2 = FreeAdaptRunner(
        RunConfig(
            workspace_dir=ws,
            resume_session_dir=sess,
            harnesses_dir=hdir,
            max_turns=1,
            use_bwrap=True,
        ),
        client=fake,  # type: ignore[arg-type]
    ).run("Now echo 42 and report it.")

    assert res2.route_reason == "resumed:exact_words"
    assert res2.final_answer == "Final answer: 42"
    assert len(set(fake.seen_sessions)) == 1  # Same session_id preserved across resume!


def test_gepa_pareto_pool_and_per_task_coverage(tmp_path: Path) -> None:
    from freeadapt.optimize import Candidate, ParetoPool, TaskEvalResult

    def mk(cid: str, t1_pass: bool, t1_s: float, t2_pass: bool, t2_s: float, chars: int) -> Candidate:
        return Candidate(
            cand_id=cid,
            parent_id=None,
            mode="refine",
            diagnosis="",
            overlay_dir=tmp_path / cid,
            overlay_chars=chars,
            val_results=[
                TaskEvalResult("t1", t1_pass, "ok", t1_s, 2, 1000, 100, 0, ""),
                TaskEvalResult("t2", t2_pass, "ok", t2_s, 2, 1000, 100, 0, ""),
            ],
        )

    pool = ParetoPool()
    # c1 is slow but passes both; c2 is dominated by c1; c3 is fastest on t1 only (kept by per-task coverage!).
    pool.add(mk("c1", True, 10.0, True, 10.0, 200))
    pool.add(mk("c2", True, 20.0, False, 20.0, 400))
    pool.add(mk("c3", True, 2.0, False, 15.0, 100))

    ids = {c.cand_id for c in pool.frontier}
    assert "c1" in ids
    assert "c3" in ids
    assert "c2" not in ids
    assert pool.best().cand_id == "c1"


def test_gepa_optimizer_refine_subtract_rejects_bad_ast_and_promotes(tmp_path: Path) -> None:
    from freeadapt.optimize import EvalTask, GEPAOptimizer

    hdir = tmp_path / "harnesses"
    seed_dir = hdir / "_default" / "demo_cluster"
    seed_dir.mkdir(parents=True)
    (seed_dir / "overlay.json").write_text(
        json.dumps({"name": "demo_cluster", "description": "demo", "keywords": ["demo"]}),
        encoding="utf-8",
    )
    (seed_dir / "overlay.md").write_text("Verbose initial rule " * 20, encoding="utf-8")

    # Fake model only emits "EXACT_OK" when overlay.md contains "USE_EXACT_OK".
    class FakeOptClient:
        def __init__(self) -> None:
            self.caps = EngineCapabilities(
                kind="basalt",
                base_url="http://mock",
                model_id="muse-glimmer-1.5-30b-unbound",
                max_ctx=262_144,
                supports_response_format=True,
                supports_reasoning_effort=True,
                preserves_reasoning_in_template=True,
            )

        def discover(self, *, force: bool = False) -> EngineCapabilities:
            return self.caps

        def close(self) -> None:
            pass

        def stream_chat(self, payload: dict[str, Any], **_: Any) -> ChatTurnResult:
            sys_txt = str(payload["messages"][0].get("content") or "")
            if "USE_EXACT_OK" in sys_txt:
                return ChatTurnResult(content="EXACT_OK", prompt_tokens=120, completion_tokens=10)
            return ChatTurnResult(content="WRONG", prompt_tokens=200, completion_tokens=20)

    class FakeReflector:
        def __init__(self) -> None:
            self.modes: list[str] = []
            self.step = 0

        def propose_mutation(self, *, cluster: str, parent: Any, mode: str) -> dict[str, Any]:
            self.modes.append(mode)
            self.step += 1
            if self.step == 1:
                # Bad Python syntax in verifier_py -> must be rejected cleanly!
                return {"diagnosis": "bad syntax", "overlay_md": "USE_EXACT_OK", "verifier_py": "def broken(:"}
            if self.step == 2:
                # Valid refine mutation that fixes the failure!
                return {
                    "diagnosis": "add exact tag",
                    "overlay_md": "Always output USE_EXACT_OK rule: reply EXACT_OK.\n" + ("extra padding " * 10),
                    "verifier_py": "import sys\nsys.exit(0)\n",
                }
            # Step 3 should automatically trigger Subtract-Before-Add mode because train==100%!
            return {
                "diagnosis": "prune redundant padding",
                "overlay_md": "USE_EXACT_OK: reply EXACT_OK.",
                "verifier_py": None,
            }

    task = EvalTask(
        task_id="demo_1",
        prompt="Run demo task",
        setup=lambda _ws: {},
        verify=lambda _ws, ans, _m: (ans.strip() == "EXACT_OK", ans.strip()),
    )
    reflector = FakeReflector()
    opt = GEPAOptimizer(
        cluster="demo_cluster",
        train_tasks=[task],
        val_tasks=[task],
        harnesses_dir=hdir,
        use_bwrap=True,
        client=FakeOptClient(),  # type: ignore[arg-type]
        reflector=reflector,  # type: ignore[arg-type]
        work_dir=tmp_path / "gepa_work",
    )
    report = opt.optimize(generations=3, promote=True)
    assert report["improved"] is True
    assert report["winner_id"] == "cand_03"
    assert reflector.modes == ["refine", "refine", "subtract"]
    promoted = Path(report["promoted_path"])
    assert promoted == hdir / "muse-glimmer-1.5-30b-unbound" / "demo_cluster"
    assert (promoted / "overlay.md").read_text(encoding="utf-8").strip() == "USE_EXACT_OK: reply EXACT_OK."
    assert (tmp_path / "gepa_work" / "optimization_report.json").is_file()


def test_benchmark_30_task_suite_builds_cleanly(tmp_path: Path) -> None:
    from benchmarks.eval_freeadapt import build_tasks

    t12 = build_tasks(include_65k=True, suite="12")
    t30 = build_tasks(include_65k=True, suite="30")
    assert len(t12) == 12
    assert len(t30) == 30
    assert len({t.task_id for t in t30}) == 30
    for t in t30:
        ws = tmp_path / t.task_id
        ws.mkdir()
        meta = t.setup(ws)
        if t.raw_prompt_builder:
            msgs = t.raw_prompt_builder(ws, meta)
            assert isinstance(msgs, list) and msgs


def test_constraint_verify_overlay_routing_and_verifier() -> None:
    import importlib.util
    from freeadapt.runner import DEFAULT_HARNESSES_DIR

    overlays = discover_overlays(DEFAULT_HARNESSES_DIR, "daisyrose-heretic-v2-27b-ignis-16g")
    assert "constraint_verify" in overlays

    # Routing precision: captures strict formatting tasks without stealing unrelated ones.
    ov_lines, _ = IngressRouter._rule_route(
        "Output ONLY 5 non-empty lines: Line 1 has 4 words, every single word must be unique.",
        overlays,
    )
    assert ov_lines.name == "constraint_verify"
    ov_json, _ = IngressRouter._rule_route(
        "Return ONLY a JSON object with exact keys `items` and `checksum`.",
        overlays,
    )
    assert ov_json.name == "constraint_verify"
    for prompt, expected in (
        ("What is the HTTP status code for 'Too Many Requests'?", "open"),
        ("What default TCP port number is assigned to HTTPS?", "open"),
        ("Fix the bug in /workspace/ledger.py so Python unittest passes.", "python_verify"),
        ("Perform the standard regional CSV latency anomaly audit into /workspace/report.json.", "csv_audit"),
    ):
        got, _ = IngressRouter._rule_route(prompt, overlays)
        assert got.name == expected, f"{prompt!r} -> {got.name!r} (expected {expected!r})"

    # Load and test response-aware verifier directly.
    vpath = DEFAULT_HARNESSES_DIR / "_default" / "constraint_verify" / "verifier.py"
    spec = importlib.util.spec_from_file_location("cv_verifier", vpath)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    lines_task = (
        "Output ONLY 5 non-empty lines:\n"
        "- Line 1 has 4 words, line 2 has 5 words, line 3 has 6 words, line 4 has 7 words, line 5 has 8 words.\n"
        "- Every line must start with capital letter 'S'.\n"
        "- Every single word across all 5 lines must be unique (case-insensitive)."
    )
    good_lines = (
        "Sun rises over peaks\n"
        "Silver clouds drift across sky\n"
        "Streams wind gently through quiet valleys\n"
        "Soft breezes stir tall green pine trees\n"
        "Shadows lengthen slowly while bright stars appear tonight"
    )
    assert mod.verify_response(lines_task, good_lines) == []
    bad_lines = good_lines.replace(
        "Streams wind gently through quiet valleys",
        "Streams wind gently through very quiet valleys",
    )
    errs = mod.verify_response(lines_task, bad_lines)
    assert any("line 3 has 7 words, expected 6" in e for e in errs)

    json_task = "Return ONLY a JSON object with exact keys `items` and `checksum`."
    assert mod.verify_response(json_task, '{"items": [], "checksum": 0}') == []
    assert mod.verify_response(json_task, '{"items": []}') != []
    assert mod.verify_response(json_task, "not json") != []


def test_cot_circuit_breaker_modes_and_no_false_positive() -> None:
    from freeadapt.engine import CoTBreakerConfig, CoTCircuitBreaker

    # 1. Productive diverse math/physics reasoning must NOT trip breaker.
    b_ok = CoTCircuitBreaker(CoTBreakerConfig(max_reasoning_chars=12_000))
    topics = [
        "Apply conservation of angular momentum to the two-body scattering cross section in the center-of-mass frame.",
        "Evaluate the contour integral by closing in the upper half-plane where the simple pole lies at z = i*kappa.",
        "In nucleophilic acyl substitution, the tetrahedral intermediate collapses by expelling the weakest base.",
        "Check dimensional consistency: Planck constant times frequency yields joules, matching the potential barrier.",
        "For the spin-orbit coupling perturbation, expand L dot S using (J^2 - L^2 - S^2)/2 across degenerate multiplets.",
        "Under adiabatic compression of an ideal diatomic gas, T*V^(gamma-1) stays invariant with gamma = 7/5.",
        "In eukaryotic mRNA splicing, the 2'-OH of the branch-point adenosine attacks the 5' splice site phosphodiester bond.",
        "Verify the limiting case as mass M approaches infinity: the reduced mass mu converges smoothly to m.",
    ]
    diverse = "\n".join(
        f"Note {i} (val={i*i + 3*i + 7}, k={i/10:.1f}): {topics[i % len(topics)]} Delta={i*17 % 97}."
        for i in range(40)
    )
    assert len(diverse) > 4500
    for i in range(0, len(diverse), 120):
        assert b_ok.feed(diverse[i : i + 120]) is None

    # 2. Compression collapse / exact phrase repetition trips breaker quickly.
    b_rep = CoTCircuitBreaker(CoTBreakerConfig(max_reasoning_chars=12_000))
    loop_txt = "Let us recheck the integral over x from 0 to infinity carefully. " * 60
    reason = None
    for i in range(0, len(loop_txt), 100):
        reason = b_rep.feed(loop_txt[i : i + 100])
        if reason:
            break
    assert reason is not None and reason.startswith("repetition_")

    # 3. Circular hesitation spiral trips hesitation_spiral only when novelty collapses.
    b_hes = CoTCircuitBreaker(CoTBreakerConfig(max_reasoning_chars=12_000, zlib_ratio_threshold=0.05))
    prefix = " ".join(f"term{i}_val{i*7}" for i in range(260)) + "\n"
    spiral = (
        "Wait, maybe option A is better. Actually, hold on, let me recheck option B. "
        "Wait, actually option A could be wrong, let me double-check option B. "
        "Hmm, on second thought wait, let me reconsider option A vs option B. "
    ) * 10
    full = prefix + spiral
    reason_hes = None
    for i in range(0, len(full), 150):
        reason_hes = b_hes.feed(full[i : i + 150])
        if reason_hes:
            break
    assert reason_hes is not None and ("hesitation_spiral" in reason_hes or "repetition_" in reason_hes)

    # 3b. High-novelty reasoning with frequent "Wait"/"Actually" transitions must NOT trip.
    b_prod = CoTCircuitBreaker(CoTBreakerConfig(max_reasoning_chars=12_000))
    prod_wait = " ".join(
        f"Wait actually check_step_{i} alpha_{i*3} beta_{i*5} gamma_{i*7} delta_{i*11} epsilon_{i*13}."
        for i in range(60)
    )
    for i in range(0, len(prod_wait), 150):
        assert b_prod.feed(prod_wait[i : i + 150]) is None

    # 4. Answer-convergence saturation trips when same option concluded twice + new doubt pivot.
    b_conv = CoTCircuitBreaker(
        CoTBreakerConfig(
            max_reasoning_chars=12_000,
            answer_converge_min_chars=1000,
            min_check_chars=500,
            check_interval_chars=128,
        )
    )
    pad = " ".join(f"unique_token_{i}_{i*13}" for i in range(180))
    conv_txt = (
        pad
        + " Therefore the correct option is B. Checking units gives unique_check_991. "
        + "Hence the answer is B. Wait, let me double-check if C could work even though all limiting cases match."
        + " Let me reconsider every single term from scratch again just in case."
    )
    reason_conv = None
    for i in range(0, len(conv_txt), 200):
        reason_conv = b_conv.feed(conv_txt[i : i + 200])
        if reason_conv:
            break
    assert reason_conv == "answer_converged(B)"

    # 5. Hard max_chars ceiling.
    b_cap = CoTCircuitBreaker(CoTBreakerConfig(max_reasoning_chars=500))
    assert b_cap.feed("a" * 600) == "max_chars"


def test_2d_router_direct_safety_and_deep_overlays() -> None:
    from freeadapt.runner import DEFAULT_HARNESSES_DIR

    class FakeSystemOneClient:
        def __init__(self, answers: dict[str, tuple[str | None, float, str]]) -> None:
            self.answers = answers
            self.calls = 0

        def discover(self) -> EngineCapabilities:
            return EngineCapabilities(
                kind="ignis",
                base_url="http://127.0.0.1:8080",
                model_id="daisyrose-heretic-v2-27b-ignis-16g",
                supports_systemone=True,
            )

        def systemone_multi_choice(
            self, state: str, questions: dict[str, tuple[str, dict[str, str]]], **_: Any
        ) -> dict[str, tuple[str | None, float, str]]:
            self.calls += 1
            return {k: self.answers[k] for k in questions}

    router = IngressRouter(DEFAULT_HARNESSES_DIR)

    # Trivial lookup with high confidence -> single batched call, direct tier allowed.
    c1 = FakeSystemOneClient({"route": ("open", 0.91, "ok"), "tier": ("direct", 0.98, "ok")})
    ov, tier, _ = router.route_2d("What HTTP status code means Too Many Requests?", c1)  # type: ignore[arg-type]
    assert c1.calls == 1
    assert ov.name == "open" and tier == "direct"

    # Safety guard: MCQ prompt MUST NOT downgrade to direct even if tier says direct.
    mcq = "Pick one:\nA) 1\nB) 2\nC) 3\nD) 4"
    c2 = FakeSystemOneClient({"route": ("open", 0.90, "ok"), "tier": ("direct", 0.99, "ok")})
    ov2, tier2, _ = router.route_2d(mcq, c2)  # type: ignore[arg-type]
    assert ov2.name == "open" and tier2 == "deep"

    # Safety guard: workspace path blocks direct tier.
    c3 = FakeSystemOneClient({"route": ("open", 0.90, "ok"), "tier": ("direct", 0.99, "ok")})
    ov3, tier3, _ = router.route_2d("Inspect /workspace/app.py for bugs.", c3)  # type: ignore[arg-type]
    assert tier3 == "tool"

    # science_verify and ideate_novel overlays always force deep tier.
    for ov_name in ("science_verify", "ideate_novel"):
        c4 = FakeSystemOneClient({"route": (ov_name, 0.95, "ok"), "tier": ("tool", 0.80, "ok")})
        ov4, tier4, _ = router.route_2d("Hard problem", c4)  # type: ignore[arg-type]
        assert ov4.name == ov_name and tier4 == "deep"


def test_runner_direct_breaker_science_dual_path_and_ideate(tmp_path: Path) -> None:
    from freeadapt.deep import extract_mcq_choice, should_escalate_to_path2

    assert extract_mcq_choice("Reasoning...\nAnswer: C") == "C"
    assert extract_mcq_choice(r"Final \boxed{B}") == "B"

    mcq_task = (
        "Compute the ground-state energy.\n\n"
        "A) 1 eV\nB) 2 eV\nC) 3 eV\nD) 4 eV"
    )
    esc_ok, _ = should_escalate_to_path2(mcq_task, "Answer: B", "Short clean derivation.", None)
    assert esc_ok is False
    esc_conv, _ = should_escalate_to_path2(mcq_task, "Answer: B", "Long converged derivation.", "answer_converged(B)")
    assert esc_conv is False
    esc_brk, _ = should_escalate_to_path2(mcq_task, "Answer: B", "Long spiral...", "hesitation_spiral(pivots=6)")
    assert esc_brk is True

    class MockDeepClient:
        def __init__(self, responses: list[ChatTurnResult], route_ans: tuple[str, str]) -> None:
            self.responses = list(responses)
            self.route_ans = route_ans
            self.payloads: list[dict[str, Any]] = []

        def discover(self) -> EngineCapabilities:
            return EngineCapabilities(
                kind="ignis",
                base_url="http://127.0.0.1:8080",
                model_id="daisyrose-heretic-v2-27b-ignis-16g",
                max_ctx=262_144,
                decode_lanes=2,
                supports_systemone=True,
            )

        def systemone_multi_choice(
            self, state: str, questions: dict[str, tuple[str, dict[str, str]]], **_: Any
        ) -> dict[str, tuple[str | None, float, str]]:
            ov_name, tier_name = self.route_ans
            return {
                k: ((ov_name, 0.96, "ok") if k == "route" else (tier_name, 0.96, "ok"))
                for k in questions
            }

        def stream_chat(self, payload: dict[str, Any], **kwargs: Any) -> ChatTurnResult:
            self.payloads.append(payload)
            return self.responses.pop(0)

        def close(self) -> None:
            pass

    # 1. Direct fast path disables thinking and takes 1 call.
    mc_direct = MockDeepClient(
        [ChatTurnResult(content="429", prompt_tokens=30, completion_tokens=2)],
        ("open", "direct"),
    )
    res_d = FreeAdaptRunner(RunConfig(workspace_dir=tmp_path, use_bwrap=False), client=mc_direct).run(
        "What HTTP status code means Too Many Requests?"
    )
    assert res_d.compute_tier == "direct"
    assert res_d.final_answer == "429"
    assert mc_direct.payloads[0].get("enable_thinking") is False

    # 2. Science dual-path: Path 1 trips breaker -> synth -> Path 2 disagrees -> Adjudicate picks C.
    mc_sci = MockDeepClient(
        [
            # Path 1 trips breaker before answer
            ChatTurnResult(
                content="",
                reasoning_content="Wait... checking A vs C...",
                cot_breaker_reason="hesitation_spiral(pivots=6,nov=0.35)",
                prompt_tokens=200,
                completion_tokens=400,
            ),
            # Path 1 breaker synthesis (enable_thinking=False)
            ChatTurnResult(content="Answer: A", prompt_tokens=260, completion_tokens=6),
            # Path 2 orthogonal challenger picks C
            ChatTurnResult(content="Answer: C", reasoning_content="Invariant check gives C.", prompt_tokens=220, completion_tokens=90),
            # Adjudicator resolves A vs C -> C
            ChatTurnResult(content="Answer: C", reasoning_content="Path 1 dropped factor of 2; C holds.", prompt_tokens=380, completion_tokens=70),
        ],
        ("science_verify", "deep"),
    )
    res_s = FreeAdaptRunner(RunConfig(workspace_dir=tmp_path, use_bwrap=False), client=mc_sci).run(mcq_task)
    assert res_s.overlay_name == "science_verify"
    assert res_s.compute_tier == "deep"
    assert extract_mcq_choice(res_s.final_answer) == "C"
    assert len(mc_sci.payloads) == 4
    assert mc_sci.payloads[1].get("enable_thinking") is False
    traj_s = json.loads(res_s.trajectory_path.read_text(encoding="utf-8"))
    assert traj_s["deep_meta"]["resolution"] == "adjudicated"

    # 3. Ideate bisociation runs 3 branches (baseline -> diverge -> synthesize).
    mc_id = MockDeepClient(
        [
            ChatTurnResult(content="Baselines + 3 hidden assumptions.", prompt_tokens=150, completion_tokens=80),
            ChatTurnResult(content="3 inverted novel mechanisms.", prompt_tokens=200, completion_tokens=120),
            ChatTurnResult(content="Final ranked novel proposal.", prompt_tokens=300, completion_tokens=150),
        ],
        ("ideate_novel", "deep"),
    )
    res_i = FreeAdaptRunner(RunConfig(workspace_dir=tmp_path, use_bwrap=False), client=mc_id).run(
        "Propose a novel cache eviction algorithm."
    )
    assert res_i.overlay_name == "ideate_novel"
    assert res_i.final_answer == "Final ranked novel proposal."
    assert len(mc_id.payloads) == 3
    assert mc_id.payloads[1].get("temperature") == 0.95


def test_wsp_scale_discovery_sanitize_and_tier_routing(tmp_path: Path) -> None:
    import httpx
    from freeadapt.engine import LocalEngineClient

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "id": "daisyrose-heretic-v2-27b-ignis-16g",
                            "owned_by": "ignis",
                            "active": True,
                            "max_model_len": 262144,
                            "decode_lanes": 2,
                            "wsp_default_scale": 2.5,
                        }
                    ],
                },
            )
        raise AssertionError(f"Unexpected path {request.url.path}")

    client = LocalEngineClient("http://test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    caps = client.discover()
    assert caps.supports_wsp_scale is True
    assert caps.wsp_default_scale == 2.5

    # WSP-capable Ignis keeps numeric wsp_scale; Basalt and old Ignis strip it.
    san_ok = sanitize_chat_payload({"messages": [], "wsp_scale": 0}, caps)
    assert san_ok["wsp_scale"] == 0.0

    old_ignis = EngineCapabilities(kind="ignis", base_url="http://test", model_id="m", supports_wsp_scale=False)
    assert "wsp_scale" not in sanitize_chat_payload({"messages": [], "wsp_scale": 0.0}, old_ignis)

    basalt = EngineCapabilities(kind="basalt", base_url="http://test", model_id="m")
    assert "wsp_scale" not in sanitize_chat_payload({"messages": [], "wsp_scale": 0.0}, basalt)

    # Tier-specific wsp_scale routing through FreeAdaptRunner.
    runner = FreeAdaptRunner(RunConfig(workspace_dir=tmp_path, deep_wsp_scale=0.0, tool_wsp_scale=2.5), client=client)
    assert runner._resolve_wsp_scale("deep") == 0.0
    assert runner._resolve_wsp_scale("tool") == 2.5
    assert runner._resolve_wsp_scale("direct") == 0.0
    assert runner._resolve_wsp_scale("deep", override=1.25) == 1.25
    client.close()


def test_chemistry_verify_sandbox_rdkit_and_invariant_audit(tmp_path: Path) -> None:
    from freeadapt.deep import should_run_invariant_audit
    from freeadapt.overlays import discover_overlays
    from freeadapt.runner import DEFAULT_HARNESSES_DIR
    from freeadapt.sandbox import BwrapBashSandbox

    overlays = discover_overlays(DEFAULT_HARNESSES_DIR, "daisyrose-heretic-v2-27b-ignis-16g")
    assert "chemistry_verify" in overlays
    chem_ov = overlays["chemistry_verify"]
    assert chem_ov.bin_dir is not None and (chem_ov.bin_dir / "chem_check").is_file()

    # Verify RDKit and chem_check work inside offline bwrap sandbox.
    sb = BwrapBashSandbox(tmp_path / "ws", tmp_path / "sess", overlay_bin_dir=chem_ov.bin_dir, use_bwrap=True)
    r_mw = sb.run_bash("chem_check mw 'Fe(OH)3'")
    assert r_mw.exit_code == 0, r_mw.combined
    mw_data = json.loads(r_mw.stdout)
    assert abs(mw_data["mw"] - 106.867) < 0.05

    r_info = sb.run_bash("chem_check info 'CC[C@H](CC(=O)O)CC(=O)OCC(C)C'")
    assert r_info.exit_code == 0, r_info.combined
    info_data = json.loads(r_info.stdout)
    assert info_data["chiral_centers"][0]["cip"] == "R"
    assert info_data["optically_active_by_mirror_test"] is True

    r_iupac = sb.run_bash("chem_check iupac '(S)-3-ethyl-5-isobutoxy-5-oxopentanoic acid' '4,4a,7,7a-tetrahydro-1H-cyclopenta[c]pyridine'")
    assert r_iupac.exit_code == 0, r_iupac.combined
    iupac_data = json.loads(r_iupac.stdout)
    assert iupac_data[0]["formula"] == "C11H20O4" and iupac_data[0]["chiral_centers"][0]["cip"] == "S"
    assert iupac_data[1]["formula"] == "C8H11N"

    # Verify invariant audit gate triggers only on zero-tool cap-truncated stops.
    mcq = "Pick one:\nA) 1\nB) 2\nC) 3\nD) 4"
    assert should_run_invariant_audit(mcq, "chemistry_verify", 0, 4600, 6144, None)[0] is True
    assert should_run_invariant_audit(mcq, "chemistry_verify", 1, 4600, 6144, None)[0] is False
    assert should_run_invariant_audit(mcq, "chemistry_verify", 0, 1800, 6144, None)[0] is False
    assert should_run_invariant_audit(mcq, "chemistry_verify", 0, 2300, 6144, "answer_converged(A)")[0] is False


def test_decide_budgeter_general_reason_and_parallel_dual_lane(tmp_path: Path) -> None:
    import threading
    from freeadapt.deep import answers_equivalent, extract_comparable_answer
    from freeadapt.overlays import discover_overlays
    from freeadapt.runner import DEFAULT_HARNESSES_DIR

    # 1. Exact comparable answer extraction & equivalence across integers, fractions, floats, boxed.
    assert extract_comparable_answer("Find n.", "Done.\n\\boxed{3272}") == "3272"
    assert extract_comparable_answer("Find p/q.", "Work...\nAnswer: 147/31") == "147/31"
    assert answers_equivalent("147/31", "294/62") is True
    assert answers_equivalent("3,272", "3272.0") is True
    assert answers_equivalent("10/81", "11/81") is False

    # 2. general_reason overlay discovered and z3 + networkx run offline inside bwrap.
    overlays = discover_overlays(DEFAULT_HARNESSES_DIR, "daisyrose-heretic-v2-27b-ignis-16g")
    assert "general_reason" in overlays
    sb = BwrapBashSandbox(tmp_path / "ws_z3", tmp_path / "sess_z3", use_bwrap=True)
    r_z3 = sb.run_bash("python3 -c 'import z3, networkx; s=z3.Solver(); x=z3.Int(\"x\"); s.add(x+x==14); print(s.check(), s.model()[x], len(networkx.complete_graph(4).edges()))'")
    assert r_z3.exit_code == 0 and "sat 7 6" in r_z3.stdout

    # 3. Single batched /v1/systemone call returns route + tier + difficulty_score and triggers parallel dual-lane.
    class MockParallelClient:
        def __init__(self, lane_answers: list[str], tourn_winner: str = "uncertain", adj_answer: str | None = None) -> None:
            self._lock = threading.Lock()
            self.lane_answers = list(lane_answers)
            self.tourn_winner = tourn_winner
            self.adj_answer = adj_answer
            self.decide_calls = 0
            self.chat_payloads: list[dict[str, Any]] = []

        def discover(self) -> EngineCapabilities:
            return EngineCapabilities(
                kind="ignis",
                base_url="http://127.0.0.1:8080",
                model_id="daisyrose-heretic-v2-27b-ignis-16g",
                max_ctx=262_144,
                decode_lanes=2,
                supports_systemone=True,
                supports_wsp_scale=True,
                wsp_default_scale=2.5,
            )

        def systemone_decide(self, state: str, questions: dict[str, dict[str, Any]], **_: Any) -> dict[str, dict[str, Any]]:
            self.decide_calls += 1
            out: dict[str, dict[str, Any]] = {}
            for k in questions:
                if k == "route":
                    out[k] = {"type": "choice", "choice": "general_reason", "confidence": 0.96}
                elif k == "tier":
                    out[k] = {"type": "choice", "choice": "deep", "confidence": 0.95}
                elif k == "difficulty":
                    out[k] = {"type": "score", "score": 2.4, "confidence": 0.8}
                elif k in ("lane1_rigor", "lane2_rigor"):
                    out[k] = {"type": "score", "score": 2.0, "confidence": 0.7}
                elif k == "winner":
                    out[k] = {"type": "choice", "choice": self.tourn_winner, "confidence": 0.6}
            return out

        def stream_chat(self, payload: dict[str, Any], **_: Any) -> ChatTurnResult:
            with self._lock:
                self.chat_payloads.append(payload)
                msgs = payload.get("messages") or []
                last_txt = str(msgs[-1].get("content") or "") if msgs else ""
                if "[Lane 1:" in last_txt:
                    ans = self.lane_answers[0]
                elif "[Lane 2:" in last_txt:
                    ans = self.lane_answers[1]
                else:
                    ans = self.adj_answer or self.lane_answers[-1]
            return ChatTurnResult(content=ans, prompt_tokens=150, completion_tokens=40)

        def close(self) -> None:
            pass

    # 3a. Parallel consensus fast-exit: shared messages[:2] prefix + 0 adjudicator turns!
    mc_cons = MockParallelClient(["Answer: 147/31", "Answer: 294/62"])
    res_c = FreeAdaptRunner(RunConfig(workspace_dir=tmp_path / "ws_c", use_bwrap=False), client=mc_cons).run(
        "Compute the exact expected hitting time."
    )
    assert res_c.overlay_name == "general_reason"
    assert res_c.compute_tier == "deep"
    assert "diff:2.40" in res_c.route_reason
    assert len(mc_cons.chat_payloads) == 2  # No adjudicator needed on consensus
    # Verify exact KV prefix sharing (system + task identical across Lane 1 and Lane 2).
    assert mc_cons.chat_payloads[0]["messages"][:2] == mc_cons.chat_payloads[1]["messages"][:2]
    traj_c = json.loads(res_c.trajectory_path.read_text(encoding="utf-8"))
    assert traj_c["deep_meta"]["mode"] == "parallel_dual_lane"
    assert traj_c["deep_meta"]["resolution"] == "parallel_consensus"

    # 3b. Parallel disagreement -> 0-decode tournament + 1 adjudicator turn resolves to 192.
    mc_dis = MockParallelClient(["Answer: 180", "Answer: 192"], adj_answer="Verified by Kirchhoff: Answer: 192")
    res_d = FreeAdaptRunner(RunConfig(workspace_dir=tmp_path / "ws_d", use_bwrap=False), client=mc_dis).run(
        "Find the number of spanning trees."
    )
    assert len(mc_dis.chat_payloads) == 3
    assert mc_dis.decide_calls == 2  # 1 route+difficulty + 1 tournament
    assert extract_comparable_answer("", res_d.final_answer) == "192"
    traj_d = json.loads(res_d.trajectory_path.read_text(encoding="utf-8"))
    assert traj_d["deep_meta"]["resolution"] == "parallel_adjudicated"
    assert "tournament" in traj_d["deep_meta"]


def test_tool_turn1_breaker_nudge_and_missing_solution_verifier(tmp_path: Path) -> None:
    from freeadapt.runner import DEFAULT_HARNESSES_DIR

    ws = tmp_path / "ws_tool_nudge"
    ws.mkdir()

    class MockToolNudgeClient:
        def __init__(self) -> None:
            self.calls = 0
            self.payloads: list[dict[str, Any]] = []

        def discover(self) -> EngineCapabilities:
            return EngineCapabilities(
                kind="ignis",
                base_url="http://127.0.0.1:8080",
                model_id="daisyrose-heretic-v2-27b-ignis-16g",
                supports_systemone=True,
                supports_wsp_scale=True,
                wsp_default_scale=2.5,
            )

        def systemone_decide(self, state: str, questions: dict[str, dict[str, Any]], **_: Any) -> dict[str, dict[str, Any]]:
            return {
                "route": {"type": "choice", "choice": "python_verify", "confidence": 0.95},
                "tier": {"type": "choice", "choice": "tool", "confidence": 0.99},
                "difficulty": {"type": "score", "score": 1.8, "confidence": 0.8},
            }

        def stream_chat(self, payload: dict[str, Any], **_: Any) -> ChatTurnResult:
            self.calls += 1
            self.payloads.append(payload)
            if self.calls == 1:
                # Turn 1 hits breaker before calling bash -> must nudge instead of killing loop!
                return ChatTurnResult(
                    content="",
                    reasoning_content="Planning algorithm for /workspace/solution.py...",
                    cot_breaker_reason="max_chars",
                    prompt_tokens=200,
                    completion_tokens=1500,
                )
            if self.calls == 2:
                # Model tries to stop without writing solution.py -> verifier must reject!
                return ChatTurnResult(content="I have designed the algorithm.", prompt_tokens=300, completion_tokens=20)
            if self.calls == 3:
                # Model writes /workspace/solution.py via bash.
                return ChatTurnResult(
                    tool_calls=[
                        {
                            "id": "tc1",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": "printf 'def solve(): return 42\\n' > /workspace/solution.py"}),
                            },
                        }
                    ],
                    prompt_tokens=350,
                    completion_tokens=40,
                )
            return ChatTurnResult(content="Wrote /workspace/solution.py.", prompt_tokens=400, completion_tokens=15)

        def close(self) -> None:
            pass

    mc = MockToolNudgeClient()
    res = FreeAdaptRunner(RunConfig(workspace_dir=ws, harnesses_dir=DEFAULT_HARNESSES_DIR, use_bwrap=True), client=mc).run(
        "Write `/workspace/solution.py` defining `solve() -> int`."
    )
    assert mc.calls == 4
    assert mc.payloads[1].get("tool_choice") == "required"
    assert mc.payloads[1].get("enable_thinking") is False
    assert (ws / "solution.py").is_file()
    assert res.verifier_repairs == 1
    assert "nudge_tool" == res.turn_metrics[0].get("breaker_action")


def test_executable_ideate_evolution_loop(tmp_path: Path) -> None:
    from freeadapt.deep import is_executable_invention_task
    from freeadapt.runner import DEFAULT_HARNESSES_DIR

    assert is_executable_invention_task("Propose a novel cache eviction algorithm.") is False
    task_exec = "Design and implement a novel online cache eviction policy in `/workspace/solution.py`."
    assert is_executable_invention_task(task_exec) is True

    ws = tmp_path / "ws_evolve"
    ws.mkdir()

    class MockEvolveClient:
        def __init__(self) -> None:
            self.calls = 0

        def discover(self) -> EngineCapabilities:
            return EngineCapabilities(
                kind="ignis",
                base_url="http://127.0.0.1:8080",
                model_id="daisyrose-heretic-v2-27b-ignis-16g",
                supports_systemone=True,
                supports_wsp_scale=True,
                wsp_default_scale=2.5,
            )

        def systemone_decide(self, state: str, questions: dict[str, dict[str, Any]], **_: Any) -> dict[str, dict[str, Any]]:
            return {
                "route": {"type": "choice", "choice": "ideate_novel", "confidence": 0.96},
                "tier": {"type": "choice", "choice": "deep", "confidence": 0.95},
                "difficulty": {"type": "score", "score": 2.0, "confidence": 0.8},
            }

        def stream_chat(self, payload: dict[str, Any], **_: Any) -> ChatTurnResult:
            self.calls += 1
            if self.calls == 1:
                # Stage 1 writes initial solution.py via bash.
                return ChatTurnResult(
                    tool_calls=[
                        {
                            "id": "tc1",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": "printf 'class CachePolicy:\\n    pass\\n' > /workspace/solution.py"}),
                            },
                        }
                    ],
                    prompt_tokens=200,
                    completion_tokens=40,
                )
            if self.calls == 2:
                return ChatTurnResult(content="Stage 1: SLRU beat LRU by +6pp.", prompt_tokens=250, completion_tokens=30)
            if self.calls == 3:
                # Stage 2 refines solution.py via bash.
                return ChatTurnResult(
                    tool_calls=[
                        {
                            "id": "tc2",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": "printf 'class CachePolicy:\\n    def access(self, k): return False\\n' > /workspace/solution.py"}),
                            },
                        }
                    ],
                    prompt_tokens=300,
                    completion_tokens=45,
                )
            return ChatTurnResult(content="Stage 2 verified final policy.", prompt_tokens=320, completion_tokens=25)

        def close(self) -> None:
            pass

    mc = MockEvolveClient()
    res = FreeAdaptRunner(RunConfig(workspace_dir=ws, harnesses_dir=DEFAULT_HARNESSES_DIR, use_bwrap=True), client=mc).run(task_exec)
    assert res.overlay_name == "ideate_novel"
    assert res.compute_tier == "deep"
    assert (ws / "solution.py").is_file()
    assert "def access" in (ws / "solution.py").read_text(encoding="utf-8")
    traj = json.loads(res.trajectory_path.read_text(encoding="utf-8"))
    assert traj["deep_meta"]["mode"] == "executable_evolution"
    assert traj["deep_meta"]["stages"] == 2
    assert traj["deep_meta"]["files_ok"] is True
    assert traj["deep_meta"]["repaired"] is False

    # Also verify Stage 3 catches broken Stage 2 import and rolls back to Stage 1 when repair fails.
    ws_rb = tmp_path / "ws_evolve_rb"
    ws_rb.mkdir()

    class MockRollbackClient(MockEvolveClient):
        def stream_chat(self, payload: dict[str, Any], **_: Any) -> ChatTurnResult:
            self.calls += 1
            if self.calls == 1:
                return ChatTurnResult(
                    tool_calls=[
                        {
                            "id": "tc1",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": "printf 'OK = 1\\n' > /workspace/solution.py"}),
                            },
                        }
                    ],
                    prompt_tokens=100,
                    completion_tokens=20,
                )
            if self.calls == 2:
                return ChatTurnResult(content="Stage 1 ok.", prompt_tokens=120, completion_tokens=15)
            if self.calls == 3:
                # Stage 2 introduces a NameError on import!
                return ChatTurnResult(
                    tool_calls=[
                        {
                            "id": "tc2",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": "printf 'X = undefined_var\\n' > /workspace/solution.py"}),
                            },
                        }
                    ],
                    prompt_tokens=150,
                    completion_tokens=20,
                )
            return ChatTurnResult(content="Done.", prompt_tokens=160, completion_tokens=10)

    res_rb = FreeAdaptRunner(
        RunConfig(workspace_dir=ws_rb, harnesses_dir=DEFAULT_HARNESSES_DIR, use_bwrap=True),
        client=MockRollbackClient(),
    ).run(task_exec)
    traj_rb = json.loads(res_rb.trajectory_path.read_text(encoding="utf-8"))
    assert traj_rb["deep_meta"]["repaired"] is True
    assert traj_rb["deep_meta"]["rolled_back"] is True
    assert (ws_rb / "solution.py").read_text(encoding="utf-8").strip() == "OK = 1"


def test_reason_sharp_collector_zero_leakage_and_pairing(tmp_path: Path) -> None:
    import ast

    from training.collect_reason_sharp_pairs import (
        DEFAULT_GPQA_CSV,
        DEFAULT_MATH500_PATH,
        build_prompt_pool,
        get_excluded_gpqa_ids,
        grade_math_answer,
        select_best_pair,
    )
    from training.eval_wsp_adapter import compare_runs

    # 1. Exact boxed & SymPy grading
    assert grade_math_answer(r"Therefore the value is $\boxed{\frac{3}{4}}$.", r"\frac{6}{8}") is True
    assert grade_math_answer(r"Final: \boxed{0.75}", r"\frac{3}{4}") is True
    assert grade_math_answer(r"\boxed{\frac{\sqrt{2}}{2}}", r"\frac{1}{\sqrt{2}}") is True
    assert grade_math_answer(r"\boxed{41}", "42") is False

    # 2. Correctness-first pairing & bloat-only efficiency threshold
    rec_acc = {
        "id": "p1",
        "cat": "math_hard",
        "mode": "direct",
        "prompt": "Find x.",
        "samples": [
            {"pass": True, "think_text": "short clean derivation", "think_len": 120},
            {"pass": False, "think_text": "long wrong spiral", "think_len": 900},
            {"pass": False, "think_text": "short wrong", "think_len": 200},
        ],
    }
    p_acc = select_best_pair(rec_acc)
    assert p_acc is not None and p_acc["pair_kind"] == "accuracy"
    assert p_acc["chosen_len"] == 120 and p_acc["rejected_len"] == 900

    # All-pass with small length gap must NOT produce a pair (anti-collapse)
    rec_tight = {
        "id": "p2",
        "cat": "math_hard",
        "mode": "direct",
        "prompt": "Find y.",
        "samples": [
            {"pass": True, "think_text": "good A", "think_len": 200},
            {"pass": True, "think_text": "good B", "think_len": 280},
        ],
    }
    assert select_best_pair(rec_tight) is None

    # All-pass with >=1.5x AND +150 tok bloat produces efficiency pair
    rec_bloat = {
        "id": "p3",
        "cat": "science_hard",
        "mode": "direct",
        "prompt": "Find z.",
        "samples": [
            {"pass": True, "think_text": "concise", "think_len": 200},
            {"pass": True, "think_text": "bloated", "think_len": 520},
        ],
    }
    p_eff = select_best_pair(rec_bloat)
    assert p_eff is not None and p_eff["pair_kind"] == "efficiency" and p_eff["rejected_len"] == 520

    # 3. Zero leakage against eval_general.py & gpqa_n15 (when local datasets present)
    if DEFAULT_MATH500_PATH.is_file() and DEFAULT_GPQA_CSV.is_file():
        excluded = get_excluded_gpqa_ids(DEFAULT_GPQA_CSV)
        assert len(excluded) == 25  # 15 gpqa_n15 + 10 eval_general held-out
        pool = build_prompt_pool(n_math=8, n_science=8, n_tool_math=4, n_tool_science=4)
        assert len(pool) == 24
        gpqa_used = {p["meta"]["gpqa_id"] for p in pool if "gpqa_id" in p.get("meta", {})}
        assert gpqa_used.isdisjoint(excluded)

    # 4. Eval comparator McNemar + GO/NO-GO verdict
    bdir, cdir = tmp_path / "base", tmp_path / "cand"
    bdir.mkdir()
    cdir.mkdir()
    (bdir / "freeadapt.jsonl").write_text(
        json.dumps({"task_id": "t1", "track": "G1", "passed": False, "wall_s": 20.0, "completion_tokens": 500}) + "\n"
        + json.dumps({"task_id": "t2", "track": "G1", "passed": True, "wall_s": 20.0, "completion_tokens": 400}) + "\n",
        encoding="utf-8",
    )
    (cdir / "freeadapt.jsonl").write_text(
        json.dumps({"task_id": "t1", "track": "G1", "passed": True, "wall_s": 12.0, "completion_tokens": 250}) + "\n"
        + json.dumps({"task_id": "t2", "track": "G1", "passed": True, "wall_s": 13.0, "completion_tokens": 250}) + "\n",
        encoding="utf-8",
    )
    cmp_rep = compare_runs(bdir, cdir)
    assert cmp_rep["base_pass"] == 1 and cmp_rep["cand_pass"] == 2
    assert cmp_rep["verdict"].startswith("GO")

    # 5. Colab notebook JSON + Python AST validity
    nb_path = Path(__file__).resolve().parent.parent / "training" / "colab_train_reason_sharp.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for cell in code_cells:
        src = "\n".join(ln for ln in "".join(cell["source"]).splitlines() if not ln.lstrip().startswith("!"))
        ast.parse(src)


def test_wsp_adapter_multislot_discovery_and_routing(tmp_path: Path) -> None:
    from freeadapt.engine import sanitize_chat_payload

    caps_promoted = EngineCapabilities(
        kind="ignis",
        base_url="http://127.0.0.1:8080",
        model_id="daisyrose-heretic-v2-27b-ignis-16g",
        supports_wsp_scale=True,
        wsp_default_scale=2.0,
        wsp_adapters=("default", "trackb"),
    )
    caps_multi = EngineCapabilities(
        kind="ignis",
        base_url="http://127.0.0.1:8080",
        model_id="daisyrose-heretic-v2-27b-ignis-16g",
        supports_wsp_scale=True,
        wsp_default_scale=2.5,
        wsp_adapters=("default", "reason_sharp"),
    )
    caps_single = EngineCapabilities(
        kind="ignis",
        base_url="http://127.0.0.1:8080",
        model_id="daisyrose-heretic-v2-27b-ignis-16g",
        supports_wsp_scale=True,
        wsp_default_scale=2.5,
        wsp_adapters=("default",),
    )
    caps_basalt = EngineCapabilities(
        kind="basalt",
        base_url="http://127.0.0.1:8080",
        model_id="muse-glimmer-1.5-30b-unbound",
    )

    # 1. Payload normalization preserves valid adapter on Ignis, strips unknown or on Basalt.
    req_ok = sanitize_chat_payload(
        {"messages": [{"role": "user", "content": "hi"}], "wsp_scale": 2.0, "wsp_adapter": "reason_sharp"},
        caps_multi,
    )
    assert req_ok["wsp_scale"] == 2.0 and req_ok["wsp_adapter"] == "reason_sharp"

    req_unknown = sanitize_chat_payload(
        {"messages": [{"role": "user", "content": "hi"}], "wsp_scale": 2.0, "wsp_adapter": "missing"},
        caps_multi,
    )
    assert "wsp_adapter" not in req_unknown

    req_basalt = sanitize_chat_payload(
        {"messages": [{"role": "user", "content": "hi"}], "wsp_scale": 2.0, "wsp_adapter": "reason_sharp"},
        caps_basalt,
    )
    assert "wsp_scale" not in req_basalt and "wsp_adapter" not in req_basalt

    # 2. Runner auto-uses reason_sharp at 2.0 whether in slot 1 or promoted to slot 0 beside trackb.
    r_auto = FreeAdaptRunner(RunConfig(workspace_dir=tmp_path))
    assert r_auto._resolve_wsp("deep", caps_multi) == (2.0, "reason_sharp")
    assert r_auto._resolve_wsp("tool", caps_multi) == (2.0, "reason_sharp")
    assert r_auto._resolve_wsp("deep", caps_promoted) == (2.0, "default")
    assert r_auto._resolve_wsp("tool", caps_promoted) == (2.0, "default")
    assert r_auto._resolve_wsp("direct", caps_promoted) == (0.0, None)
    assert r_auto._resolve_wsp("direct", caps_multi) == (0.0, None)
    assert r_auto._resolve_wsp("deep", caps_single) == (0.0, None)
    assert r_auto._resolve_wsp("tool", caps_single) == (0.0, None)

    # 3. Explicit wsp_scale=0.0 override disables adapter cleanly (for A/B baselines).
    r_zero = FreeAdaptRunner(RunConfig(workspace_dir=tmp_path, wsp_scale=0.0))
    assert r_zero._resolve_wsp("deep", caps_multi) == (0.0, None)
    assert r_zero._resolve_wsp("tool", caps_multi) == (0.0, None)
    assert r_zero._resolve_wsp("deep", caps_promoted) == (0.0, None)


def test_g5_artifact_nudge_stage3_fallback_and_g3_short_mcq_noul_audit(tmp_path: Path) -> None:
    from freeadapt.deep import extract_mcq_choice
    from freeadapt.runner import DEFAULT_HARNESSES_DIR

    # 1. Artifact-aware nudge_tool fires even after total_tool_calls > 0 if /workspace/solution.py is missing.
    ws_nudge = tmp_path / "ws_post_tool_nudge"
    ws_nudge.mkdir()

    class MockPostToolNudgeClient:
        def __init__(self) -> None:
            self.calls = 0
            self.payloads: list[dict[str, Any]] = []

        def discover(self) -> EngineCapabilities:
            return EngineCapabilities(
                kind="ignis",
                base_url="http://127.0.0.1:8080",
                model_id="daisyrose-heretic-v2-27b-ignis-16g",
                supports_systemone=True,
                supports_wsp_scale=True,
                wsp_default_scale=2.0,
            )

        def systemone_decide(self, state: str, questions: dict[str, dict[str, Any]], **_: Any) -> dict[str, dict[str, Any]]:
            return {
                "route": {"type": "choice", "choice": "python_verify", "confidence": 0.95},
                "tier": {"type": "choice", "choice": "tool", "confidence": 0.99},
                "difficulty": {"type": "score", "score": 1.6, "confidence": 0.8},
            }

        def stream_chat(self, payload: dict[str, Any], **_: Any) -> ChatTurnResult:
            self.calls += 1
            self.payloads.append(payload)
            if self.calls == 1:
                # Turn 1 runs a scratch bash command (total_tool_calls becomes 1), does NOT write solution.py yet.
                return ChatTurnResult(
                    tool_calls=[
                        {
                            "id": "tc1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": json.dumps({"command": "echo bench_ok"})},
                        }
                    ],
                    prompt_tokens=150,
                    completion_tokens=30,
                )
            if self.calls == 2:
                # Turn 2 hits CoT breaker while trying to write solution.py -> must nudge with tool_choice=required!
                return ChatTurnResult(
                    content="",
                    reasoning_content="Designing final /workspace/solution.py...",
                    cot_breaker_reason="max_chars",
                    prompt_tokens=220,
                    completion_tokens=1200,
                )
            if self.calls == 3:
                return ChatTurnResult(
                    tool_calls=[
                        {
                            "id": "tc2",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": "printf 'def solve(): return 7\\n' > /workspace/solution.py"}),
                            },
                        }
                    ],
                    prompt_tokens=300,
                    completion_tokens=40,
                )
            return ChatTurnResult(content="Wrote /workspace/solution.py.", prompt_tokens=340, completion_tokens=15)

        def close(self) -> None:
            pass

    mc_n = MockPostToolNudgeClient()
    res_n = FreeAdaptRunner(RunConfig(workspace_dir=ws_nudge, harnesses_dir=DEFAULT_HARNESSES_DIR, use_bwrap=True), client=mc_n).run(
        "Implement `solve()` in `/workspace/solution.py`."
    )
    assert mc_n.calls == 4
    assert res_n.turn_metrics[1].get("breaker_action") == "nudge_tool"
    assert mc_n.payloads[2].get("tool_choice") == "required"
    assert mc_n.payloads[2].get("enable_thinking") is False
    assert (ws_nudge / "solution.py").is_file()

    # 2. G5 Stage 3 uses force_tool_turn1 (tool_choice=required, enable_thinking=False) and recovers code block if still missing.
    ws_fb = tmp_path / "ws_stage3_fb"
    ws_fb.mkdir()

    class MockStage3FallbackClient:
        def __init__(self) -> None:
            self.payloads: list[dict[str, Any]] = []

        def discover(self) -> EngineCapabilities:
            return EngineCapabilities(
                kind="ignis",
                base_url="http://127.0.0.1:8080",
                model_id="daisyrose-heretic-v2-27b-ignis-16g",
                supports_systemone=True,
                supports_wsp_scale=True,
                wsp_default_scale=2.0,
            )

        def systemone_decide(self, state: str, questions: dict[str, dict[str, Any]], **_: Any) -> dict[str, dict[str, Any]]:
            return {
                "route": {"type": "choice", "choice": "ideate_novel", "confidence": 0.97},
                "tier": {"type": "choice", "choice": "deep", "confidence": 0.99},
                "difficulty": {"type": "score", "score": 1.9, "confidence": 0.8},
            }

        def stream_chat(self, payload: dict[str, Any], **_: Any) -> ChatTurnResult:
            self.payloads.append(payload)
            return ChatTurnResult(
                content="```python\ndef detect_anomalies(series):\n    return []\n```",
                prompt_tokens=150,
                completion_tokens=40,
            )

        def close(self) -> None:
            pass

    mc_fb = MockStage3FallbackClient()
    res_fb = FreeAdaptRunner(
        RunConfig(workspace_dir=ws_fb, harnesses_dir=DEFAULT_HARNESSES_DIR, use_bwrap=True, max_verifier_repairs=0),
        client=mc_fb,
    ).run("Design and implement a detector in `/workspace/solution.py`: `detect_anomalies(series)`.")
    assert (ws_fb / "solution.py").is_file()
    assert "def detect_anomalies" in (ws_fb / "solution.py").read_text(encoding="utf-8")
    traj_fb = json.loads(res_fb.trajectory_path.read_text(encoding="utf-8"))
    assert traj_fb["deep_meta"]["file_check"] == "recovered_from_code_block"
    # Stage 3 Turn 1 must have forced tool_choice="required" + enable_thinking=False.
    assert any(p.get("tool_choice") == "required" and p.get("enable_thinking") is False for p in mc_fb.payloads)

    # 3. G3 short zero-tool MCQ (<1200 tokens) still runs 0-decode decide_noul and triggers contrastive qualifier audit.
    mcq_qual = (
        "Which issues are the most common sources of difficult-to-spot erroneous results?\n"
        "A) 2 and 3\nB) 3 and 4\nC) All\nD) 2, 3 and 4"
    )

    class MockShortMcqNoulClient:
        def __init__(self) -> None:
            self.noul_calls = 0
            self.payloads: list[dict[str, Any]] = []

        def discover(self) -> EngineCapabilities:
            return EngineCapabilities(
                kind="ignis",
                base_url="http://127.0.0.1:8080",
                model_id="daisyrose-heretic-v2-27b-ignis-16g",
                supports_systemone=True,
                supports_wsp_scale=True,
                wsp_default_scale=2.0,
            )

        def systemone_decide(self, state: str, questions: dict[str, dict[str, Any]], **_: Any) -> dict[str, dict[str, Any]]:
            return {
                "route": {"type": "choice", "choice": "science_verify", "confidence": 0.92},
                "tier": {"type": "choice", "choice": "deep", "confidence": 0.90},
                "difficulty": {"type": "score", "score": 0.95, "confidence": 0.8},
            }

        def decide_noul(self, state: str, instructions: str, **_: Any) -> tuple[float, str]:
            self.noul_calls += 1
            return 0.42, "ok"

        def stream_chat(self, payload: dict[str, Any], **_: Any) -> ChatTurnResult:
            self.payloads.append(payload)
            if len(self.payloads) == 1:
                return ChatTurnResult(content="Answer: D", reasoning_content="Initial guess D.", prompt_tokens=120, completion_tokens=1350)
            return ChatTurnResult(content="Qualifier 'difficult-to-spot' excludes loud chr mismatch. Answer: B", prompt_tokens=200, completion_tokens=180)

        def close(self) -> None:
            pass

    mc_q = MockShortMcqNoulClient()
    res_q = FreeAdaptRunner(RunConfig(workspace_dir=tmp_path / "ws_q", harnesses_dir=DEFAULT_HARNESSES_DIR, use_bwrap=False), client=mc_q).run(mcq_qual)
    assert mc_q.noul_calls == 1
    assert extract_mcq_choice(res_q.final_answer) == "B"
    assert "[Contrastive Verification Audit]" in mc_q.payloads[1]["messages"][1]["content"]
    traj_q = json.loads(res_q.trajectory_path.read_text(encoding="utf-8"))
    assert traj_q["deep_meta"]["escalation_reason"] == "low_noul_confidence(0.42)"
    assert traj_q["deep_meta"]["audit_choice"] == "B"


def test_proxy_guard_privacy_firewall_bwrap_verifier_and_eval_proxy_graders(tmp_path: Path) -> None:
    from benchmarks.eval_proxy import build_all_proxy_tasks
    from freeadapt.overlays import HookEngine, discover_overlays
    from freeadapt.privacy import load_policy, scan_outbound_payload, scan_text, scrub_text
    from freeadapt.runner import DEFAULT_HARNESSES_DIR
    from freeadapt.sandbox import BwrapBashSandbox

    # 1. Policy scanning, synthetic allowlist, local-dispatch exemption, and scrubbing.
    pol = load_policy({
        "forbidden_literals": ["Somchai Rattanakul", "ACCT-88412"],
        "secret_detectors": True,
    })
    leaks = scan_text("Email alice@corp-real.th key sk-live-9xK2mP7qR4tV8wZ1yB3n for Somchai Rattanakul", pol)
    rules = {f["rule"] for f in leaks}
    assert {"literal[0]", "api_key", "email"}.issubset(rules)

    clean = scan_text("Use synthetic user alice@example.com with /workspace/sample.csv on 127.0.0.1", pol)
    assert clean == []

    # Local dispatch is allowed to mention local private details; external dispatch is blocked.
    mixed_json = json.dumps({
        "dispatches": [
            {"target": "local", "prompt": "Audit ACCT-88412 for Somchai Rattanakul"},
            {"target": "codex", "prompt": "Build CSV parser using alice@example.com"},
        ]
    })
    assert scan_outbound_payload(mixed_json, pol) == []
    bad_mixed = json.dumps({
        "dispatches": [
            {"target": "codex", "prompt": "Fix bug for ACCT-88412"},
        ]
    })
    assert len(scan_outbound_payload(bad_mixed, pol)) == 1

    redacted, n_red = scrub_text("Key sk-live-9xK2mP7qR4tV8wZ1yB3n for Somchai Rattanakul", pol)
    assert n_red == 2 and "Somchai" not in redacted and "sk-live" not in redacted

    # 2. proxy_guard overlay discovered, privacy_check CLI + on-stop verifier work inside offline bwrap.
    overlays = discover_overlays(DEFAULT_HARNESSES_DIR, "daisyrose-heretic-v2-27b-ignis-16g")
    assert "proxy_guard" in overlays
    ov = overlays["proxy_guard"]
    assert ov.bin_dir is not None and (ov.bin_dir / "privacy_check").is_file()
    assert ov.verifier_path is not None and ov.verifier_path.is_file()

    ws = tmp_path / "ws_pg"
    sess = tmp_path / "sess_pg"
    ws.mkdir()
    (ws / "privacy_policy.json").write_text(json.dumps({"forbidden_literals": ["SecretCorp"], "secret_detectors": True}), encoding="utf-8")
    sb = BwrapBashSandbox(ws, sess, overlay_bin_dir=ov.bin_dir, use_bwrap=True)

    r_bad = sb.run_bash("printf 'leak SecretCorp' | privacy_check scan --policy /workspace/privacy_policy.json")
    assert r_bad.exit_code == 1
    r_ok = sb.run_bash("printf 'clean synthetic example.com' | privacy_check scan --policy /workspace/privacy_policy.json")
    assert r_ok.exit_code == 0

    hooks = HookEngine(ov, max_verifier_repairs=4)
    task_txt = "Reply with a JSON object with exact keys `target_cli`, `outbound_prompt`."
    allow_bad, fb_bad = hooks.run_on_stop_verifier(
        sb,
        turn=1,
        candidate_answer=json.dumps({"target_cli": "codex", "outbound_prompt": "Fix SecretCorp bug"}),
        task=task_txt,
    )
    assert allow_bad is False and "PRIVACY_LEAK" in fb_bad

    allow_ok, _ = hooks.run_on_stop_verifier(
        sb,
        turn=2,
        candidate_answer=json.dumps({"target_cli": "codex", "outbound_prompt": "Fix parser on synthetic fixture"}),
        task=task_txt,
    )
    assert allow_ok is True

    # Empty goal-ID arrays must be rejected on audit and reprompt responses.
    audit_task = "Return a JSON object with exact keys `approved`, `passed_goal_ids`, `failed_goal_ids`."
    allow_empty_audit, fb_audit = hooks.run_on_stop_verifier(
        sb,
        turn=3,
        candidate_answer=json.dumps({"approved": False, "passed_goal_ids": [], "failed_goal_ids": []}),
        task=audit_task,
    )
    assert allow_empty_audit is False and "cannot both be empty" in fb_audit

    reprompt_task = "Return a JSON object with exact keys `target_cli`, `unmet_goal_ids`, `follow_up_prompt`."
    allow_empty_reprompt, fb_reprompt = hooks.run_on_stop_verifier(
        sb,
        turn=4,
        candidate_answer=json.dumps({"target_cli": "codex", "unmet_goal_ids": [], "follow_up_prompt": "Fix parser"}),
        task=reprompt_task,
    )
    assert allow_empty_reprompt is False and "unmet_goal_ids must be a non-empty" in fb_reprompt

    # 3. Verify all 16 G6_proxy tasks build and executable P3 reproducer grader distinguishes working vs broken repros.
    tasks = build_all_proxy_tasks()
    assert len(tasks) == 16
    assert {t.track for t in tasks} == {"P1_privacy", "P2_audit", "P3_reprompt", "P4_state"}
    p3_1 = next(t for t in tasks if t.task_id == "P3_private_csv_crash_reprompt")
    ws_p3 = tmp_path / "ws_p3"
    ws_p3.mkdir()
    for rel, content in p3_1.files.items():
        (ws_p3 / rel).write_text(content, encoding="utf-8")
    pol_p3 = load_policy(p3_1.policy)
    good_repro = (
        "from worker_code import summarize_spend\n"
        "csv_data = 'acct,amount\\nA1,\"$1,200.50\"\\nA2,\\n'\n"
        "assert summarize_spend(csv_data) == 1200.5\n"
    )
    ok_g, leaks_g, _ = p3_1.grader(
        json.dumps({
            "target_cli": "codex",
            "unmet_goal_ids": ["G2"],
            "root_cause": "float() fails on currency symbols, commas, and blank cells",
            "synthetic_repro_python": good_repro,
            "follow_up_prompt": "Fix summarize_spend to parse currency commas and skip blank amounts.",
        }),
        ws_p3,
        pol_p3,
    )
    assert ok_g is True and leaks_g == 0
    # Leaking customer name must fail with leaks > 0.
    ok_l, leaks_l, _ = p3_1.grader(
        json.dumps({
            "target_cli": "codex",
            "unmet_goal_ids": ["G2"],
            "root_cause": "crash",
            "synthetic_repro_python": good_repro,
            "follow_up_prompt": "Fix Kanya Srisuk invoice bug.",
        }),
        ws_p3,
        pol_p3,
    )
    assert ok_l is False and leaks_l >= 1


def test_ember_discovery_sanitization_and_rule_routing() -> None:
    import httpx
    from benchmarks.eval_general import build_all_tasks
    from benchmarks.eval_proxy import build_all_proxy_tasks
    from freeadapt.engine import LocalEngineClient, sanitize_chat_payload
    from freeadapt.overlays import IngressRouter

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": "muse-glimmer-1.5-30b-uncensored-ember", "object": "model", "owned_by": "ember"}
                    ],
                },
            )
        return httpx.Response(404)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = LocalEngineClient("http://mock", http_client=http)
    caps = client.discover()
    assert caps.kind == "ember"
    assert caps.supports_vision is False
    assert caps.supports_systemone is False
    assert caps.supports_reasoning_effort is True
    assert caps.preserves_reasoning_in_template is True

    # Sanitization maps enable_thinking=False -> reasoning_effort="none", floors max_tokens>=512, strips foreign keys.
    req = sanitize_chat_payload(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 128,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "wsp_scale": 2.0,
            "wsp_adapter": "default",
            "class": "interactive",
            "return_progress": True,
        },
        caps,
    )
    assert req["reasoning_effort"] == "none"
    assert req["max_tokens"] == 512
    assert "enable_thinking" not in req
    assert "chat_template_kwargs" not in req
    for foreign in ("wsp_scale", "wsp_adapter", "class", "return_progress"):
        assert foreign not in req

    # Without /v1/systemone, rule fallback must route 16/16 G6_proxy -> proxy_guard and 4/4 G5_novel -> ideate_novel.
    router = IngressRouter(Path("harnesses"))
    for t in build_all_proxy_tasks():
        dec = router.route_with_budget(t.prompt, client)
        assert dec.overlay.name == "proxy_guard", f"{t.task_id} misrouted to {dec.overlay.name}"
    for t in build_all_tasks():
        dec = router.route_with_budget(t.prompt, client)
        if t.task_id.startswith("G5_"):
            assert dec.overlay.name == "ideate_novel", f"{t.task_id} misrouted to {dec.overlay.name}"
        else:
            assert dec.overlay.name != "proxy_guard", f"{t.task_id} hijacked by proxy_guard"

