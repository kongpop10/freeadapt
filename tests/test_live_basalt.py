"""Live Basalt verification suite against active Local LLM Manager server on 127.0.0.1:8080."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import uuid
import zlib
from pathlib import Path

import httpx
import pytest

from freeadapt.ctx import ContextManager, main as ctx_main, validate_messages
from freeadapt.engine import LocalEngineClient
from freeadapt.overlays import IngressRouter
from freeadapt.runner import DEFAULT_HARNESSES_DIR, FreeAdaptRunner, RunConfig

BASE_URL = "http://127.0.0.1:8080"


def _basalt_available() -> bool:
    try:
        r = httpx.get(f"{BASE_URL}/health", timeout=3.0)
        if r.status_code != 200:
            return False
        body = r.json()
        return body.get("service") == "basalt" and bool(body.get("loaded"))
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _basalt_available(), reason="Live Basalt server not active on 127.0.0.1:8080")


def _make_solid_png(path: Path, rgb: tuple[int, int, int], size: int = 64) -> Path:
    r, g, b = rgb
    raw = b"".join(b"\x00" + bytes([r, g, b]) * size for _ in range(size))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


def test_live_basalt_discovery_tokenize_and_sanitizer() -> None:
    with LocalEngineClient(BASE_URL) as client:
        caps = client.discover(force=True)
        assert caps.kind == "basalt"
        assert caps.max_ctx >= 32_768
        assert caps.decode_lanes >= 1
        assert caps.supports_tokenize is True
        assert caps.supports_response_format is True
        assert caps.supports_return_progress is True
        assert caps.supports_systemone is False

        tok_n = client.count_tokens("hello world")
        assert tok_n is not None and tok_n >= 2

        progress_events: list[dict] = []
        res = client.stream_chat(
            {
                "messages": [{"role": "user", "content": "Reply with exactly one word: READY"}],
                "max_tokens": 0,
                "class": "interactive",
                "preserve_thinking": True,
            },
            session_id=f"live-basalt-san-{uuid.uuid4().hex[:8]}",
            pinned_effort="low",
            on_progress=progress_events.append,
        )
        assert "READY" in res.content.upper()
        assert res.prompt_tokens > 0
        assert res.completion_tokens >= 1
        assert res.decode_tok_s > 0.0
        print(
            f"\n[basalt_disc] model={caps.model_id} max_ctx={caps.max_ctx} vision={caps.supports_vision} "
            f"slots={caps.decode_lanes} dec={res.decode_tok_s:.1f} tok/s r_tok={res.reasoning_tokens} "
            f"progress_events={len(progress_events)}"
        )


def test_live_basalt_native_json_schema() -> None:
    """Verify Basalt native response_format json_schema works cleanly for structured routing/extraction."""
    schema = {
        "type": "object",
        "properties": {
            "route": {"type": "string", "enum": ["open", "python_verify"]},
            "reason": {"type": "string"},
        },
        "required": ["route", "reason"],
        "additionalProperties": False,
    }
    with LocalEngineClient(BASE_URL) as client:
        res = client.stream_chat(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Routes: 'python_verify' = Python coding/debugging/testing tasks; "
                            "'open' = general non-coding tasks.\n"
                            "Classify task: 'Fix bug in calc.py and run Python unit tests'. Return JSON only."
                        ),
                    }
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "route_decision", "strict": True, "schema": schema},
                },
            },
            session_id=f"live-basalt-json-{uuid.uuid4().hex[:8]}",
            pinned_effort="low",
        )
        parsed = json.loads(res.content)
        assert parsed["route"] == "python_verify"
        assert isinstance(parsed["reason"], str) and parsed["reason"]

        router = IngressRouter(DEFAULT_HARNESSES_DIR)
        ov_csv, reason_csv = router.route(
            "Perform regional CSV latency anomaly audit on /workspace/metrics.csv and write report.json", client
        )
        assert ov_csv.name == "csv_audit", f"Expected csv_audit, got {ov_csv.name} ({reason_csv})"
        assert reason_csv == "json_schema:csv_audit", reason_csv


def test_live_basalt_multiturn_kv_prefix_hit_and_prune_thinking(tmp_path: Path) -> None:
    """Verify append-only multi-turn context preserves >90% KV cache on Basalt and ctx prune-thinking works."""
    corpus_lines = [
        f"record_{i:04d}: region=ap-southeast-{i % 5}, quota={100 + i}, status={'active' if i % 2 == 0 else 'standby'}"
        for i in range(220)
    ]
    corpus = "\n".join(corpus_lines)
    sid = f"live-basalt-kv-{uuid.uuid4().hex[:8]}"
    messages = [
        {"role": "system", "content": "Answer concisely with the exact requested value only."},
        {"role": "user", "content": f"Reference dataset:\n{corpus}\n\nWhat is the quota for record_0042?"},
    ]
    with LocalEngineClient(BASE_URL) as client:
        r1 = client.stream_chat({"messages": messages}, session_id=sid, pinned_effort="low")
        assert "142" in r1.content
        assert r1.prompt_tokens > 3000

        asst1 = {"role": "assistant", "content": r1.content}
        if r1.reasoning_content:
            asst1["reasoning_content"] = r1.reasoning_content
        messages.append(asst1)
        messages.append({"role": "user", "content": "Now what is the quota for record_0199?"})

        r2 = client.stream_chat({"messages": messages}, session_id=sid, pinned_effort="low")
        assert "299" in r2.content
        hit2 = 100.0 * r2.cached_tokens / max(1, r2.prompt_tokens)
        assert hit2 >= 90.0, f"Turn-2 Basalt KV hit too low: {hit2:.1f}% ({r2.cached_tokens}/{r2.prompt_tokens})"

        asst2 = {"role": "assistant", "content": r2.content}
        if r2.reasoning_content:
            asst2["reasoning_content"] = r2.reasoning_content
        messages.append(asst2)
        messages.append({"role": "user", "content": "And what is the status of record_0007?"})

        r3 = client.stream_chat({"messages": messages}, session_id=sid, pinned_effort="low")
        assert "standby" in r3.content.lower()
        hit3 = 100.0 * r3.cached_tokens / max(1, r3.prompt_tokens)
        assert hit3 >= 90.0, f"Turn-3 Basalt KV hit too low: {hit3:.1f}% ({r3.cached_tokens}/{r3.prompt_tokens})"
        print(
            f"\n[basalt_kv] prompt={r3.prompt_tokens} t1_ttft={r1.ttft_s:.2f}s "
            f"t2_hit={hit2:.1f}% (ttft {r2.ttft_s:.2f}s) t3_hit={hit3:.1f}% (ttft {r3.ttft_s:.2f}s) "
            f"dec={r3.decode_tok_s:.1f} tok/s"
        )

    # Verify ctx prune-thinking cleans older reasoning_content (essential for MuseGlimmer).
    sess = tmp_path / "sess"
    sess.mkdir()
    cm = ContextManager(sess)
    cm.save(messages)
    cm.write_meta({"max_ctx": 262_144, "prompt_tokens": r3.prompt_tokens, "prefill_tok_s": 800.0, "supports_vision": True})
    assert ctx_main(["--session", str(sess), "prune-thinking", "--keep-last", "1"]) == 0
    pruned = cm.load()
    assert validate_messages(pruned) == []
    assert "reasoning_content" not in pruned[2]


def test_live_basalt_vision_attach_and_drop(tmp_path: Path) -> None:
    """Verify Muse Glimmer dynamic ViT-G/14 vision via ctx stage_image -> image_url -> ctx drop-images."""
    with LocalEngineClient(BASE_URL) as client:
        caps = client.discover(force=True)
        if not caps.supports_vision:
            pytest.skip("Active Basalt model has vision disabled")

        sess = tmp_path / "sess"
        sess.mkdir()
        png = _make_solid_png(tmp_path / "blue_box.png", (0, 0, 255), size=64)
        cm = ContextManager(sess)
        cm.write_meta({"max_ctx": caps.max_ctx, "prompt_tokens": 0, "prefill_tok_s": 800.0, "supports_vision": True})
        item = cm.stage_image(png, caption="What single primary color fills this image? Reply with one word.")
        msgs = [
            {"role": "system", "content": "Answer concisely in one word."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": item["caption"]},
                    {"type": "image_url", "image_url": {"url": item["data_url"]}},
                ],
            },
        ]
        cm.save(msgs)

        res = client.stream_chat(
            {"messages": msgs},
            session_id=f"live-basalt-vis-{uuid.uuid4().hex[:8]}",
            pinned_effort="low",
        )
        assert "blue" in res.content.lower(), f"Expected 'blue', got: {res.content!r}"

    assert ctx_main(["--session", str(sess), "drop-images"]) == 0
    after = cm.load()
    assert validate_messages(after) == []
    assert "base64" not in json.dumps(after)


def test_live_basalt_end_to_end_freeadapt_with_bwrap_and_verifier(tmp_path: Path) -> None:
    """Full end-to-end FreeAdapt run on Basalt Muse Glimmer 30B: bwrap bash + quick_check.sh + verifier.py."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "math_ops.py").write_text(
        "def compound_growth(principal: float, rate: float, periods: int) -> float:\n"
        "    # Bug: uses simple interest instead of compound interest\n"
        "    return principal * (1.0 + rate * periods)\n",
        encoding="utf-8",
    )
    (ws / "test_math_ops.py").write_text(
        "import unittest\n"
        "from math_ops import compound_growth\n\n"
        "class TestMathOps(unittest.TestCase):\n"
        "    def test_compound(self):\n"
        "        self.assertAlmostEqual(compound_growth(1000.0, 0.10, 3), 1331.0, places=6)\n"
        "    def test_zero_periods(self):\n"
        "        self.assertAlmostEqual(compound_growth(500.0, 0.05, 0), 500.0, places=6)\n",
        encoding="utf-8",
    )

    cfg = RunConfig(
        base_url=BASE_URL,
        workspace_dir=ws,
        session_dir=tmp_path / "sess",
        max_turns=10,
        use_bwrap=True,
        pinned_effort="low",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
    )
    res = FreeAdaptRunner(cfg).run(
        "Fix the bug in /workspace/math_ops.py so /workspace/test_math_ops.py passes. "
        "Verify with `quick_check.sh` and then summarize the fix concisely."
    )
    assert res.capabilities.kind == "basalt"
    assert res.overlay_name == "python_verify"
    assert res.turns >= 2
    assert res.trajectory_path.is_file()

    chk = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(ws), "-p", "test_*.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, f"Unit tests failed after FreeAdapt run:\n{chk.stdout}\n{chk.stderr}"

    # Verify strict positional tool-call/result validity in saved transcript.
    saved = json.loads((res.session_dir / "transcript.json").read_text(encoding="utf-8"))
    assert validate_messages(saved) == []

    later_hits = [m["kv_hit_pct"] for m in res.turn_metrics[1:]]
    assert later_hits and max(later_hits) >= 70.0, f"Unexpectedly low Basalt KV hits: {res.turn_metrics}"
    print(
        f"\n[basalt_e2e] model={res.capabilities.model_id} route={res.route_reason} turns={res.turns} "
        f"repairs={res.verifier_repairs} in={res.total_prompt_tokens} cached={res.total_cached_tokens} "
        f"out={res.total_completion_tokens} elapsed={res.elapsed_s:.1f}s hits={later_hits}"
    )
