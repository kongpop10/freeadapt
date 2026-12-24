"""Live Ignis verification suite against active Local LLM Manager server on 127.0.0.1:8080."""

from __future__ import annotations

import json
import struct
import uuid
import zlib
from pathlib import Path

import httpx
import pytest

from freeadapt.ctx import ContextManager, validate_messages
from freeadapt.engine import LocalEngineClient
from freeadapt.overlays import IngressRouter
from freeadapt.runner import DEFAULT_HARNESSES_DIR, FreeAdaptRunner, RunConfig

BASE_URL = "http://127.0.0.1:8080"


def _ignis_available() -> bool:
    try:
        r = httpx.get(f"{BASE_URL}/v1/models", timeout=3.0)
        if r.status_code != 200:
            return False
        data = r.json().get("data") or []
        return bool(data and data[0].get("owned_by") == "ignis")
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ignis_available(), reason="Live Ignis server not active on 127.0.0.1:8080")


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


def test_live_ignis_discovery_and_sanitizer() -> None:
    with LocalEngineClient(BASE_URL) as client:
        caps = client.discover(force=True)
        assert caps.kind == "ignis"
        assert caps.max_ctx == 262_144
        assert caps.decode_lanes >= 1
        assert caps.supports_systemone is True
        assert caps.supports_tokenize is False
        assert caps.supports_response_format is False

        # Send fields that would normally trigger HTTP 400 on raw Ignis; sanitizer must clean them.
        res = client.stream_chat(
            {
                "messages": [{"role": "user", "content": "Reply with exactly one word: READY"}],
                "max_tokens": 0,
                "enable_thinking": False,
                "reasoning_effort": "low",
                "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
                "return_progress": True,
            },
            session_id=f"live-san-{uuid.uuid4().hex[:8]}",
        )
        assert "READY" in res.content.upper()
        assert res.prompt_tokens > 0
        assert res.completion_tokens >= 1


def test_live_ignis_systemone_ingress_router() -> None:
    router = IngressRouter(DEFAULT_HARNESSES_DIR, min_confidence=0.60)
    with LocalEngineClient(BASE_URL) as client:
        ov_code, reason_code = router.route(
            "Fix the bug in /workspace/calc.py and make all Python unit tests pass.", client
        )
        assert ov_code.name == "python_verify", f"Expected python_verify, got {ov_code.name} ({reason_code})"
        assert reason_code.startswith("systemone:"), reason_code

        ov_open, reason_open = router.route(
            "Write a short haiku about mountain rain in autumn.", client
        )
        assert ov_open.name == "open", f"Expected open, got {ov_open.name} ({reason_open})"
        assert reason_open.startswith("systemone:"), reason_open


def test_live_ignis_multiturn_kv_prefix_hit_above_90_pct() -> None:
    """Verify append-only multi-turn context preserves >90% VRAM KV cache on Ignis."""
    # ~4.5K-token immutable Turn-1 prefix: large enough for clean page alignment, fast to prefill (<6s).
    corpus_lines = [
        f"record_{i:04d}: region=ap-southeast-{i % 5}, quota={100 + i}, status={'active' if i % 2 == 0 else 'standby'}"
        for i in range(260)
    ]
    corpus = "\n".join(corpus_lines)
    sid = f"live-kv-{uuid.uuid4().hex[:8]}"
    messages = [
        {"role": "system", "content": "Answer concisely in one short line."},
        {"role": "user", "content": f"Reference dataset:\n{corpus}\n\nWhat is the quota for record_0042?"},
    ]
    with LocalEngineClient(BASE_URL) as client:
        r1 = client.stream_chat({"messages": messages, "enable_thinking": False}, session_id=sid)
        assert "142" in r1.content
        assert r1.prompt_tokens > 3500

        messages.append({"role": "assistant", "content": r1.content})
        messages.append({"role": "user", "content": "Now what is the quota for record_0199?"})
        r2 = client.stream_chat({"messages": messages, "enable_thinking": False}, session_id=sid)
        assert "299" in r2.content
        hit2 = 100.0 * r2.cached_tokens / max(1, r2.prompt_tokens)
        assert hit2 >= 90.0, f"Turn-2 KV hit too low: {hit2:.1f}% ({r2.cached_tokens}/{r2.prompt_tokens})"

        messages.append({"role": "assistant", "content": r2.content})
        messages.append({"role": "user", "content": "And what is the status of record_0007?"})
        r3 = client.stream_chat({"messages": messages, "enable_thinking": False}, session_id=sid)
        assert "standby" in r3.content.lower()
        hit3 = 100.0 * r3.cached_tokens / max(1, r3.prompt_tokens)
        assert hit3 >= 90.0, f"Turn-3 KV hit too low: {hit3:.1f}% ({r3.cached_tokens}/{r3.prompt_tokens})"
        print(
            f"\n[live_kv] prompt={r3.prompt_tokens} t2_hit={hit2:.1f}% (ttft {r2.ttft_s:.2f}s) "
            f"t3_hit={hit3:.1f}% (ttft {r3.ttft_s:.2f}s)"
        )


def test_live_ignis_vision_attach_and_drop(tmp_path: Path) -> None:
    """Verify native image_url inspection via ctx stage_image + clean drop on DaisyRose Ignis."""
    sess = tmp_path / "sess"
    sess.mkdir()
    png = _make_solid_png(tmp_path / "red_box.png", (255, 0, 0), size=64)
    cm = ContextManager(sess)
    cm.write_meta({"max_ctx": 262_144, "prompt_tokens": 0, "prefill_tok_s": 800.0, "supports_vision": True})
    item = cm.stage_image(png, caption="What single primary color fills this image? Reply with one word.")
    msgs = [
        {"role": "system", "content": "Answer concisely."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": item["caption"]},
                {"type": "image_url", "image_url": {"url": item["data_url"]}},
            ],
        },
    ]
    cm.save(msgs)

    with LocalEngineClient(BASE_URL) as client:
        res = client.stream_chat(
            {"messages": msgs, "enable_thinking": False},
            session_id=f"live-vis-{uuid.uuid4().hex[:8]}",
        )
        assert "red" in res.content.lower(), f"Expected 'red', got: {res.content!r}"

    # Verify ctx drop-images strips base64 cleanly and keeps transcript valid.
    from freeadapt.ctx import main as ctx_main

    assert ctx_main(["--session", str(sess), "drop-images"]) == 0
    after = cm.load()
    assert validate_messages(after) == []
    assert "base64" not in json.dumps(after)


def test_live_ignis_end_to_end_freeadapt_with_bwrap_and_verifier(tmp_path: Path) -> None:
    """Full end-to-end FreeAdapt run on DaisyRose Ignis: bwrap bash + quick_check.sh + verifier.py."""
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
        enable_thinking=True,
    )
    res = FreeAdaptRunner(cfg).run(
        "Fix the bug in /workspace/math_ops.py so /workspace/test_math_ops.py passes. "
        "Verify with `quick_check.sh` and then summarize the fix concisely."
    )
    assert res.capabilities.kind == "ignis"
    assert res.overlay_name == "python_verify"
    assert res.turns >= 2
    assert res.trajectory_path.is_file()

    # Confirm the fix actually passes unittest independently on host.
    import subprocess, sys

    chk = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(ws), "-p", "test_*.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, f"Unit tests failed after FreeAdapt run:\n{chk.stdout}\n{chk.stderr}"

    # Confirm KV cache reuse worked across multi-turn agent loop and reasoning_content was omitted on wire.
    traj = json.loads(res.trajectory_path.read_text(encoding="utf-8"))
    assert traj["keep_reasoning_in_history"] is False
    assert all("reasoning_content" not in m for m in traj["messages"])

    later_hits = [m["kv_hit_pct"] for m in res.turn_metrics[1:]]
    assert later_hits and max(later_hits) >= 75.0, f"Unexpectedly low agent KV hits: {res.turn_metrics}"
    print(
        f"\n[live_e2e] route={res.route_reason} turns={res.turns} repairs={res.verifier_repairs} "
        f"in={res.total_prompt_tokens} cached={res.total_cached_tokens} out={res.total_completion_tokens} "
        f"elapsed={res.elapsed_s:.1f}s hits={later_hits}"
    )
