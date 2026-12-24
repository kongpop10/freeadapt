"""KV-cache-aware atomic transcript.json manager, Prefix Break-Even Guard, and `ctx` CLI.

Uses Python stdlib only so `ctx` runs inside `bwrap --unshare-all` with zero venv dependencies.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import mimetypes
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
ZONE_B_MIN_TOKENS = 64_000
PHASE_RESET_MAX_TOKENS = 32_000
TAIL_EDIT_MIN_RATIO = 0.85
MASK_OUTPUT_MIN_CHARS = 4_096


class ContextGuardError(ValueError):
    """Raised when a transcript edit violates schema or the 260K Prefix Break-Even Guard."""


@dataclass(slots=True)
class PrefixGuardReport:
    allowed: bool
    old_tokens: int
    new_tokens: int
    shared_prefix_tokens: int
    reprefill_tokens: int
    est_reprefill_s: float
    reason: str


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    """Fast token estimator (~chars/4) with image budget for Ignis (no /tokenize)."""
    total = 4  # per-message framing
    content = msg.get("content")
    if isinstance(content, str):
        total += max(1, len(content) // 4) if content else 0
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text":
                txt = str(part.get("text") or "")
                total += max(1, len(txt) // 4) if txt else 0
            elif ptype in ("image_url", "input_image", "image"):
                total += 1024
            else:
                total += max(1, len(json.dumps(part, ensure_ascii=False)) // 4)

    for field in ("reasoning_content", "reasoning"):
        val = msg.get(field)
        if isinstance(val, str) and val:
            total += max(1, len(val) // 4)

    tcs = msg.get("tool_calls")
    if isinstance(tcs, list):
        for tc in tcs:
            total += max(4, len(json.dumps(tc, ensure_ascii=False)) // 4)
    return total


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def validate_messages(messages: Any) -> list[str]:
    """Validate OpenAI message structure and strict positional tool-call/result pairing.

    Returns a list of error strings (empty list means valid).
    Enforces MuseGlimmer's positional tool-result rule: every assistant message with K tool_calls
    must be immediately followed by exactly K role='tool' messages.
    """
    errors: list[str] = []
    if not isinstance(messages, list) or not messages:
        return ["transcript must be a non-empty JSON array of messages"]

    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if not isinstance(msg, dict):
            errors.append(f"message[{i}] must be a JSON object")
            i += 1
            continue
        role = msg.get("role")
        if role not in VALID_ROLES:
            errors.append(f"message[{i}] has invalid role {role!r}")
            i += 1
            continue
        if role == "tool":
            errors.append(f"message[{i}] is an orphaned role='tool' without preceding assistant tool_calls")
            i += 1
            continue

        if role == "assistant" and msg.get("tool_calls"):
            tcs = msg["tool_calls"]
            if not isinstance(tcs, list) or not tcs:
                errors.append(f"message[{i}].tool_calls must be a non-empty list")
                i += 1
                continue
            expected_ids: list[str] = []
            for j, tc in enumerate(tcs):
                if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                    errors.append(f"message[{i}].tool_calls[{j}] missing function object")
                    continue
                fn = tc["function"]
                if not isinstance(fn.get("name"), str) or not fn["name"]:
                    errors.append(f"message[{i}].tool_calls[{j}].function.name must be a non-empty string")
                if not isinstance(fn.get("arguments"), str):
                    errors.append(f"message[{i}].tool_calls[{j}].function.arguments must be a JSON string")
                expected_ids.append(str(tc.get("id") or ""))

            # Require K consecutive role='tool' replies matching positions (unless trailing in-flight turn).
            k = len(tcs)
            remaining = n - (i + 1)
            if remaining > 0:
                for offset in range(k):
                    idx = i + 1 + offset
                    if idx >= n or not isinstance(messages[idx], dict) or messages[idx].get("role") != "tool":
                        errors.append(
                            f"message[{i}] has {k} tool_calls but message[{idx}] is not a matching role='tool' result"
                        )
                        break
                    tid = messages[idx].get("tool_call_id")
                    if expected_ids[offset] and tid and tid != expected_ids[offset]:
                        errors.append(
                            f"message[{idx}].tool_call_id={tid!r} mismatches call[{offset}] id={expected_ids[offset]!r}"
                        )
                i += 1 + min(k, remaining)
                continue
        i += 1

    return errors


def _message_canonical(msg: dict[str, Any]) -> str:
    return json.dumps(msg, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def check_prefix_guard(
    old_messages: list[dict[str, Any]],
    new_messages: list[dict[str, Any]],
    *,
    prefill_tok_s: float = 800.0,
    measured_old_tokens: int | None = None,
) -> PrefixGuardReport:
    """Enforce the 260K Prefix Break-Even Guard against costly mid-prefix thrashing."""
    est_old = estimate_tokens(old_messages)
    scale = (measured_old_tokens / est_old) if (measured_old_tokens and est_old > 0) else 1.0
    old_toks = int(round(est_old * scale))
    new_toks = int(round(estimate_tokens(new_messages) * scale))

    shared_toks = 0
    for om, nm in zip(old_messages, new_messages):
        if _message_canonical(om) == _message_canonical(nm):
            shared_toks += int(round(estimate_message_tokens(om) * scale))
        else:
            break

    reprefill_toks = max(0, new_toks - shared_toks)
    rate = max(200.0, float(prefill_tok_s or 800.0))
    est_s = reprefill_toks / rate

    if old_toks <= ZONE_B_MIN_TOKENS:
        return PrefixGuardReport(True, old_toks, new_toks, shared_toks, reprefill_toks, est_s, "zone_a_ok")
    if shared_toks >= old_toks:
        return PrefixGuardReport(True, old_toks, new_toks, shared_toks, reprefill_toks, est_s, "append_only")
    if shared_toks >= int(TAIL_EDIT_MIN_RATIO * old_toks):
        return PrefixGuardReport(True, old_toks, new_toks, shared_toks, reprefill_toks, est_s, "tail_trim_ok")
    if new_toks <= PHASE_RESET_MAX_TOKENS:
        return PrefixGuardReport(True, old_toks, new_toks, shared_toks, reprefill_toks, est_s, "phase_reset_ok")
    if reprefill_toks <= PHASE_RESET_MAX_TOKENS:
        return PrefixGuardReport(True, old_toks, new_toks, shared_toks, reprefill_toks, est_s, "small_reprefill_ok")

    reason = (
        f"mid-prefix thrash blocked: edit at ~{shared_toks:,} tok inside {old_toks:,}-tok context "
        f"leaves {new_toks:,} tok (~{reprefill_toks:,} tok / ~{est_s:.0f}s cold re-prefill). "
        f"Use tail-only trim (last turns), full `ctx checkpoint` (<=32K), or pass --force."
    )
    return PrefixGuardReport(False, old_toks, new_toks, shared_toks, reprefill_toks, est_s, reason)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def strip_images_from_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Replace base64 image_url blocks with compact placeholders."""
    out = copy.deepcopy(messages)
    dropped = 0
    for msg in out:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        new_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("image_url", "input_image", "image"):
                dropped += 1
                new_parts.append({"type": "text", "text": "[image dropped]"})
            else:
                new_parts.append(part)
        msg["content"] = new_parts
    return out, dropped


def prune_thinking_from_messages(
    messages: list[dict[str, Any]],
    *,
    keep_last_assistant: int = 2,
) -> tuple[list[dict[str, Any]], int]:
    """Strip reasoning_content from older assistant turns (critical on MuseGlimmer)."""
    out = copy.deepcopy(messages)
    assistant_idxs = [i for i, m in enumerate(out) if m.get("role") == "assistant"]
    cutoff = set(assistant_idxs[-keep_last_assistant:]) if keep_last_assistant > 0 else set()
    removed_chars = 0
    for i in assistant_idxs:
        if i in cutoff:
            continue
        for key in ("reasoning_content", "reasoning"):
            val = out[i].pop(key, None)
            if isinstance(val, str):
                removed_chars += len(val)
    return out, removed_chars


def enforce_overflow_net(
    messages: list[dict[str, Any]],
    *,
    max_ctx: int,
    measured_tokens: int | None = None,
    threshold: float = 0.88,
    force_compact: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deterministic zero-LLM 88% safety net: drop images, prune old thinking, mask bulky tool outputs."""
    est = estimate_tokens(messages)
    current = max(est, measured_tokens or 0)
    limit = int(max_ctx * threshold)
    if not force_compact and current < limit:
        return messages, []

    actions: list[str] = []
    out, img_n = strip_images_from_messages(messages)
    if img_n:
        actions.append(f"dropped {img_n} image(s)")

    out, r_chars = prune_thinking_from_messages(out, keep_last_assistant=2)
    if r_chars:
        actions.append(f"pruned {r_chars} reasoning chars")

    # Mask bulky tool outputs (>4 KiB), leaving the most recent tool output intact.
    tool_idxs = [i for i, m in enumerate(out) if m.get("role") == "tool"]
    candidates = tool_idxs[:-1] if len(tool_idxs) > 1 else []
    masked = 0
    for idx in candidates:
        if not force_compact and estimate_tokens(out) < int(max_ctx * 0.78):
            break
        content = out[idx].get("content")
        if isinstance(content, str) and len(content) > MASK_OUTPUT_MIN_CHARS:
            head = content[:300].strip()
            out[idx]["content"] = (
                f"{head}\n... [masked {len(content) - 300} chars at 88% ctx safety net; "
                f"see /freehand/outputs/ logs] ..."
            )
            masked += 1
    if masked:
        actions.append(f"masked {masked} tool output(s)")

    return out, actions


class ContextManager:
    """Manages /freehand/transcript.json, /freehand/meta.json, and /freehand/pending_images.json."""

    def __init__(self, session_dir: Path) -> None:
        self.session_dir = session_dir.resolve()
        self.transcript_path = self.session_dir / "transcript.json"
        self.meta_path = self.session_dir / "meta.json"
        self.pending_images_path = self.session_dir / "pending_images.json"

    def read_meta(self) -> dict[str, Any]:
        if not self.meta_path.is_file():
            return {"max_ctx": 262_144, "prompt_tokens": 0, "prefill_tok_s": 800.0, "supports_vision": True}
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"max_ctx": 262_144, "prompt_tokens": 0, "prefill_tok_s": 800.0, "supports_vision": True}

    def write_meta(self, meta: dict[str, Any]) -> None:
        atomic_write_json(self.meta_path, meta)

    def load(self) -> list[dict[str, Any]]:
        return json.loads(self.transcript_path.read_text(encoding="utf-8"))

    def save(self, messages: list[dict[str, Any]]) -> None:
        errs = validate_messages(messages)
        if errs:
            raise ContextGuardError("; ".join(errs))
        atomic_write_json(self.transcript_path, messages)

    def sha256(self) -> str:
        if not self.transcript_path.is_file():
            return ""
        return hashlib.sha256(self.transcript_path.read_bytes()).hexdigest()

    def commit_edit(
        self,
        new_messages: list[dict[str, Any]],
        *,
        force: bool = False,
    ) -> PrefixGuardReport:
        errs = validate_messages(new_messages)
        if errs:
            raise ContextGuardError("invalid transcript schema: " + "; ".join(errs))
        old_messages = self.load() if self.transcript_path.is_file() else []
        meta = self.read_meta()
        report = check_prefix_guard(
            old_messages,
            new_messages,
            prefill_tok_s=float(meta.get("prefill_tok_s") or 800.0),
            measured_old_tokens=int(meta.get("prompt_tokens") or 0) or None,
        )
        if not report.allowed and not force:
            raise ContextGuardError(report.reason)
        atomic_write_json(self.transcript_path, new_messages)
        return report

    def stage_image(self, image_path: Path, caption: str = "") -> dict[str, Any]:
        meta = self.read_meta()
        if not meta.get("supports_vision", True):
            raise ContextGuardError("active model has vision disabled (/health images=false)")
        p = image_path.resolve()
        if not p.is_file():
            raise ContextGuardError(f"image not found: {image_path}")
        mime, _ = mimetypes.guess_type(str(p))
        if mime not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
            mime = "image/png"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        item = {
            "path": str(p),
            "name": p.name,
            "mime": mime,
            "caption": caption or f"Attached image: {p.name}",
            "data_url": f"data:{mime};base64,{b64}",
        }
        staged: list[dict[str, Any]] = []
        if self.pending_images_path.is_file():
            try:
                staged = json.loads(self.pending_images_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                staged = []
        staged.append(item)
        atomic_write_json(self.pending_images_path, staged)
        return item

    def pop_staged_images(self) -> list[dict[str, Any]]:
        if not self.pending_images_path.is_file():
            return []
        try:
            staged = json.loads(self.pending_images_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            staged = []
        self.pending_images_path.unlink(missing_ok=True)
        return staged if isinstance(staged, list) else []

    def checkpoint(self, summary: str, *, keep_last_messages: int = 0) -> PrefixGuardReport:
        """Collapse intermediate turns after turn 0 (system) and turn 1 (task) into a checkpoint."""
        msgs = self.load()
        head: list[dict[str, Any]] = []
        idx = 0
        if idx < len(msgs) and msgs[idx].get("role") == "system":
            head.append(msgs[idx])
            idx += 1
        if idx < len(msgs) and msgs[idx].get("role") == "user":
            head.append(msgs[idx])
            idx += 1

        tail: list[dict[str, Any]] = []
        if keep_last_messages > 0 and len(msgs) - idx > keep_last_messages:
            cand = msgs[-keep_last_messages:]
            # Never slice into the middle of an assistant/tool_calls group.
            while cand and cand[0].get("role") == "tool":
                cand = cand[1:]
            tail = cand

        checkpoint_msg = {
            "role": "user",
            "content": f"[harness checkpoint]\n{summary.strip()}",
        }
        new_msgs = [*head, checkpoint_msg, *tail]
        return self.commit_edit(new_msgs, force=False)


def _session_dir_from_env() -> Path:
    env_dir = os.environ.get("FREEHAND_SESSION")
    if env_dir:
        return Path(env_dir)
    tp = os.environ.get("TRANSCRIPT_PATH")
    if tp:
        return Path(tp).parent
    return Path("/freehand")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ctx", description="KV-cache-aware transcript.json helper")
    parser.add_argument("--session", type=Path, default=None, help="Session directory (default $FREEHAND_SESSION)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show context token usage and KV status")
    sub.add_parser("validate", help="Validate transcript.json schema")

    p_pt = sub.add_parser("prune-thinking", help="Strip reasoning_content from older turns")
    p_pt.add_argument("--keep-last", type=int, default=2)
    p_pt.add_argument("--force", action="store_true")

    p_do = sub.add_parser("drop-output", help="Replace bulky tool outputs at message indices with log pointers")
    p_do.add_argument("indices", nargs="+", type=int)
    p_do.add_argument("--force", action="store_true")

    p_cp = sub.add_parser("checkpoint", help="Reset conversation to system+task plus concise summary")
    p_cp.add_argument("summary_or_file", help="Summary text or path to a summary file")
    p_cp.add_argument("--keep-last", type=int, default=0)

    p_img = sub.add_parser("attach-image", help="Stage an image to be viewed on the next turn")
    p_img.add_argument("path", type=Path)
    p_img.add_argument("--caption", default="")

    p_di = sub.add_parser("drop-images", help="Drop base64 images from transcript.json")
    p_di.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    cm = ContextManager(args.session or _session_dir_from_env())

    try:
        if args.cmd == "status":
            msgs = cm.load()
            meta = cm.read_meta()
            est = estimate_tokens(msgs)
            max_ctx = int(meta.get("max_ctx") or 262_144)
            print(
                json.dumps(
                    {
                        "messages": len(msgs),
                        "est_tokens": est,
                        "last_prompt_tokens": meta.get("prompt_tokens", 0),
                        "max_ctx": max_ctx,
                        "pct": round(100.0 * max(est, int(meta.get("prompt_tokens") or 0)) / max(1, max_ctx), 1),
                        "supports_vision": meta.get("supports_vision", True),
                    }
                )
            )
            return 0

        if args.cmd == "validate":
            msgs = cm.load()
            errs = validate_messages(msgs)
            if errs:
                print("INVALID: " + "; ".join(errs), file=sys.stderr)
                return 1
            print(f"OK ({len(msgs)} messages, ~{estimate_tokens(msgs)} est tokens)")
            return 0

        if args.cmd == "prune-thinking":
            msgs = cm.load()
            new_msgs, chars = prune_thinking_from_messages(msgs, keep_last_assistant=args.keep_last)
            rep = cm.commit_edit(new_msgs, force=args.force)
            print(f"pruned {chars} reasoning chars ({rep.old_tokens} -> {rep.new_tokens} tok, {rep.reason})")
            return 0

        if args.cmd == "drop-output":
            msgs = cm.load()
            changed = 0
            for idx in args.indices:
                if 0 <= idx < len(msgs) and msgs[idx].get("role") == "tool":
                    msgs[idx]["content"] = f"[output dropped at message[{idx}]; see /freehand/outputs/]"
                    changed += 1
            rep = cm.commit_edit(msgs, force=args.force)
            print(f"dropped {changed} tool output(s) ({rep.old_tokens} -> {rep.new_tokens} tok, {rep.reason})")
            return 0

        if args.cmd == "checkpoint":
            p = Path(args.summary_or_file)
            summary = p.read_text(encoding="utf-8") if p.is_file() else args.summary_or_file
            rep = cm.checkpoint(summary, keep_last_messages=args.keep_last)
            print(f"checkpoint committed ({rep.old_tokens} -> {rep.new_tokens} tok, {rep.reason})")
            return 0

        if args.cmd == "attach-image":
            item = cm.stage_image(args.path, caption=args.caption)
            print(f"staged image {item['name']} ({item['mime']}) for next turn")
            return 0

        if args.cmd == "drop-images":
            msgs = cm.load()
            new_msgs, n = strip_images_from_messages(msgs)
            rep = cm.commit_edit(new_msgs, force=args.force)
            print(f"dropped {n} image(s) ({rep.old_tokens} -> {rep.new_tokens} tok, {rep.reason})")
            return 0

    except (ContextGuardError, OSError, json.JSONDecodeError) as exc:
        print(f"ctx error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
