"""Unified dual-engine client for local Ignis and Basalt servers on :8080."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import httpx

OPEN_THINK = "<think>"
CLOSE_THINK = "</think>"


class UpstreamBusyError(RuntimeError):
    """Retryable upstream saturation (Ignis 503/engine_full, Basalt 409/503)."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class KvRoomError(RuntimeError):
    """Upstream refused admission or stopped mid-stream due to KV/RAM pressure."""


@dataclass(slots=True)
class EngineCapabilities:
    kind: Literal["ignis", "basalt", "generic"]
    base_url: str
    model_id: str
    max_ctx: int = 262_144
    decode_lanes: int = 1
    supports_vision: bool = True
    supports_systemone: bool = False
    supports_tokenize: bool = False
    supports_response_format: bool = False
    supports_reasoning_effort: bool = False
    supports_return_progress: bool = False
    preserves_reasoning_in_template: bool = False
    raw_health: dict[str, Any] = field(default_factory=dict)
    raw_model: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ChatTurnResult:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    ttft_s: float = 0.0
    total_s: float = 0.0
    decode_tok_s: float = 0.0
    prefill_tok_s: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, Any] = field(default_factory=dict)


class ReasoningNormalizer:
    """Normalizes reasoning_content, legacy reasoning, and inline <think>...</think> blocks."""

    def __init__(self) -> None:
        self._in_think = False
        self._pending = ""

    @staticmethod
    def _coerce(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False)

    def feed(self, delta: dict[str, Any], finish_reason: str | None = None) -> tuple[str, str]:
        r_parts: list[str] = []
        c_parts: list[str] = []

        raw_r = delta.get("reasoning_content")
        if raw_r is None:
            raw_r = delta.get("reasoning")
        if raw_r is not None:
            text = self._coerce(raw_r)
            if text:
                r_parts.append(text)

        raw_c = delta.get("content")
        if raw_c is not None:
            ri, ci = self._split_inline(self._coerce(raw_c))
            if ri:
                r_parts.append(ri)
            if ci:
                c_parts.append(ci)

        if finish_reason is not None and self._pending:
            (r_parts if self._in_think else c_parts).append(self._pending)
            self._pending = ""

        return "".join(r_parts), "".join(c_parts)

    def _split_inline(self, text: str) -> tuple[str, str]:
        buf = self._pending + text
        self._pending = ""
        r_out: list[str] = []
        c_out: list[str] = []
        while buf:
            target = CLOSE_THINK if self._in_think else OPEN_THINK
            idx = buf.find(target)
            if idx != -1:
                if idx > 0:
                    (r_out if self._in_think else c_out).append(buf[:idx])
                buf = buf[idx + len(target) :]
                self._in_think = not self._in_think
                continue
            hold = 0
            for length in range(min(len(buf), len(target) - 1), 0, -1):
                if buf.endswith(target[:length]):
                    hold = length
                    break
            emit = buf[: len(buf) - hold] if hold else buf
            if emit:
                (r_out if self._in_think else c_out).append(emit)
            self._pending = buf[len(buf) - hold :] if hold else ""
            break
        return "".join(r_out), "".join(c_out)


def sanitize_chat_payload(
    payload: dict[str, Any],
    caps: EngineCapabilities,
    *,
    lane_class: str = "interactive",
    pinned_effort: str | None = None,
    pinned_date: str | None = None,
) -> dict[str, Any]:
    """Sanitize an OpenAI /v1/chat/completions payload for Ignis or Basalt."""
    req = dict(payload)
    req["model"] = req.get("model") or caps.model_id
    req["stream"] = True
    req["stream_options"] = {"include_usage": True}

    # Omit non-positive max_tokens so Basalt (without --fit-max-tokens) never raises ContextOverflow.
    if req.get("max_tokens") is None or (isinstance(req.get("max_tokens"), int) and req["max_tokens"] <= 0):
        req.pop("max_tokens", None)

    if caps.kind == "ignis":
        rf = req.get("response_format")
        if isinstance(rf, dict) and rf.get("type") not in (None, "text"):
            req.pop("response_format", None)
        for basalt_only in ("return_progress", "reasoning_budget_tokens", "current_date"):
            req.pop(basalt_only, None)
        # Verified live on Ignis v0.11.2: mixing reasoning_effort with enable_thinking=false returns HTTP 400.
        if req.get("enable_thinking") is False:
            req.pop("reasoning_effort", None)
        req.setdefault("class", lane_class)
    elif caps.kind == "basalt":
        req.pop("class", None)
        req.pop("current_date", None)
        if not caps.supports_reasoning_effort:
            req.pop("reasoning_effort", None)
        elif pinned_effort and "reasoning_effort" not in req and req.get("enable_thinking") is not False:
            req["reasoning_effort"] = pinned_effort
        if caps.supports_return_progress:
            req.setdefault("return_progress", True)
        # Basalt MuseGlimmer ignores/rejects preserve_thinking; keep it off Basalt requests.
        req.pop("preserve_thinking", None)

    return req


def _parse_retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.2, float(raw))
    except ValueError:
        return None


def _is_kv_room_error(text: str) -> bool:
    low = text.lower()
    return any(
        marker in low
        for marker in (
            "context_kv_room",
            "kv pool has no room",
            "kv_grow_err",
            "context_length_exceeded",
            "exceeds the context window",
            "ram_free_mib",
            "leaves no room to answer",
        )
    )


class LocalEngineClient:
    """Auto-discovering streaming client for Local LLM Manager (Ignis & Basalt)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        http_client: httpx.Client | None = None,
        read_timeout_s: float | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # Cold 240K-260K prefill takes 5+ minutes; keep read timeout unbounded by default.
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=read_timeout_s, write=30.0, pool=10.0)
        )
        self._caps: EngineCapabilities | None = None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> LocalEngineClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def discover(self, *, force: bool = False) -> EngineCapabilities:
        """Probe /health and /v1/models to detect Ignis vs Basalt and live context limits."""
        if self._caps is not None and not force:
            return self._caps

        health: dict[str, Any] = {}
        try:
            hr = self._client.get(f"{self.base_url}/health", timeout=5.0)
            if hr.status_code == 503:
                raise UpstreamBusyError("Upstream server is still loading", _parse_retry_after(hr))
            if hr.status_code < 400:
                health = hr.json()
        except httpx.HTTPError as exc:
            raise UpstreamBusyError(f"Failed to probe {self.base_url}/health: {exc}") from exc

        mr = self._client.get(f"{self.base_url}/v1/models", timeout=5.0)
        mr.raise_for_status()
        models_body = mr.json()
        entries = models_body.get("data") or []
        chosen = next((e for e in entries if e.get("active")), None) or (entries[0] if entries else {})

        if health.get("service") == "basalt":
            model_id = str(health.get("model") or chosen.get("id") or "basalt")
            meta_ctx = (chosen.get("meta") or {}).get("n_ctx") if isinstance(chosen.get("meta"), dict) else None
            max_ctx = int(health.get("max_context") or chosen.get("context_length") or meta_ctx or 131_072)
            basalt_meta = chosen.get("basalt") if isinstance(chosen.get("basalt"), dict) else {}
            slots = max(1, int(basalt_meta.get("slots") or 1))
            # Detect MuseGlimmer specifically because its template keeps all prior reasoning_content.
            is_muse = "muse" in model_id.lower() or "glimmer" in model_id.lower()
            caps = EngineCapabilities(
                kind="basalt",
                base_url=self.base_url,
                model_id=model_id,
                max_ctx=max_ctx,
                decode_lanes=slots,
                supports_vision=bool(health.get("images", False)),
                supports_systemone=False,
                supports_tokenize=True,
                supports_response_format=True,
                supports_reasoning_effort=bool(chosen.get("reasoning")) or is_muse,
                supports_return_progress=True,
                preserves_reasoning_in_template=is_muse,
                raw_health=health,
                raw_model=chosen,
            )
        elif chosen.get("owned_by") == "ignis":
            model_id = str(chosen.get("id") or "ignis")
            max_ctx = int(chosen.get("max_model_len") or 262_144)
            lanes = max(1, int(chosen.get("decode_lanes") or 1))
            caps = EngineCapabilities(
                kind="ignis",
                base_url=self.base_url,
                model_id=model_id,
                max_ctx=max_ctx,
                decode_lanes=lanes,
                supports_vision=True,
                supports_systemone=True,
                supports_tokenize=False,
                supports_response_format=False,
                supports_reasoning_effort=False,
                supports_return_progress=False,
                preserves_reasoning_in_template=False,
                raw_health=health,
                raw_model=chosen,
            )
        else:
            model_id = str(chosen.get("id") or "default")
            max_ctx = int(chosen.get("max_model_len") or chosen.get("context_length") or 131_072)
            caps = EngineCapabilities(
                kind="generic",
                base_url=self.base_url,
                model_id=model_id,
                max_ctx=max_ctx,
                decode_lanes=1,
                supports_vision=True,
                raw_health=health,
                raw_model=chosen,
            )

        self._caps = caps
        return caps

    def count_tokens(self, text: str) -> int | None:
        """Exact token count via Basalt POST /tokenize; returns None on Ignis (404)."""
        caps = self.discover()
        if not caps.supports_tokenize:
            return None
        try:
            r = self._client.post(f"{self.base_url}/tokenize", json={"content": text}, timeout=10.0)
            if r.status_code == 200:
                tokens = r.json().get("tokens")
                if isinstance(tokens, list):
                    return len(tokens)
        except (httpx.HTTPError, ValueError):
            pass
        return None

    def systemone_choice(
        self,
        state: str,
        instructions: str,
        criteria: dict[str, str],
        *,
        timeout_s: float = 15.0,
    ) -> tuple[str | None, float, str]:
        """Zero-VRAM choice classification via Ignis POST /v1/systemone.

        Returns (choice_key_or_None, confidence, reason).
        """
        caps = self.discover()
        if not caps.supports_systemone:
            return None, 0.0, "unsupported"
        payload = {
            "state": state,
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
            "enable_thinking": False,
        }
        try:
            r = self._client.post(f"{self.base_url}/v1/systemone", json=payload, timeout=timeout_s)
            if r.status_code == 503:
                return None, 0.0, "http_503"
            r.raise_for_status()
            body = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            return None, 0.0, f"error:{exc}"

        ans = (body.get("answers") or {}).get("route") or {}
        if ans.get("type") == "error":
            return None, 0.0, str(ans.get("code") or "systemone_error")
        choice = ans.get("choice")
        probs = ans.get("probabilities") or {}
        conf = ans.get("confidence")
        if conf is None and isinstance(probs, dict) and probs:
            conf = max(float(v) for v in probs.values())
        return (str(choice) if choice is not None else None), float(conf or 0.0), "ok"

    def structured_choice(
        self,
        state: str,
        instructions: str,
        criteria: dict[str, str],
        *,
        reasoning_budget_tokens: int = 128,
    ) -> tuple[str | None, float, str]:
        """Zero-VRAM grammar-constrained choice classification via Basalt native json_schema.

        Returns (choice_key_or_None, confidence, reason).
        """
        caps = self.discover()
        if not caps.supports_response_format or not criteria:
            return None, 0.0, "unsupported"

        keys = list(criteria.keys())
        lines = [f"- {k}: {v}" for k, v in criteria.items()]
        prompt = (
            f"{instructions}\n\n"
            f"Options:\n" + "\n".join(lines) + "\n\n"
            f"Task:\n{state}\n\n"
            "Return JSON with key `choice` matching exactly one option."
        )
        schema = {
            "type": "object",
            "properties": {"choice": {"type": "string", "enum": keys}},
            "required": ["choice"],
            "additionalProperties": False,
        }
        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "overlay_route", "strict": True, "schema": schema},
            },
            "temperature": 0.0,
            "reasoning_budget_tokens": reasoning_budget_tokens,
        }
        try:
            res = self.stream_chat(
                payload,
                session_id="fa-route",
                pinned_effort="low" if caps.supports_reasoning_effort else None,
                max_retries=1,
            )
            parsed = json.loads(res.content)
            choice = parsed.get("choice") if isinstance(parsed, dict) else None
        except Exception as exc:
            return None, 0.0, f"error:{exc}"

        if isinstance(choice, str) and choice in criteria:
            return choice, 1.0, "ok"
        return None, 0.0, "invalid_choice"

    def stream_chat(
        self,
        payload: dict[str, Any],
        *,
        session_id: str,
        lane_class: str = "interactive",
        pinned_effort: str | None = None,
        pinned_date: str | None = None,
        max_retries: int = 4,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> ChatTurnResult:
        """Stream /v1/chat/completions with engine sanitization, retries, and exact KV telemetry."""
        caps = self.discover()
        req = sanitize_chat_payload(
            payload,
            caps,
            lane_class=lane_class,
            pinned_effort=pinned_effort,
            pinned_date=pinned_date,
        )
        headers = {
            "Content-Type": "application/json",
            "x-session-id": session_id,
            "x-session-conversations": "1",
        }
        url = f"{self.base_url}/v1/chat/completions"

        attempt = 0
        while True:
            attempt += 1
            try:
                return self._stream_once(url, req, headers, on_progress=on_progress)
            except UpstreamBusyError as exc:
                if attempt >= max_retries:
                    raise
                delay = exc.retry_after if exc.retry_after is not None else min(4.0, 0.5 * (2 ** (attempt - 1)))
                time.sleep(delay + random.uniform(0.0, 0.25))

    def _stream_once(
        self,
        url: str,
        req: dict[str, Any],
        headers: dict[str, str],
        *,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> ChatTurnResult:
        t0 = time.perf_counter()
        first_token_t: float | None = None
        norm = ReasoningNormalizer()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        calls_by_idx: dict[int, list[Any]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}

        with self._client.stream("POST", url, json=req, headers=headers) as resp:
            if resp.status_code in (409, 503):
                body = resp.read().decode("utf-8", errors="replace")
                raise UpstreamBusyError(f"HTTP {resp.status_code}: {body[:200]}", _parse_retry_after(resp))
            if resp.status_code >= 400:
                body = resp.read().decode("utf-8", errors="replace")
                if _is_kv_room_error(body):
                    raise KvRoomError(f"HTTP {resp.status_code}: {body[:300]}")
                raise httpx.HTTPStatusError(
                    f"HTTP {resp.status_code}: {body[:400]}", request=resp.request, response=resp
                )

            for raw_line in resp.iter_lines():
                if not raw_line or not raw_line.startswith("data:"):
                    continue
                data_str = raw_line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if "error" in chunk:
                    err = chunk["error"]
                    msg = str(err.get("message") or err)
                    if _is_kv_room_error(msg):
                        raise KvRoomError(msg)
                    raise RuntimeError(f"Upstream stream error: {msg}")

                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
                if chunk.get("prompt_progress") and on_progress:
                    on_progress(chunk["prompt_progress"])

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                fr = choice.get("finish_reason")
                if fr is not None:
                    finish_reason = fr

                r_txt, c_txt = norm.feed(delta, finish_reason=fr)
                if r_txt:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    reasoning_parts.append(r_txt)
                if c_txt:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    content_parts.append(c_txt)

                for tc in delta.get("tool_calls") or []:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    idx = int(tc.get("index", len(calls_by_idx)))
                    slot = calls_by_idx.setdefault(idx, [None, [], []])
                    if tc.get("id"):
                        slot[0] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot[1].append(fn["name"])
                    if fn.get("arguments"):
                        slot[2].append(fn["arguments"])

        total_s = time.perf_counter() - t0
        ttft_s = (first_token_t - t0) if first_token_t is not None else total_s
        decode_s = max(1e-6, total_s - ttft_s)

        tool_calls: list[dict[str, Any]] = []
        for idx in sorted(calls_by_idx):
            tc_id, name_parts, arg_parts = calls_by_idx[idx]
            tool_calls.append(
                {
                    "id": tc_id or f"call_{idx}",
                    "type": "function",
                    "function": {"name": "".join(name_parts), "arguments": "".join(arg_parts)},
                }
            )

        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        uncached_prompt = max(0, prompt_tokens - cached_tokens)
        decode_tok_s = float(timings.get("predicted_per_second") or 0.0)
        if decode_tok_s <= 0.0 and completion_tokens > 1:
            decode_tok_s = completion_tokens / decode_s
        prefill_tok_s = float(timings.get("prompt_per_second") or 0.0)
        if prefill_tok_s <= 0.0 and uncached_prompt > 0:
            prefill_tok_s = uncached_prompt / max(1e-3, ttft_s)

        return ChatTurnResult(
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            ttft_s=ttft_s,
            total_s=total_s,
            decode_tok_s=decode_tok_s,
            prefill_tok_s=prefill_tok_s,
            usage=usage,
            timings=timings,
        )
