"""Unified dual-engine client for local Ignis and Basalt servers on :8080."""

from __future__ import annotations

import json
import random
import re
import time
import zlib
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
    kind: Literal["ignis", "basalt", "ember", "generic"]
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
    supports_wsp_scale: bool = False
    wsp_default_scale: float | None = None
    wsp_adapters: tuple[str, ...] = ()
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
    cot_breaker_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, Any] = field(default_factory=dict)


_DOUBT_PIVOT_RE = re.compile(
    r"\b(?:wait|actually|hold on|let me (?:recheck|double[- ]check|re-evaluate|reconsider)|hmm|on second thought)\b",
    re.IGNORECASE,
)
_MCQ_CONCLUDE_RE = re.compile(
    r"(?i:(?:therefore|thus|so|hence|conclude|final\s+answer|answer\s+is|correct\s+(?:option|choice|answer)))"
    r"[^.\n]{0,80}\b(?i:(?:option|choice|answer)\s+(?:is\s+)?|(?:is|:)\s+)[\(\[\*]*([A-D])[\)\]\*]?(?=\s|[.,;:\)\]]|$)"
)


@dataclass(slots=True)
class CoTBreakerConfig:
    """Configuration for live streaming Chain-of-Thought circuit breaking."""

    enabled: bool = True
    max_reasoning_chars: int = 15_000
    min_check_chars: int = 2_000
    check_interval_chars: int = 256
    zlib_ratio_threshold: float = 0.16
    doubt_pivot_threshold: int = 6
    trigram_novelty_threshold: float = 0.48
    answer_converge_min_chars: int = 4_800


class CoTCircuitBreaker:
    """Detects runaway loops, circular doubt spirals, and converged re-checks in <think>."""

    def __init__(self, config: CoTBreakerConfig | None = None) -> None:
        self.config = config or CoTBreakerConfig()
        self._buf: list[str] = []
        self._total_chars = 0
        self._next_check_at = self.config.min_check_chars
        self.tripped_reason: str | None = None

    @staticmethod
    def count_doubt_pivots(text: str) -> int:
        return len(_DOUBT_PIVOT_RE.findall(text))

    @staticmethod
    def _trigram_novelty(text: str) -> float:
        words = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        if len(words) < 12:
            return 1.0
        trigrams = list(zip(words, words[1:], words[2:]))
        return len(set(trigrams)) / max(1, len(trigrams))

    @staticmethod
    def _has_repeated_block(tail: str, block_len: int = 48, min_repeats: int = 3) -> bool:
        if len(tail) < block_len * min_repeats:
            return False
        seen: dict[str, int] = {}
        step = 16
        for i in range(0, len(tail) - block_len + 1, step):
            seg = tail[i : i + block_len]
            if not seg.strip():
                continue
            cnt = seen.get(seg, 0) + 1
            if cnt >= min_repeats:
                return True
            seen[seg] = cnt
        return False

    def feed(self, chunk: str) -> str | None:
        if not self.config.enabled or not chunk or self.tripped_reason is not None:
            return self.tripped_reason
        self._buf.append(chunk)
        self._total_chars += len(chunk)

        if self.config.max_reasoning_chars > 0 and self._total_chars >= self.config.max_reasoning_chars:
            self.tripped_reason = "max_chars"
            return self.tripped_reason

        if self._total_chars < self._next_check_at:
            return None
        self._next_check_at = self._total_chars + max(64, self.config.check_interval_chars)

        full = "".join(self._buf)
        tail_zlib = full[-1600:]
        if len(tail_zlib) >= 1200:
            raw = tail_zlib.encode("utf-8", errors="ignore")
            ratio = len(zlib.compress(raw, level=6)) / max(1, len(raw))
            if ratio < self.config.zlib_ratio_threshold:
                self.tripped_reason = f"repetition_zlib({ratio:.2f})"
                return self.tripped_reason

        tail = full[-2400:]
        if self._has_repeated_block(tail):
            self.tripped_reason = "repetition_phrase"
            return self.tripped_reason

        if self._total_chars >= 3_200:
            recent = full[-1600:]
            pivots = self.count_doubt_pivots(recent)
            novelty = self._trigram_novelty(recent)
            if pivots >= self.config.doubt_pivot_threshold and novelty < self.config.trigram_novelty_threshold:
                self.tripped_reason = f"hesitation_spiral(pivots={pivots},nov={novelty:.2f})"
                return self.tripped_reason

        if self._total_chars >= self.config.answer_converge_min_chars:
            conclusions = [m.upper() for m in _MCQ_CONCLUDE_RE.findall(full[-3600:])]
            if len(conclusions) >= 2 and conclusions[-1] == conclusions[-2]:
                if self.count_doubt_pivots(full[-400:]) >= 1:
                    self.tripped_reason = f"answer_converged({conclusions[-1]})"
                    return self.tripped_reason

        return None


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
        if not caps.supports_wsp_scale or req.get("wsp_scale") is None:
            req.pop("wsp_scale", None)
        else:
            req["wsp_scale"] = float(req["wsp_scale"])
        adapter = req.get("wsp_adapter")
        if not adapter or not isinstance(adapter, str) or adapter not in caps.wsp_adapters:
            req.pop("wsp_adapter", None)
        req.setdefault("class", lane_class)
    elif caps.kind == "basalt":
        req.pop("class", None)
        req.pop("current_date", None)
        req.pop("wsp_scale", None)
        req.pop("wsp_adapter", None)
        if not caps.supports_reasoning_effort:
            req.pop("reasoning_effort", None)
        elif pinned_effort and "reasoning_effort" not in req and req.get("enable_thinking") is not False:
            req["reasoning_effort"] = pinned_effort
        if caps.supports_return_progress:
            req.setdefault("return_progress", True)
        # Basalt MuseGlimmer ignores/rejects preserve_thinking; keep it off Basalt requests.
        req.pop("preserve_thinking", None)
    elif caps.kind == "ember":
        for unsupported in (
            "class",
            "current_date",
            "wsp_scale",
            "wsp_adapter",
            "return_progress",
            "reasoning_budget_tokens",
            "preserve_thinking",
        ):
            req.pop(unsupported, None)
        # Ember ignores enable_thinking=false (both top-level and chat_template_kwargs);
        # map to reasoning_effort="none" and floor max_tokens>=512 so thinking never starves content.
        ctk = req.get("chat_template_kwargs")
        ctk_no_think = isinstance(ctk, dict) and ctk.get("enable_thinking") is False
        if req.pop("enable_thinking", None) is False or ctk_no_think:
            if isinstance(ctk, dict):
                cleaned_ctk = {k: v for k, v in ctk.items() if k != "enable_thinking"}
                if cleaned_ctk:
                    req["chat_template_kwargs"] = cleaned_ctk
                else:
                    req.pop("chat_template_kwargs", None)
            req["reasoning_effort"] = "none"
            if isinstance(req.get("max_tokens"), int) and req["max_tokens"] < 512:
                req["max_tokens"] = 512
        elif pinned_effort and "reasoning_effort" not in req:
            req["reasoning_effort"] = pinned_effort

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
            wsp_raw = chosen.get("wsp_default_scale")
            wsp_default = float(wsp_raw) if isinstance(wsp_raw, (int, float)) else None
            wsp_ad_raw = chosen.get("wsp_adapters")
            wsp_adapters = (
                tuple(str(x) for x in wsp_ad_raw if isinstance(x, str) and x.strip())
                if isinstance(wsp_ad_raw, list)
                else ()
            )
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
                supports_wsp_scale=wsp_default is not None,
                wsp_default_scale=wsp_default,
                wsp_adapters=wsp_adapters,
                raw_health=health,
                raw_model=chosen,
            )
        elif chosen.get("owned_by") == "ember":
            model_id = str(chosen.get("id") or "ember")
            max_ctx = int(chosen.get("max_model_len") or chosen.get("context_length") or 131_072)
            is_muse = "muse" in model_id.lower() or "glimmer" in model_id.lower()
            caps = EngineCapabilities(
                kind="ember",
                base_url=self.base_url,
                model_id=model_id,
                max_ctx=max_ctx,
                decode_lanes=1,
                supports_vision=bool(chosen.get("vision", False)),
                supports_systemone=False,
                supports_tokenize=False,
                supports_response_format=False,
                supports_reasoning_effort=True,
                supports_return_progress=False,
                preserves_reasoning_in_template=is_muse,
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

    def systemone_decide(
        self,
        state: str,
        questions: dict[str, dict[str, Any]],
        *,
        timeout_s: float = 15.0,
    ) -> dict[str, dict[str, Any]]:
        """Zero-decode batched choice/score/noul inference via Ignis POST /v1/systemone."""
        caps = self.discover()
        if not caps.supports_systemone:
            return {k: {"type": "error", "code": "unsupported"} for k in questions}
        payload = {
            "state": state,
            "questions": questions,
            "enable_thinking": False,
        }
        try:
            r = self._client.post(f"{self.base_url}/v1/systemone", json=payload, timeout=timeout_s)
            if r.status_code == 503:
                return {k: {"type": "error", "code": "http_503"} for k in questions}
            r.raise_for_status()
            body = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            err = f"error:{exc}"
            return {k: {"type": "error", "code": err} for k in questions}

        answers = body.get("answers") or {}
        out: dict[str, dict[str, Any]] = {}
        for name in questions:
            ans = answers.get(name)
            out[name] = ans if isinstance(ans, dict) else {"type": "error", "code": "missing"}
        return out

    def decide_noul(
        self,
        state: str,
        instructions: str,
        *,
        timeout_s: float = 15.0,
    ) -> tuple[float | None, str]:
        """Zero-decode calibrated binary probability via Ignis POST /v1/systemone noul."""
        res = self.systemone_decide(
            state=state,
            questions={"q": {"type": "noul", "instructions": instructions}},
            timeout_s=timeout_s,
        )["q"]
        if res.get("type") == "error" or res.get("noul") is None:
            return None, str(res.get("code") or "systemone_error")
        return float(res["noul"]), "ok"

    def decide_score(
        self,
        state: str,
        instructions: str,
        criteria: list[str],
        *,
        timeout_s: float = 15.0,
    ) -> tuple[float | None, float, str]:
        """Zero-decode calibrated rubric expectation via Ignis POST /v1/systemone score."""
        res = self.systemone_decide(
            state=state,
            questions={"q": {"type": "score", "instructions": instructions, "criteria": criteria}},
            timeout_s=timeout_s,
        )["q"]
        if res.get("type") == "error" or res.get("score") is None:
            return None, 0.0, str(res.get("code") or "systemone_error")
        return float(res["score"]), float(res.get("confidence") or 0.0), "ok"

    def systemone_multi_choice(
        self,
        state: str,
        questions: dict[str, tuple[str, dict[str, str]]],
        *,
        timeout_s: float = 15.0,
    ) -> dict[str, tuple[str | None, float, str]]:
        """Batch zero-VRAM choice classification via single Ignis POST /v1/systemone call."""
        q_payload = {
            name: {
                "type": "choice",
                "instructions": instr,
                "criteria": crit,
            }
            for name, (instr, crit) in questions.items()
        }
        answers = self.systemone_decide(state=state, questions=q_payload, timeout_s=timeout_s)
        out: dict[str, tuple[str | None, float, str]] = {}
        for name in questions:
            ans = answers.get(name) or {}
            if ans.get("type") == "error":
                out[name] = (None, 0.0, str(ans.get("code") or "systemone_error"))
                continue
            choice = ans.get("choice")
            probs = ans.get("probabilities") or {}
            conf = ans.get("confidence")
            if conf is None and isinstance(probs, dict) and probs:
                conf = max(float(v) for v in probs.values())
            out[name] = (str(choice) if choice is not None else None), float(conf or 0.0), "ok"
        return out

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
        res = self.systemone_multi_choice(
            state=state,
            questions={"route": (instructions, criteria)},
            timeout_s=timeout_s,
        )
        return res["route"]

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
        cot_breaker: CoTCircuitBreaker | None = None,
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
                res = self._stream_once(
                    url,
                    req,
                    headers,
                    on_progress=on_progress,
                    cot_breaker=cot_breaker,
                )
                if res.cot_breaker_reason and caps.kind == "ignis":
                    # Give Ignis ~180ms to release the aborted decode lane before follow-up synthesis.
                    time.sleep(0.18)
                return res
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
        cot_breaker: CoTCircuitBreaker | None = None,
    ) -> ChatTurnResult:
        t0 = time.perf_counter()
        first_token_t: float | None = None
        norm = ReasoningNormalizer()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        calls_by_idx: dict[int, list[Any]] = {}
        finish_reason: str | None = None
        cot_breaker_reason: str | None = None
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
                    if cot_breaker is not None and not content_parts and not calls_by_idx:
                        tripped = cot_breaker.feed(r_txt)
                        if tripped is not None:
                            cot_breaker_reason = tripped
                            finish_reason = f"cot_breaker:{tripped}"
                            break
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

        content_full = "".join(content_parts)
        reasoning_full = "".join(reasoning_parts)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        if cot_breaker_reason is not None and completion_tokens == 0 and reasoning_full:
            reasoning_tokens = max(1, int(len(reasoning_full) / 2.7))
            completion_tokens = reasoning_tokens + int(len(content_full) / 2.7)
        uncached_prompt = max(0, prompt_tokens - cached_tokens)
        decode_tok_s = float(timings.get("predicted_per_second") or 0.0)
        if decode_tok_s <= 0.0 and completion_tokens > 1:
            decode_tok_s = completion_tokens / decode_s
        prefill_tok_s = float(timings.get("prompt_per_second") or 0.0)
        if prefill_tok_s <= 0.0 and uncached_prompt > 0:
            prefill_tok_s = uncached_prompt / max(1e-3, ttft_s)

        return ChatTurnResult(
            content=content_full,
            reasoning_content=reasoning_full,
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
            cot_breaker_reason=cot_breaker_reason,
            usage=usage,
            timings=timings,
        )
