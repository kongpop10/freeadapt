"""Mixture-of-Harnesses overlay loader, 0-VRAM ingress router, and deterministic hooks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from freeadapt.engine import LocalEngineClient
from freeadapt.sandbox import BwrapBashSandbox, ExecResult

MAX_OVERLAY_CHARS = 4_800  # ~1,200 tokens hard ceiling per 2607.08938v1 + Freehand balance.
VALID_COMPUTE_TIERS = ("direct", "tool", "deep")
DEEP_OVERLAYS = frozenset({"general_reason", "science_verify", "chemistry_verify", "ideate_novel"})

DIFFICULTY_CRITERIA: list[str] = [
    "1: trivial single-fact lookup or one-step arithmetic",
    "2: standard multi-step calculation, script, or routine bugfix",
    "3: hard problem needing symbolic, algorithmic, or invariant verification",
    "4: olympiad/research-grade problem needing orthogonal multi-angle reasoning or novel synthesis",
]


@dataclass(slots=True)
class RouteDecision:
    overlay: Overlay
    compute_tier: str
    route_reason: str
    difficulty_score: float | None = None

TIER_CRITERIA: dict[str, str] = {
    "direct": (
        "Simple single-fact trivia, definition, port/status code lookup, or one-step question "
        "requiring NO tools, NO workspace files, NO multi-step derivation, and NO image inspection."
    ),
    "tool": (
        "Coding, debugging, file/log inspection, CSV audit, image inspection, exact math/calculation, "
        "or strict line/word/JSON format generation solved with bash/tools."
    ),
    "deep": (
        "Hard graduate-level physics/chemistry/biology reasoning, complex conceptual multiple-choice "
        "problems, or open-ended research/architecture brainstorming needing multi-angle exploration."
    ),
}

_MCQ_OPTION_RE = re.compile(r"(?:^|\n)\s*A[\)\.]\s+.+\n\s*B[\)\.]\s+.+\n\s*C[\)\.]\s+.+\n\s*D[\)\.]\s+", re.DOTALL)
_WORKSPACE_HINT_RE = re.compile(r"(/workspace\b|\.(?:py|csv|json|png|jpg|log|txt|md)\b|\bimage\b|\bfile\b)", re.I)
_DIRECT_CONF_THRESHOLD = 0.85


@dataclass(slots=True)
class Overlay:
    name: str
    description: str
    overlay_text: str = ""
    bin_dir: Path | None = None
    verifier_path: Path | None = None
    keywords: list[str] = field(default_factory=list)
    tool_manifest: list[str] = field(default_factory=list)
    source_dir: Path | None = None

    def render_prompt_delta(self) -> str:
        parts: list[str] = []
        if self.overlay_text:
            parts.append(self.overlay_text.strip()[:MAX_OVERLAY_CHARS])
        if self.tool_manifest:
            lines = "\n".join(f"- {line}" for line in self.tool_manifest)
            parts.append(f"Overlay CLI tools on PATH:\n{lines}")
        return "\n\n".join(parts)


OPEN_OVERLAY = Overlay(
    name="open",
    description="Open-ended or novel task best solved by Pure Freehand with zero preset overlay.",
)


def _load_overlay_dir(d: Path) -> Overlay | None:
    if not d.is_dir():
        return None
    meta_file = d / "overlay.json"
    meta: dict[str, Any] = {}
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))

    md_file = d / "overlay.md"
    overlay_text = md_file.read_text(encoding="utf-8") if md_file.is_file() else ""
    bin_dir = d / "bin" if (d / "bin").is_dir() else None
    verifier = d / "verifier.py" if (d / "verifier.py").is_file() else None

    manifest: list[str] = list(meta.get("tools") or [])
    if not manifest and bin_dir:
        for script in sorted(bin_dir.iterdir()):
            if script.is_file() and not script.name.startswith("."):
                manifest.append(script.name)

    return Overlay(
        name=str(meta.get("name") or d.name),
        description=str(meta.get("description") or f"Task cluster overlay: {d.name}"),
        overlay_text=overlay_text,
        bin_dir=bin_dir,
        verifier_path=verifier,
        keywords=[str(k).lower() for k in (meta.get("keywords") or [])],
        tool_manifest=manifest,
        source_dir=d,
    )


def discover_overlays(harnesses_dir: Path, model_id: str) -> dict[str, Overlay]:
    """Load overlays from harnesses/_default/ overridden by harnesses/<model_id>/."""
    found: dict[str, Overlay] = {"open": OPEN_OVERLAY}
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_")
    for root in (harnesses_dir / "_default", harnesses_dir / safe_model):
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            ov = _load_overlay_dir(child)
            if ov:
                found[ov.name] = ov
    return found


def load_overlay(harnesses_dir: Path, model_id: str, name: str) -> Overlay:
    overlays = discover_overlays(harnesses_dir, model_id)
    if name not in overlays:
        raise KeyError(f"Unknown overlay {name!r}; available: {sorted(overlays)}")
    return overlays[name]


class IngressRouter:
    """0-VRAM 2D task-cluster + compute-tier router (Ignis /v1/systemone primary, rules fallback)."""

    def __init__(self, harnesses_dir: Path, *, min_confidence: float = 0.65) -> None:
        self.harnesses_dir = harnesses_dir
        self.min_confidence = min_confidence

    @staticmethod
    def _direct_allowed(task: str, overlay_name: str) -> bool:
        if overlay_name != "open":
            return False
        if len(task) > 300:
            return False
        if _WORKSPACE_HINT_RE.search(task) or _MCQ_OPTION_RE.search(task):
            return False
        return True

    @staticmethod
    def _rule_tier(task: str, overlay_name: str) -> str:
        if overlay_name in DEEP_OVERLAYS:
            return "deep"
        if _MCQ_OPTION_RE.search(task):
            return "deep"
        return "tool"

    def route_with_budget(
        self,
        task: str,
        client: LocalEngineClient,
        *,
        forced_overlay: str | None = None,
        forced_tier: str | None = None,
    ) -> RouteDecision:
        """Route a task to (overlay, compute_tier, difficulty_score, route_reason) in one 0-decode call."""
        caps = client.discover()
        overlays = discover_overlays(self.harnesses_dir, caps.model_id)

        if forced_tier is not None and forced_tier not in VALID_COMPUTE_TIERS:
            raise ValueError(f"Unknown compute tier {forced_tier!r}; valid: {VALID_COMPUTE_TIERS}")

        if forced_overlay:
            if forced_overlay not in overlays:
                raise KeyError(f"Requested overlay {forced_overlay!r} not found in {sorted(overlays)}")
            ov = overlays[forced_overlay]
            tier = forced_tier or self._rule_tier(task, ov.name)
            diff_score: float | None = None
            diff_tag = ""
            if caps.supports_systemone and hasattr(client, "decide_score") and tier == "deep":
                s_val, _s_conf, s_reason = client.decide_score(
                    state=task[:2000],
                    instructions="Rate the reasoning difficulty of this problem.",
                    criteria=DIFFICULTY_CRITERIA,
                )
                if s_val is not None:
                    diff_score = s_val
                    diff_tag = f"|diff:{s_val:.2f}"
                elif s_reason != "unsupported":
                    diff_tag = f"|diff_err:{s_reason}"
            return RouteDecision(
                overlay=ov,
                compute_tier=tier,
                route_reason=f"forced:{forced_overlay}|tier:{tier}{diff_tag}",
                difficulty_score=diff_score,
            )

        if len(overlays) <= 1:
            tier = forced_tier or "tool"
            return RouteDecision(
                overlay=OPEN_OVERLAY,
                compute_tier=tier,
                route_reason=f"only_open|tier:{tier}",
                difficulty_score=None,
            )

        # Primary 0-VRAM 2D+difficulty router on Ignis via a single batched POST /v1/systemone call.
        if caps.supports_systemone:
            criteria = {name: ov.description for name, ov in overlays.items()}
            diff_score = None
            if hasattr(client, "systemone_decide"):
                q_spec: dict[str, dict[str, Any]] = {
                    "route": {
                        "type": "choice",
                        "instructions": (
                            "Choose the single best harness overlay for this task. "
                            "Choose 'open' if the task is general or does not clearly match a specialized cluster."
                        ),
                        "criteria": criteria,
                    },
                    "difficulty": {
                        "type": "score",
                        "instructions": "Rate the reasoning difficulty of this problem.",
                        "criteria": DIFFICULTY_CRITERIA,
                    },
                }
                if forced_tier is None:
                    q_spec["tier"] = {
                        "type": "choice",
                        "instructions": (
                            "Choose the compute tier for this task. "
                            "Only choose 'direct' for trivial single-fact lookups needing zero reasoning or tools."
                        ),
                        "criteria": TIER_CRITERIA,
                    }
                raw = client.systemone_decide(state=task[:2000], questions=q_spec)

                def _parse_choice(ans: dict[str, Any]) -> tuple[str | None, float, str]:
                    if ans.get("type") == "error":
                        return None, 0.0, str(ans.get("code") or "systemone_error")
                    ch = ans.get("choice")
                    probs = ans.get("probabilities") or {}
                    cf = ans.get("confidence")
                    if cf is None and isinstance(probs, dict) and probs:
                        cf = max(float(v) for v in probs.values())
                    return (str(ch) if ch is not None else None), float(cf or 0.0), "ok"

                choice, conf, reason = _parse_choice(raw.get("route") or {})
                t_choice, t_conf, t_reason = (
                    _parse_choice(raw.get("tier") or {}) if "tier" in raw else (None, 0.0, "forced")
                )
                d_ans = raw.get("difficulty") or {}
                if d_ans.get("type") != "error" and d_ans.get("score") is not None:
                    diff_score = float(d_ans["score"])
            else:
                questions: dict[str, tuple[str, dict[str, str]]] = {
                    "route": (
                        "Choose the single best harness overlay for this task. "
                        "Choose 'open' if the task is general or does not clearly match a specialized cluster.",
                        criteria,
                    )
                }
                if forced_tier is None:
                    questions["tier"] = (
                        "Choose the compute tier for this task. "
                        "Only choose 'direct' for trivial single-fact lookups needing zero reasoning or tools.",
                        TIER_CRITERIA,
                    )
                results = client.systemone_multi_choice(state=task[:2000], questions=questions)
                choice, conf, reason = results["route"]
                t_choice, t_conf, t_reason = results.get("tier", (None, 0.0, "forced"))

            if choice in overlays and conf >= self.min_confidence:
                ov = overlays[choice]
                ov_reason = f"systemone:{choice}({conf:.2f})"
            elif choice in DEEP_OVERLAYS and choice in overlays and conf >= 0.45 and _MCQ_OPTION_RE.search(task):
                ov = overlays[choice]
                ov_reason = f"systemone_mcq:{choice}({conf:.2f})"
            else:
                ov, fb_reason = self._rule_route(task, overlays)
                if _MCQ_OPTION_RE.search(task) and ov.name not in DEEP_OVERLAYS and "science_verify" in overlays:
                    ov = overlays["science_verify"]
                    fb_reason = f"{fb_reason}->mcq_science_verify"
                ov_reason = f"systemone_fallback({reason},{choice},{conf:.2f})->{fb_reason}"

            if forced_tier is not None:
                tier = forced_tier
                tier_reason = f"forced_tier:{tier}"
            else:
                if ov.name in DEEP_OVERLAYS:
                    tier = "deep"
                    tier_reason = f"overlay_deep({t_choice},{t_conf:.2f})"
                elif (
                    t_choice == "direct"
                    and t_conf >= _DIRECT_CONF_THRESHOLD
                    and self._direct_allowed(task, ov.name)
                    and (diff_score is None or diff_score < 1.0)
                ):
                    tier = "direct"
                    tier_reason = f"systemone_tier:direct({t_conf:.2f})"
                elif t_choice == "deep" and t_conf >= self.min_confidence and ov.name == "open":
                    tier = "deep"
                    tier_reason = f"systemone_tier:deep({t_conf:.2f})"
                elif (
                    ov.name == "open"
                    and diff_score is not None
                    and diff_score >= 2.2
                    and not _WORKSPACE_HINT_RE.search(task)
                ):
                    tier = "deep"
                    tier_reason = f"difficulty_deep({diff_score:.2f})"
                elif t_choice in VALID_COMPUTE_TIERS and t_conf >= self.min_confidence and t_choice != "direct":
                    tier = t_choice
                    tier_reason = f"systemone_tier:{tier}({t_conf:.2f})"
                else:
                    tier = self._rule_tier(task, ov.name)
                    tier_reason = f"tier_rule:{tier}({t_reason},{t_choice},{t_conf:.2f})"
            diff_tag = f"|diff:{diff_score:.2f}" if diff_score is not None else ""
            return RouteDecision(
                overlay=ov,
                compute_tier=tier,
                route_reason=f"{ov_reason}|{tier_reason}{diff_tag}",
                difficulty_score=diff_score,
            )

        # Secondary 0-VRAM semantic router on Basalt via native response_format json_schema.
        if caps.supports_response_format:
            criteria = {name: ov.description for name, ov in overlays.items()}
            choice, conf, reason = client.structured_choice(
                state=task[:2000],
                instructions=(
                    "Choose the single best harness overlay for this task. "
                    "Choose 'open' if the task is general or does not clearly match a specialized cluster."
                ),
                criteria=criteria,
            )
            if choice in overlays and conf >= self.min_confidence:
                ov = overlays[choice]
                ov_reason = f"json_schema:{choice}"
            else:
                ov, fb_reason = self._rule_route(task, overlays)
                ov_reason = f"json_schema_fallback({reason},{choice})->{fb_reason}"
            tier = forced_tier or self._rule_tier(task, ov.name)
            return RouteDecision(
                overlay=ov,
                compute_tier=tier,
                route_reason=f"{ov_reason}|tier:{tier}",
                difficulty_score=None,
            )

        ov, ov_reason = self._rule_route(task, overlays)
        tier = forced_tier or self._rule_tier(task, ov.name)
        return RouteDecision(
            overlay=ov,
            compute_tier=tier,
            route_reason=f"{ov_reason}|tier:{tier}",
            difficulty_score=None,
        )

    def route_2d(
        self,
        task: str,
        client: LocalEngineClient,
        *,
        forced_overlay: str | None = None,
        forced_tier: str | None = None,
    ) -> tuple[Overlay, str, str]:
        """Route a task to (overlay, compute_tier, route_reason) in a single 0-VRAM call."""
        dec = self.route_with_budget(
            task,
            client,
            forced_overlay=forced_overlay,
            forced_tier=forced_tier,
        )
        return dec.overlay, dec.compute_tier, dec.route_reason

    def route(
        self,
        task: str,
        client: LocalEngineClient,
        *,
        forced_overlay: str | None = None,
    ) -> tuple[Overlay, str]:
        ov, _tier, reason = self.route_2d(task, client, forced_overlay=forced_overlay, forced_tier="tool")
        return ov, reason.split("|", 1)[0]

    @staticmethod
    def _rule_route(task: str, overlays: dict[str, Overlay]) -> tuple[Overlay, str]:
        low = task.lower()
        # Break equal-hit ties by domain specificity instead of alphabetical directory order
        # (prevents generic constraint_verify/csv_audit from hijacking proxy_guard/ideate_novel).
        tiebreak = {
            "proxy_guard": 4,
            "ideate_novel": 3,
            "chemistry_verify": 2,
            "science_verify": 1,
        }
        best_name = "open"
        best_key = (0, -1)
        for name, ov in overlays.items():
            if name == "open" or not ov.keywords:
                continue
            hits = sum(1 for kw in ov.keywords if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", low))
            if hits <= 0:
                continue
            key = (hits, tiebreak.get(name, 0))
            if key > best_key:
                best_key = key
                best_name = name
        return overlays[best_name], f"rules:{best_name}({best_key[0]})"


class HookEngine:
    """Deterministic anti-loop guard and on-stop verifier gate (no LLM reminders)."""

    def __init__(
        self,
        overlay: Overlay,
        *,
        loop_repeat_threshold: int = 3,
        max_verifier_repairs: int = 2,
    ) -> None:
        self.overlay = overlay
        self.loop_repeat_threshold = loop_repeat_threshold
        self.max_verifier_repairs = max_verifier_repairs
        self._recent_calls: list[tuple[str, int]] = []
        self.repair_cycles = 0

    @staticmethod
    def _normalize_cmd(command: str) -> str:
        return " ".join(command.split())

    def check_post_command(self, command: str, exit_code: int) -> str | None:
        """Detect identical command+exit_code repetition and return a 1-line factual signal."""
        sig = (self._normalize_cmd(command), int(exit_code))
        self._recent_calls.append(sig)
        k = self.loop_repeat_threshold
        if len(self._recent_calls) >= k and len(set(self._recent_calls[-k:])) == 1:
            return (
                f"[harness] loop_detected: identical command repeated {k}x with exit {exit_code}. "
                "Inspect inputs or switch strategy."
            )
        return None

    def run_on_stop_verifier(
        self,
        sandbox: BwrapBashSandbox,
        *,
        turn: int,
        candidate_answer: str = "",
        task: str = "",
    ) -> tuple[bool, str]:
        """Run overlay's deterministic verifier.py in sandbox before allowing task completion.

        Stages /freehand/candidate_answer.txt and /freehand/task.txt so verifiers can inspect
        both /workspace files and the candidate final reply. Returns (allow_stop, feedback_message).
        """
        if not self.overlay.verifier_path or not self.overlay.verifier_path.is_file():
            return True, ""
        if self.repair_cycles >= self.max_verifier_repairs:
            return True, f"[harness] verifier repair cap ({self.max_verifier_repairs}) reached"

        # Stage candidate reply, task prompt, and verifier inside session_dir (/freehand inside bwrap).
        (sandbox.session_dir / "candidate_answer.txt").write_text(candidate_answer, encoding="utf-8")
        (sandbox.session_dir / "task.txt").write_text(task, encoding="utf-8")
        staged = sandbox.session_dir / "verifier.py"
        staged.write_text(self.overlay.verifier_path.read_text(encoding="utf-8"), encoding="utf-8")
        cmd = "python3 /freehand/verifier.py" if sandbox.use_bwrap else f"python3 {staged}"
        res: ExecResult = sandbox.run_bash(cmd, timeout_s=60, turn=turn)
        if res.exit_code == 0 and not res.timed_out:
            return True, "verifier_pass"

        self.repair_cycles += 1
        detail = (res.stderr or res.stdout or f"exit {res.exit_code}").strip()
        # Keep shortest decisive lines so verifier feedback stays lean.
        lines = [ln for ln in detail.splitlines() if ln.strip()]
        snippet = "\n".join(lines[-8:])[:600]
        feedback = (
            f"[harness] verifier_failed (exit {res.exit_code}, repair {self.repair_cycles}/{self.max_verifier_repairs}):\n"
            f"{snippet}\nFix the failure and re-verify before replying."
        )
        return False, feedback
