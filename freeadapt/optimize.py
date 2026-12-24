"""Offline GEPA Pareto overlay optimizer with Subtract-Before-Add pruning.

Implements Phase 3 of FreeAdapt (arXiv:2607.08938v1 + arXiv:2612.02442v2):
evolves per-model overlays under harnesses/<model_id>/<cluster>/ from raw
trajectory.json traces using a Pareto frontier and strict token ceilings.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from freeadapt.engine import LocalEngineClient
from freeadapt.overlays import MAX_OVERLAY_CHARS, discover_overlays
from freeadapt.runner import DEFAULT_HARNESSES_DIR, FreeAdaptRunner, RunConfig


@dataclass
class EvalTask:
    """One deterministic task for offline overlay optimization."""

    task_id: str
    prompt: str
    setup: Callable[[Path], dict[str, Any]]
    verify: Callable[[Path, str, dict[str, Any]], tuple[bool, str]]
    max_turns: int = 8


@dataclass
class TaskEvalResult:
    task_id: str
    passed: bool
    detail: str
    elapsed_s: float
    turns: int
    prompt_tokens: int
    completion_tokens: int
    verifier_repairs: int
    digest: str


@dataclass
class Candidate:
    cand_id: str
    parent_id: str | None
    mode: str
    diagnosis: str
    overlay_dir: Path
    overlay_chars: int
    train_results: list[TaskEvalResult] = field(default_factory=list)
    val_results: list[TaskEvalResult] = field(default_factory=list)

    @property
    def train_pass_rate(self) -> float:
        return (
            sum(1 for r in self.train_results if r.passed) / len(self.train_results)
            if self.train_results
            else 0.0
        )

    @property
    def val_pass_rate(self) -> float:
        if not self.val_results:
            return self.train_pass_rate
        return sum(1 for r in self.val_results if r.passed) / len(self.val_results)

    @property
    def val_mean_s(self) -> float:
        rs = self.val_results or self.train_results
        return sum(r.elapsed_s for r in rs) / len(rs) if rs else 0.0

    @property
    def val_mean_prompt_tokens(self) -> float:
        rs = self.val_results or self.train_results
        return sum(r.prompt_tokens for r in rs) / len(rs) if rs else 0.0

    def score_tuple(self) -> tuple[float, float, float, int]:
        """Higher is better: pass_rate first, then faster wall time, fewer tokens, shorter overlay."""
        return (
            round(self.val_pass_rate, 6),
            -round(self.val_mean_s, 3),
            -round(self.val_mean_prompt_tokens, 1),
            -self.overlay_chars,
        )


def _dominates(a: Candidate, b: Candidate) -> bool:
    """True if candidate a strictly dominates b on (val_pass_rate↑, val_mean_s↓, val_mean_prompt_tokens↓)."""
    better_or_eq = (
        a.val_pass_rate >= b.val_pass_rate
        and a.val_mean_s <= b.val_mean_s
        and a.val_mean_prompt_tokens <= b.val_mean_prompt_tokens
    )
    strictly_better = (
        a.val_pass_rate > b.val_pass_rate
        or a.val_mean_s < b.val_mean_s
        or a.val_mean_prompt_tokens < b.val_mean_prompt_tokens
    )
    return better_or_eq and strictly_better


class ParetoPool:
    """GEPA Pareto archive retaining non-dominated candidates plus per-task winners."""

    def __init__(self) -> None:
        self.all_candidates: list[Candidate] = []
        self.frontier: list[Candidate] = []

    def add(self, cand: Candidate) -> bool:
        """Add candidate to pool and recompute Pareto + per-task frontier. Returns True if kept on frontier."""
        self.all_candidates.append(cand)
        self._recompute_frontier()
        return any(c.cand_id == cand.cand_id for c in self.frontier)

    def _recompute_frontier(self) -> None:
        # Exclude 0%-pass candidates once any candidate passes at least one task ("failing fast" is not Pareto-useful).
        any_passing = any(c.val_pass_rate > 0.0 for c in self.all_candidates)
        eligible = [c for c in self.all_candidates if c.val_pass_rate > 0.0] if any_passing else list(self.all_candidates)

        # 1. Global non-dominated set.
        kept: dict[str, Candidate] = {}
        for c in eligible:
            if not any(_dominates(other, c) for other in eligible if other.cand_id != c.cand_id):
                kept[c.cand_id] = c

        # 2. GEPA per-task coverage: retain fastest passing candidate for each val/train task.
        by_task: dict[str, list[tuple[Candidate, TaskEvalResult]]] = {}
        for c in eligible:
            for r in (c.val_results or c.train_results):
                by_task.setdefault(r.task_id, []).append((c, r))
        for items in by_task.values():
            passing = [(c, r) for c, r in items if r.passed]
            if passing:
                winner = min(passing, key=lambda cr: (cr[1].elapsed_s, cr[0].overlay_chars))[0]
                kept[winner.cand_id] = winner

        self.frontier = sorted(kept.values(), key=lambda c: c.score_tuple(), reverse=True)

    def best(self) -> Candidate:
        if not self.frontier:
            raise RuntimeError("ParetoPool is empty")
        return self.frontier[0]

    def select_parent(self, step: int) -> Candidate:
        """Select parent round-robin across top Pareto frontier candidates (sorted best-first)."""
        if not self.frontier:
            raise RuntimeError("ParetoPool is empty")
        return self.frontier[step % len(self.frontier)]


def summarize_trajectory(traj_path: Path, passed: bool, detail: str, max_chars: int = 1600) -> str:
    """Compress raw trajectory.json into a focused failure/latency digest for the meta-agent."""
    try:
        data = json.loads(traj_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return f"status={'PASS' if passed else 'FAIL'} detail={detail} (trajectory unreadable)"

    turns = data.get("turn_metrics") or []
    msgs = data.get("messages") or []
    r_map = data.get("reasoning_by_turn") or {}

    lines = [
        f"status={'PASS' if passed else 'FAIL'} | detail={detail} | turns={len(turns)} "
        f"| elapsed={data.get('elapsed_s')}s | in={data.get('total_prompt_tokens')} "
        f"| out={data.get('total_completion_tokens')} | repairs={data.get('verifier_repairs', 0)}"
    ]
    for m in msgs:
        role = m.get("role")
        if role == "system":
            continue
        if role == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                cmds = []
                for tc in tcs:
                    raw_args = (tc.get("function") or {}).get("arguments") or ""
                    cmds.append(raw_args[:140])
                lines.append(f"  asst_calls: {'; '.join(cmds)}")
            elif m.get("content"):
                lines.append(f"  asst_reply: {str(m['content'])[:220]}")
        elif role == "tool":
            txt = str(m.get("content") or "")
            first_lines = " | ".join(ln.strip() for ln in txt.splitlines()[:3] if ln.strip())
            lines.append(f"  tool_out: {first_lines[:220]}")
        elif role == "user" and "[harness]" in str(m.get("content") or ""):
            lines.append(f"  hook: {str(m['content'])[:220]}")

    if not passed and r_map:
        last_key = sorted(r_map.keys(), key=lambda x: int(x) if x.isdigit() else 0)[-1]
        lines.append(f"  last_reasoning_excerpt: {str(r_map[last_key])[-220:]}")

    out = "\n".join(lines)
    return out[:max_chars]


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    m = re.search(r"```json\s*\n(.*?)```", text, re.S)
    candidates = [m.group(1).strip()] if m else []
    candidates.append(text)
    for raw in candidates:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(raw[start : end + 1])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    return None


class MetaReflector:
    """Proposes surgical Subtract-Before-Add overlay mutations from trajectory digests."""

    def __init__(
        self,
        *,
        local_client: LocalEngineClient | None = None,
        meta_url: str | None = None,
        meta_api_key: str | None = None,
        meta_model: str | None = None,
    ) -> None:
        self.local_client = local_client
        self.meta_url = meta_url.rstrip("/") if meta_url else None
        self.meta_api_key = meta_api_key
        self.meta_model = meta_model

    def propose_mutation(
        self,
        *,
        cluster: str,
        parent: Candidate,
        mode: str,
    ) -> dict[str, Any] | None:
        overlay_md_path = parent.overlay_dir / "overlay.md"
        verifier_path = parent.overlay_dir / "verifier.py"
        current_md = overlay_md_path.read_text(encoding="utf-8") if overlay_md_path.is_file() else ""
        current_verifier = verifier_path.read_text(encoding="utf-8") if verifier_path.is_file() else ""

        digests = "\n\n".join(f"[{r.task_id}]\n{r.digest}" for r in parent.train_results)
        mode_rule = (
            "MODE=SUBTRACT: All training tasks already pass or overlay is verbose. "
            "Delete or shorten redundant lines in overlay_md to reduce prompt tokens and overthinking "
            "while keeping 100% pass rate."
            if mode == "subtract"
            else "MODE=REFINE: Fix concrete failure(s) or slowness shown in the trajectories. "
            "Follow Subtract-Before-Add: delete unhelpful instructions before adding new ones. "
            "Keep overlay_md concise (<= 2000 chars, hard cap 4800). "
            "You may also update verifier_py (reads /workspace and /freehand/candidate_answer.txt and /freehand/task.txt; "
            "exits 0 on pass, non-zero with concise stderr on fail)."
        )

        prompt = (
            f"You are a GEPA harness meta-optimizer improving overlay '{cluster}' for a local 27B-30B agent.\n"
            f"{mode_rule}\n\n"
            f"Current overlay.md ({len(current_md)} chars):\n```markdown\n{current_md}\n```\n\n"
            f"Current verifier.py:\n```python\n{current_verifier}\n```\n\n"
            f"Recent train trajectories:\n{digests}\n\n"
            "Return ONLY a JSON object with exact keys:\n"
            '{"diagnosis": "one sentence root cause", "overlay_md": "new overlay.md text", '
            '"verifier_py": "new python code or null to keep unchanged"}'
        )

        raw_reply = self._complete(prompt)
        parsed = _extract_json_dict(raw_reply)
        if not parsed or not isinstance(parsed.get("overlay_md"), str):
            return None
        return parsed

    def _complete(self, prompt: str) -> str:
        if self.meta_url:
            headers = {"Content-Type": "application/json"}
            if self.meta_api_key:
                headers["Authorization"] = f"Bearer {self.meta_api_key}"
            body: dict[str, Any] = {
                "model": self.meta_model or "gpt-4o-mini",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.4,
            }
            with httpx.Client(timeout=120.0) as client:
                r = client.post(f"{self.meta_url}/chat/completions", json=body, headers=headers)
                r.raise_for_status()
                return str(r.json()["choices"][0]["message"]["content"] or "")

        if self.local_client is None:
            raise RuntimeError("MetaReflector requires either local_client or meta_url")
        caps = self.local_client.discover()
        res = self.local_client.stream_chat(
            {"messages": [{"role": "user", "content": prompt}]},
            session_id=f"gepa-meta-{int(time.time())}",
            pinned_effort="low" if caps.supports_reasoning_effort else None,
        )
        return res.content


def _materialize_candidate(
    base_dir: Path,
    dest_dir: Path,
    *,
    cluster: str,
    overlay_md: str,
    verifier_py: str | None = None,
    description: str = "",
    keywords: list[str] | None = None,
) -> Path:
    """Create a validated overlay directory enforcing MAX_OVERLAY_CHARS and valid Python AST."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    if base_dir.is_dir():
        shutil.copytree(base_dir, dest_dir)
    else:
        dest_dir.mkdir(parents=True, exist_ok=True)

    meta_file = dest_dir / "overlay.json"
    if not meta_file.is_file():
        meta = {
            "name": cluster,
            "description": description or f"Model-adapted overlay for {cluster}",
            "keywords": keywords or [cluster],
        }
        meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    cleaned_md = overlay_md.strip()[:MAX_OVERLAY_CHARS]
    (dest_dir / "overlay.md").write_text(cleaned_md + ("\n" if cleaned_md else ""), encoding="utf-8")

    if verifier_py is not None:
        code = verifier_py.strip()
        if code:
            ast.parse(code)  # Raises SyntaxError if meta-agent produced invalid Python.
            (dest_dir / "verifier.py").write_text(code + "\n", encoding="utf-8")

    return dest_dir


def _safe_model_dir(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_")


class GEPAOptimizer:
    """Offline Pareto evolutionary optimizer for FreeAdapt per-model overlays."""

    def __init__(
        self,
        *,
        cluster: str,
        train_tasks: list[EvalTask],
        val_tasks: list[EvalTask] | None = None,
        harnesses_dir: Path = DEFAULT_HARNESSES_DIR,
        base_url: str = "http://127.0.0.1:8080",
        effort: str = "low",
        use_bwrap: bool = True,
        client: LocalEngineClient | None = None,
        reflector: MetaReflector | None = None,
        work_dir: Path | None = None,
    ) -> None:
        self.cluster = cluster
        self.train_tasks = train_tasks
        self.val_tasks = val_tasks if val_tasks is not None else []
        self.harnesses_dir = harnesses_dir.resolve()
        self.base_url = base_url
        self.effort = effort
        self.use_bwrap = use_bwrap
        self._owns_client = client is None
        self.client = client or LocalEngineClient(base_url)
        self.reflector = reflector or MetaReflector(local_client=self.client)
        self.work_dir = (
            work_dir.resolve()
            if work_dir
            else Path(tempfile.mkdtemp(prefix=f"freeadapt_gepa_{cluster}_"))
        )
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def _eval_overlay(self, overlay_dir: Path, tasks: list[EvalTask], *, tag: str) -> list[TaskEvalResult]:
        # Build a temporary harnesses root containing only our candidate overlay under _default/<cluster>.
        eval_hdir = self.work_dir / f"hdir_{tag}"
        target = eval_hdir / "_default" / self.cluster
        if eval_hdir.exists():
            shutil.rmtree(eval_hdir)
        shutil.copytree(overlay_dir, target)

        caps = self.client.discover()
        sample_kw: dict[str, Any] = {}
        if caps.kind == "basalt" and "muse" in caps.model_id.lower():
            sample_kw = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}

        results: list[TaskEvalResult] = []
        for task in tasks:
            run_root = self.work_dir / f"eval_{tag}_{task.task_id}"
            ws = run_root / "ws"
            sess = run_root / "sess"
            ws.mkdir(parents=True, exist_ok=True)
            meta = task.setup(ws)
            cfg = RunConfig(
                base_url=self.base_url,
                workspace_dir=ws,
                session_dir=sess,
                harnesses_dir=eval_hdir,
                forced_overlay=self.cluster,
                max_turns=task.max_turns,
                use_bwrap=self.use_bwrap,
                pinned_effort=self.effort,
                temperature=sample_kw.get("temperature"),
                top_p=sample_kw.get("top_p"),
                top_k=sample_kw.get("top_k"),
            )
            t0 = time.perf_counter()
            res = FreeAdaptRunner(cfg, client=self.client).run(task.prompt)
            elapsed = time.perf_counter() - t0
            passed, detail = task.verify(ws, res.final_answer, meta)
            digest = summarize_trajectory(res.trajectory_path, passed, detail)
            results.append(
                TaskEvalResult(
                    task_id=task.task_id,
                    passed=passed,
                    detail=detail,
                    elapsed_s=round(elapsed, 2),
                    turns=res.turns,
                    prompt_tokens=res.total_prompt_tokens,
                    completion_tokens=res.total_completion_tokens,
                    verifier_repairs=res.verifier_repairs,
                    digest=digest,
                )
            )
        return results

    def optimize(self, *, generations: int = 2, promote: bool = False) -> dict[str, Any]:
        """Run GEPA Pareto optimization and optionally promote winner to harnesses/<model_id>/<cluster>/."""
        try:
            caps = self.client.discover(force=True)
            existing = discover_overlays(self.harnesses_dir, caps.model_id)
            seed_source = (
                existing[self.cluster].source_dir
                if self.cluster in existing and existing[self.cluster].source_dir
                else self.work_dir / "empty_seed"
            )

            seed_dir = _materialize_candidate(
                seed_source,
                self.work_dir / "cand_00",
                cluster=self.cluster,
                overlay_md=(
                    (seed_source / "overlay.md").read_text(encoding="utf-8")
                    if (seed_source / "overlay.md").is_file()
                    else ""
                ),
            )
            seed_md_len = len((seed_dir / "overlay.md").read_text(encoding="utf-8"))
            seed = Candidate(
                cand_id="cand_00",
                parent_id=None,
                mode="seed",
                diagnosis="initial baseline overlay",
                overlay_dir=seed_dir,
                overlay_chars=seed_md_len,
            )
            seed.train_results = self._eval_overlay(seed_dir, self.train_tasks, tag="cand_00_train")
            if self.val_tasks:
                seed.val_results = self._eval_overlay(seed_dir, self.val_tasks, tag="cand_00_val")

            pool = ParetoPool()
            pool.add(seed)
            print(
                f"[gepa] seed cand_00 | train={seed.train_pass_rate:.0%} val={seed.val_pass_rate:.0%} "
                f"mean_s={seed.val_mean_s:.1f}s chars={seed.overlay_chars}",
                flush=True,
            )

            for gen in range(1, generations + 1):
                parent = pool.select_parent(gen - 1)
                # Subtract-Before-Add: when train already passes 100%, run a subtraction/pruning pass!
                mode = "subtract" if (parent.train_pass_rate >= 1.0 and parent.overlay_chars > 80) else "refine"
                proposal = self.reflector.propose_mutation(cluster=self.cluster, parent=parent, mode=mode)
                if not proposal:
                    print(f"[gepa] gen {gen}: meta-reflector returned no valid mutation, skipping", flush=True)
                    continue

                cand_id = f"cand_{gen:02d}"
                try:
                    cand_dir = _materialize_candidate(
                        parent.overlay_dir,
                        self.work_dir / cand_id,
                        cluster=self.cluster,
                        overlay_md=str(proposal["overlay_md"]),
                        verifier_py=proposal.get("verifier_py")
                        if isinstance(proposal.get("verifier_py"), str)
                        else None,
                    )
                except SyntaxError as exc:
                    print(f"[gepa] gen {gen}: rejected invalid verifier_py syntax ({exc})", flush=True)
                    continue

                md_len = len((cand_dir / "overlay.md").read_text(encoding="utf-8"))
                cand = Candidate(
                    cand_id=cand_id,
                    parent_id=parent.cand_id,
                    mode=mode,
                    diagnosis=str(proposal.get("diagnosis") or ""),
                    overlay_dir=cand_dir,
                    overlay_chars=md_len,
                )
                cand.train_results = self._eval_overlay(cand_dir, self.train_tasks, tag=f"{cand_id}_train")

                # Screen on train before spending val budget: require train_pass_rate >= parent (or faster on tie).
                passes_screen = cand.train_pass_rate > parent.train_pass_rate or (
                    cand.train_pass_rate == parent.train_pass_rate
                    and (
                        cand.overlay_chars <= parent.overlay_chars
                        or sum(r.elapsed_s for r in cand.train_results)
                        <= sum(r.elapsed_s for r in parent.train_results)
                    )
                )
                if self.val_tasks and passes_screen:
                    cand.val_results = self._eval_overlay(cand_dir, self.val_tasks, tag=f"{cand_id}_val")

                kept = pool.add(cand) if (not self.val_tasks or passes_screen) else False
                print(
                    f"[gepa] gen {gen} {cand_id} ({mode}, from {parent.cand_id}) | "
                    f"train={cand.train_pass_rate:.0%} val={cand.val_pass_rate:.0%} "
                    f"mean_s={cand.val_mean_s:.1f}s chars={cand.overlay_chars} kept={kept} | {cand.diagnosis[:70]}",
                    flush=True,
                )

            winner = pool.best()
            promoted_path: Path | None = None
            if promote and winner.score_tuple() > seed.score_tuple():
                dest = self.harnesses_dir / _safe_model_dir(caps.model_id) / self.cluster
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp_dest = dest.parent / f".{self.cluster}.tmp"
                if tmp_dest.exists():
                    shutil.rmtree(tmp_dest)
                shutil.copytree(winner.overlay_dir, tmp_dest)
                if dest.exists():
                    shutil.rmtree(dest)
                tmp_dest.rename(dest)
                promoted_path = dest

            report = {
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                "engine_kind": caps.kind,
                "model_id": caps.model_id,
                "cluster": self.cluster,
                "generations": generations,
                "seed_id": seed.cand_id,
                "winner_id": winner.cand_id,
                "improved": winner.score_tuple() > seed.score_tuple(),
                "promoted_path": str(promoted_path) if promoted_path else None,
                "frontier": [
                    {
                        "cand_id": c.cand_id,
                        "parent_id": c.parent_id,
                        "mode": c.mode,
                        "diagnosis": c.diagnosis,
                        "train_pass_rate": round(c.train_pass_rate, 3),
                        "val_pass_rate": round(c.val_pass_rate, 3),
                        "val_mean_s": round(c.val_mean_s, 2),
                        "val_mean_prompt_tokens": round(c.val_mean_prompt_tokens, 1),
                        "overlay_chars": c.overlay_chars,
                    }
                    for c in pool.frontier
                ],
                "work_dir": str(self.work_dir),
            }
            (self.work_dir / "optimization_report.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            return report
        finally:
            if self._owns_client:
                self.client.close()


def _load_benchmark_tasks(task_ids: list[str]) -> list[EvalTask]:
    from benchmarks.eval_freeadapt import build_tasks

    all_t = {t.task_id: t for t in build_tasks(include_65k=False)}
    out: list[EvalTask] = []
    for tid in task_ids:
        if tid not in all_t:
            raise KeyError(f"Unknown benchmark task {tid!r}; available: {sorted(all_t)}")
        bt = all_t[tid]
        out.append(EvalTask(bt.task_id, bt.prompt, bt.setup, bt.verify, bt.max_turns))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="freeadapt-opt", description="Offline GEPA Pareto overlay optimizer")
    parser.add_argument("--cluster", required=True, help="Target overlay cluster name (e.g. python_verify)")
    parser.add_argument("--train-tasks", required=True, help="Comma-separated benchmark task IDs for train split")
    parser.add_argument("--val-tasks", default="", help="Optional comma-separated benchmark task IDs for val split")
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--meta-url", default=None, help="Optional remote OpenAI-compatible URL for meta-agent")
    parser.add_argument("--meta-api-key", default=None)
    parser.add_argument("--meta-model", default=None)
    parser.add_argument("--promote", action="store_true", help="Promote winning overlay into harnesses/<model_id>/")
    parser.add_argument("--work-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    train_ids = [s.strip() for s in args.train_tasks.split(",") if s.strip()]
    val_ids = [s.strip() for s in args.val_tasks.split(",") if s.strip()]
    train_tasks = _load_benchmark_tasks(train_ids)
    val_tasks = _load_benchmark_tasks(val_ids) if val_ids else []

    with LocalEngineClient(args.base_url) as client:
        reflector = MetaReflector(
            local_client=None if args.meta_url else client,
            meta_url=args.meta_url,
            meta_api_key=args.meta_api_key,
            meta_model=args.meta_model,
        )
        opt = GEPAOptimizer(
            cluster=args.cluster,
            train_tasks=train_tasks,
            val_tasks=val_tasks,
            base_url=args.base_url,
            effort=args.effort,
            client=client,
            reflector=reflector,
            work_dir=args.work_dir,
        )
        report = opt.optimize(generations=args.generations, promote=args.promote)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
