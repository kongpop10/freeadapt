"""Zero-daemon Linux bubblewrap sandbox executing self-timed bash commands."""

from __future__ import annotations

import os
import shutil
import site
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent


@dataclass(slots=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    full_log_path: str | None = None

    @property
    def combined(self) -> str:
        parts = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(f"[stderr]\n{self.stderr}" if self.stdout else self.stderr)
        return "\n".join(parts)


class BwrapBashSandbox:
    """Runs bash(command, timeout_s) isolated with bwrap --unshare-all --unshare-net."""

    def __init__(
        self,
        workspace_dir: Path,
        session_dir: Path,
        *,
        overlay_bin_dir: Path | None = None,
        bwrap_bin: str = "/usr/bin/bwrap",
        allow_network: bool = False,
        default_timeout_s: int = 120,
        max_timeout_s: int = 3600,
        max_inline_chars: int = 12_000,
        use_bwrap: bool = True,
    ) -> None:
        self.workspace_dir = workspace_dir.resolve()
        self.session_dir = session_dir.resolve()
        self.overlay_bin_dir = overlay_bin_dir.resolve() if overlay_bin_dir else None
        self.bwrap_bin = bwrap_bin
        self.allow_network = allow_network
        self.default_timeout_s = default_timeout_s
        self.max_timeout_s = max_timeout_s
        self.max_inline_chars = max_inline_chars
        self.use_bwrap = use_bwrap and Path(bwrap_bin).is_file()

        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir = self.session_dir / "outputs"
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.bin_dir = self.session_dir / "bin"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        self._call_seq = 0
        self._install_ctx_shim()

    def _install_ctx_shim(self) -> None:
        """Install a zero-dependency `ctx` shell shim inside session_dir/bin."""
        shim = self.bin_dir / "ctx"
        target = "/opt/freeadapt/freeadapt/ctx.py" if self.use_bwrap else str(PACKAGE_ROOT / "freeadapt" / "ctx.py")
        shim.write_text(
            f"#!/bin/sh\nexec /usr/bin/python3 {target} \"$@\"\n",
            encoding="utf-8",
        )
        shim.chmod(0o755)

    def _build_bwrap_cmd(self, command: str) -> list[str]:
        cmd: list[str] = [
            self.bwrap_bin,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
        ]
        if self.allow_network:
            cmd.append("--share-net")

        for ro_path in ("/usr", "/lib", "/bin"):
            if Path(ro_path).exists():
                cmd.extend(["--ro-bind", ro_path, ro_path])
        if Path("/lib64").exists():
            cmd.extend(["--ro-bind", "/lib64", "/lib64"])
        for ro_opt in ("/etc/alternatives", "/etc/ssl", "/etc/ca-certificates", "/etc/java-17-openjdk", "/etc/java-21-openjdk"):
            if Path(ro_opt).exists():
                cmd.extend(["--ro-bind", ro_opt, ro_opt])

        # Mount freeadapt package read-only so `ctx` works inside bwrap via system python3.
        cmd.extend(["--ro-bind", str(PACKAGE_ROOT), "/opt/freeadapt"])

        python_paths = ["/opt/freeadapt"]
        user_site = site.getusersitepackages()
        if user_site and Path(user_site).is_dir():
            cmd.extend(["--ro-bind", user_site, "/opt/py_user_site"])
            python_paths.append("/opt/py_user_site")

        path_entries = ["/freehand/bin"]
        if self.overlay_bin_dir and self.overlay_bin_dir.is_dir():
            cmd.extend(["--ro-bind", str(self.overlay_bin_dir), "/opt/overlay_bin"])
            path_entries.append("/opt/overlay_bin")

        # Expose rtk if installed in ~/.local/bin for compact CLI output.
        rtk_path = shutil.which("rtk")
        if rtk_path and Path(rtk_path).is_file():
            cmd.extend(["--ro-bind", str(Path(rtk_path).resolve()), "/freehand/bin/rtk"])

        path_entries.extend(["/usr/local/bin", "/usr/bin", "/bin"])

        cmd.extend([
            "--bind", str(self.workspace_dir), "/workspace",
            "--bind", str(self.session_dir), "/freehand",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--chdir", "/workspace",
            "--clearenv",
            "--setenv", "PATH", ":".join(path_entries),
            "--setenv", "HOME", "/tmp",
            "--setenv", "PYTHONPATH", ":".join(python_paths),
            "--setenv", "FREEHAND_SESSION", "/freehand",
            "--setenv", "TRANSCRIPT_PATH", "/freehand/transcript.json",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--",
            "/bin/bash",
            "-lc",
            command,
        ])
        return cmd

    def run_bash(
        self,
        command: str,
        *,
        timeout_s: int | None = None,
        turn: int = 0,
    ) -> ExecResult:
        eff_timeout = max(1, min(self.max_timeout_s, int(timeout_s or self.default_timeout_s)))
        t0 = time.perf_counter()

        if self.use_bwrap:
            argv = self._build_bwrap_cmd(command)
            env = None
            cwd = None
        else:
            argv = ["/bin/bash", "-lc", command]
            path_entries = [str(self.bin_dir)]
            if self.overlay_bin_dir and self.overlay_bin_dir.is_dir():
                path_entries.append(str(self.overlay_bin_dir))
            path_entries.append(os.environ.get("PATH", "/usr/bin:/bin"))
            env = {
                **os.environ,
                "PATH": ":".join(path_entries),
                "PYTHONPATH": str(PACKAGE_ROOT),
                "FREEHAND_SESSION": str(self.session_dir),
                "TRANSCRIPT_PATH": str(self.session_dir / "transcript.json"),
            }
            cwd = str(self.workspace_dir)

        timed_out = False
        try:
            proc = subprocess.run(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=eff_timeout,
                env=env,
                cwd=cwd,
                check=False,
            )
            exit_code = proc.returncode
            raw_out = proc.stdout.decode("utf-8", errors="replace")
            raw_err = proc.stderr.decode("utf-8", errors="replace")
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = 124
            raw_out = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            raw_err = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            raw_err = f"{raw_err}\n[sandbox] command timed out after {eff_timeout}s".strip()

        duration_s = time.perf_counter() - t0
        self._call_seq += 1
        log_name = f"turn_{turn:03d}_call_{self._call_seq:02d}.log"
        log_file = self.outputs_dir / log_name
        full_log = f"EXIT: {exit_code}\nTIMED_OUT: {timed_out}\n--- STDOUT ---\n{raw_out}\n--- STDERR ---\n{raw_err}\n"
        log_file.write_text(full_log, encoding="utf-8")

        sandbox_log_ref = f"/freehand/outputs/{log_name}" if self.use_bwrap else str(log_file)
        out_trimmed = self._trim_output(raw_out, sandbox_log_ref)
        err_trimmed = self._trim_output(raw_err, sandbox_log_ref)

        return ExecResult(
            exit_code=exit_code,
            stdout=out_trimmed,
            stderr=err_trimmed,
            timed_out=timed_out,
            duration_s=duration_s,
            full_log_path=sandbox_log_ref,
        )

    def _trim_output(self, text: str, log_ref: str) -> str:
        if len(text) <= self.max_inline_chars:
            return text
        head = self.max_inline_chars // 2
        tail = self.max_inline_chars - head
        omitted = len(text) - self.max_inline_chars
        return f"{text[:head]}\n... [{omitted} chars omitted; full log at {log_ref}] ...\n{text[-tail:]}"
