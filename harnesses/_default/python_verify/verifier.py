"""Deterministic on-stop verifier for python_verify overlay."""

import compileall
import re
import subprocess
import sys
from pathlib import Path

ws = Path("/workspace") if Path("/workspace").is_dir() else Path.cwd()
task_file = Path("/freehand/task.txt")
if task_file.is_file():
    task_txt = task_file.read_text(encoding="utf-8", errors="ignore")
    # Check if the task explicitly asks to write/create a specific /workspace/*.py file.
    req_files = set(re.findall(r"(?:write|create|save|implement)[^\n`]{0,60}`?/workspace/([A-Za-z0-9_./-]+\.py)`?", task_txt, flags=re.I))
    missing = [rel for rel in sorted(req_files) if not (ws / rel).is_file()]
    if missing:
        print(f"Missing required workspace file(s): {', '.join('/workspace/' + m for m in missing)}", file=sys.stderr)
        sys.exit(1)

py_files = [p for p in ws.glob("*.py") if not p.name.startswith(".")]
if not py_files:
    sys.exit(0)

if not compileall.compile_dir(str(ws), maxlevels=2, quiet=1):
    print("Syntax error in workspace Python files", file=sys.stderr)
    sys.exit(1)

tests = sorted(ws.glob("test_*.py"))
if tests:
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(ws), "-p", "test_*.py"], check=False)
    sys.exit(r.returncode)

sys.exit(0)
