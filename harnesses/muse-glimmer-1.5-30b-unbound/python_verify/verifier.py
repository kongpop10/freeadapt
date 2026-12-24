"""Deterministic on-stop verifier for python_verify overlay."""

import compileall
import subprocess
import sys
from pathlib import Path

ws = Path("/workspace") if Path("/workspace").is_dir() else Path.cwd()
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
