"""Deterministic on-stop verifier for csv_audit overlay."""

import json
import sys
from pathlib import Path

ws = Path("/workspace") if Path("/workspace").is_dir() else Path.cwd()
rp = ws / "report.json"
if not rp.is_file():
    print("missing /workspace/report.json", file=sys.stderr)
    sys.exit(1)
try:
    data = json.loads(rp.read_text(encoding="utf-8"))
except json.JSONDecodeError as exc:
    print(f"invalid JSON in report.json: {exc}", file=sys.stderr)
    sys.exit(1)
if set(data.keys()) != {"flagged_ids", "region_medians"}:
    print(f"unexpected keys in report.json: {sorted(data.keys())}", file=sys.stderr)
    sys.exit(1)
if not isinstance(data["flagged_ids"], list) or data["flagged_ids"] != sorted(data["flagged_ids"]):
    print("flagged_ids must be a sorted list", file=sys.stderr)
    sys.exit(1)
if not isinstance(data["region_medians"], dict) or not data["region_medians"]:
    print("region_medians must be a non-empty dict", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
