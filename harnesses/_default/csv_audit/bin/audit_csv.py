#!/usr/bin/env python3
"""CLI tool for regional CSV anomaly audit."""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: audit_csv.py <input.csv> [out_json]", file=sys.stderr)
        return 2
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/workspace/report.json")
    rows = list(csv.DictReader(src.open("r", encoding="utf-8", newline="")))
    by_region: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_region[r["region"]].append(float(r["latency_ms"]))
    medians = {reg: statistics.median(vals) for reg, vals in by_region.items()}
    flagged = sorted(
        r["id"]
        for r in rows
        if (r["status"] == "OK" and float(r["latency_ms"]) > 2.5 * medians[r["region"]])
        or float(r["error_rate"]) >= 0.05
    )
    out = {
        "flagged_ids": flagged,
        "region_medians": {k: round(v, 2) for k, v in sorted(medians.items())},
    }
    dst.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {dst}: {len(flagged)} flagged across {len(medians)} regions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
