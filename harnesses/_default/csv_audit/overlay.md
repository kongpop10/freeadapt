Standard regional CSV anomaly audit convention:
- Input file has columns: id, region, status, latency_ms, error_rate.
- Compute median latency_ms per region across ALL rows in that region.
- Flag a row ID if (status == "OK" and latency_ms > 2.5 * region_median) OR (error_rate >= 0.05).
- Write /workspace/report.json with exact keys:
  {"flagged_ids": sorted list of flagged id strings, "region_medians": {region: round(median, 2)}}.
- You may run `audit_csv.py <input.csv> /workspace/report.json` directly and verify the output before replying.
