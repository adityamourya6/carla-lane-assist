"""Write Markdown summaries of CARLA detector logs to stdout."""
import csv
import sys
from pathlib import Path
from statistics import mean, median
from math import ceil


def describe(label, rows):
    hits = [r for r in rows if r["has_detection"].lower() in ("true", "1")]
    valid = [r for r in hits if r["has_gt"].lower() in ("true", "1")]
    times = sorted(float(r["latency"]) for r in rows)
    metrics = [f"{mean(float(r[k]) for r in valid):.4f}" if valid else "n/a"
               for k in ("accuracy", "rmse", "cte_error")]
    print("", label, len(rows), len(hits), len(valid), *metrics,
          f"{median(times):.2f}", f"{times[ceil(.95 * len(times))-1]:.2f}", "", sep=" | ")


def main(folder):
    pooled = []
    print("| Run | Rows | Detected | Paired | Hit fraction | RMSE (px) | CTE (m) | p50 (ms) | p95 (ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for path in sorted(folder.glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        if rows and "has_gt" in rows[0]:
            describe(path.stem, rows)
            pooled.extend(rows)
    if not pooled:
        raise SystemExit("No detector rows found")
    describe("All runs", pooled)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

