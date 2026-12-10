#!/usr/bin/env python3
"""Extract per-suite success rates and overall timing from an eval log into a CSV.

Usage:
    python extract_eval_metrics.py LOG_PATH OUTPUT_CSV_PATH
"""

import argparse
import ast
import csv
import sys


def parse_block(lines, header):
    """Find `header`, then parse the first dict literal on the following lines."""
    for i, line in enumerate(lines):
        if header in line:
            for next_line in lines[i + 1:]:
                start = next_line.find("{")
                if start != -1:
                    return ast.literal_eval(next_line[start:].strip())
            break
    raise ValueError(f"Could not find a dict after header: {header!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_path", help="Path to the eval log file")
    parser.add_argument("csv_path", help="Path of the CSV file to write")
    args = parser.parse_args()

    with open(args.log_path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    per_group = parse_block(lines, "Aggregated Metrics for per_group:")
    overall = parse_block(lines, "Aggregated Metrics for overall:")

    rows = []
    for suite, m in per_group.items():
        n_ep, n_ok = m["n_episodes"], m["n_success"]
        rate = n_ok / n_ep * 100
        if abs(rate - m["pc_success"]) > 1e-6:
            print(f"Warning: {suite}: computed {rate} != logged {m['pc_success']}",
                  file=sys.stderr)
        rows.append([suite, round(rate, 2), n_ok, n_ep, "", ""])

    n_ep, n_ok = overall["n_episodes"], overall["n_success"]
    rows.append(["overall", round(overall["pc_success"], 2), n_ok, n_ep,
                 overall["eval_s"], overall["eval_ep_s"]])

    with open(args.csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "success_rate_pct", "n_success", "n_episodes",
                    "eval_s", "eval_ep_s"])
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.csv_path}")


if __name__ == "__main__":
    main()
