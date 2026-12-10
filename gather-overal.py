
"""
Extract per-suite accuracy, success numbers and overall timing.
Append each evaluation configuration as a new row in overall.csv.

Usage:
    python extract_eval_metrics.py LOG_PATH
    python extract_eval_metrics.py LOG_PATH OUTPUT_CSV_PATH
"""

import argparse
import ast
import csv
import os
import re


COLUMNS = [
    "experiment_name",
    "spatial_accuracy",
    "spatial_success_number",
    "object_accuracy",
    "object_success_number",
    "goal_accuracy",
    "goal_success_number",
    "libero10_accuracy",
    "libero10_success_number",
    "overall_accuracy",
    "overall_success_number",
    "average_time_seconds",
    "total_time_minutes",
]


def parse_block(lines, header):
    """Find header and parse the first dictionary following it."""
    for i, line in enumerate(lines):
        if header in line:
            for next_line in lines[i + 1:]:
                start = next_line.find("{")
                if start != -1:
                    return ast.literal_eval(next_line[start:].strip())

            break

    raise ValueError(f"Could not find a dict after header: {header!r}")


def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def get_suite_metrics(per_group):
    """Extract accuracy and success count for each suite."""

    result = {}

    suite_aliases = {
        "spatial": ["spatial"],
        "object": ["object"],
        "goal": ["goal"],
        "libero10": ["libero10"],
    }

    for suite, metrics in per_group.items():
        normalized = normalize_name(suite)

        for target, aliases in suite_aliases.items():
            if any(alias in normalized for alias in aliases):

                result[target] = {
                    "accuracy": round(metrics["pc_success"], 2),
                    "success_number": metrics["n_success"],
                }

                break

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("log_path")
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="overall.csv"
    )

    args = parser.parse_args()

    with open(args.log_path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    per_group = parse_block(
        lines, "Aggregated Metrics for per_group:"
    )

    overall = parse_block(
        lines, "Aggregated Metrics for overall:"
    )

    suites = get_suite_metrics(per_group)

    # Initialize empty row
    row = {column: "" for column in COLUMNS}

    # Experiment name: original log filename
    row["experiment_name"] = os.path.basename(args.log_path)

    # Per-suite metrics
    for suite in ["spatial", "object", "goal", "libero10"]:

        if suite in suites:
            row[f"{suite}_accuracy"] = suites[suite]["accuracy"]

            row[f"{suite}_success_number"] = (
                suites[suite]["success_number"]
            )

    # Overall metrics
    row["overall_accuracy"] = round(
        overall["pc_success"], 2
    )

    row["overall_success_number"] = overall["n_success"]

    # Timing
    row["average_time_seconds"] = round(
        overall["eval_ep_s"], 4
    )

    row["total_time_minutes"] = round(
        overall["eval_s"] / 60, 4
    )

    # Create or append CSV
    file_exists = (
        os.path.isfile(args.csv_path)
        and os.path.getsize(args.csv_path) > 0
    )

    if file_exists:
        with open(args.csv_path, "r", newline="", encoding="utf-8") as f:
            existing_header = next(csv.reader(f), [])

        if existing_header != COLUMNS:
            raise ValueError(
                "Existing CSV columns do not match the expected columns."
            )

    with open(
        args.csv_path, "a", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(f, fieldnames=COLUMNS)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

if __name__ == "__main__":
    main()
