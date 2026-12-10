#!/usr/bin/env python3
"""Extract step, learning rate and loss from a LeRobot / SmolVLA training log.

Usage:
    python extract_steps_lr_loss.py <log_file_path> <output_dir>

Writes <output_dir>/steps_lr_loss.csv with columns: steps,lr,loss
(lr is written in scientific notation, e.g. 1.00E-04).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

OUTPUT_NAME = "steps_lr_loss.csv"
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
LINE_RE = re.compile(
    rf"\bstep:(?P<step>\d+(?:\.\d+)?[KMB]?)[ \t]+[^\n\r]*?"
    rf"\bloss:(?P<loss>{NUM})[^\n\r]*?\blr:(?P<lr>{NUM})"
)
TQDM_RE = re.compile(r"(\d+)/(\d+)\s*\[")
UNITS = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}


def parse_abbrev(tok):
    """'2K' -> (2000, 500): value and half-width of the rounding interval."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KMB]?)", tok)
    mult = UNITS[m.group(2)]
    return float(m.group(1)) * mult, mult / 2 if mult > 1 else 0


def extract(log_path: Path):
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    records = []  # [exact_step_or_None, abbreviated_value, lr, loss]
    for m in LINE_RE.finditer(text):
        approx, tol = parse_abbrev(m.group("step"))
        exact = None
        if tol == 0:
            exact = int(approx)
        else:
            window = text[max(0, m.start() - 2000):m.start()]
            hits = TQDM_RE.findall(window)
            if hits:
                cand = int(hits[-1][0])
                if abs(cand - approx) <= tol + 1:
                    exact = cand
        records.append([exact, approx, float(m.group("lr")), float(m.group("loss"))])

    # Fallback if a progress bar wasn't found: infer from the logging interval
    known = [r[0] for r in records if r[0] is not None]
    interval = min((b - a for a, b in zip(known, known[1:]) if b > a), default=None)
    for r in records:
        if r[0] is None:
            r[0] = int(round(r[1] / interval)) * interval if interval else int(r[1])

    rows = {}
    for step, _, lr, loss in records:
        rows[step] = (lr, loss)  # last one wins on duplicates
    return [(s, *rows[s]) for s in sorted(rows)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_path", help="path to the training log file")
    ap.add_argument("output_dir", help="folder where steps_lr_loss.csv is written")
    args = ap.parse_args(argv)

    log_path = Path(args.log_path).expanduser()
    out_dir = Path(args.output_dir).expanduser()
    if not log_path.is_file():
        sys.exit(f"Error: log file not found: {log_path}")
    rows = extract(log_path)
    if not rows:
        sys.exit("Error: no 'step:... loss:... lr:...' entries found in the log.")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / OUTPUT_NAME
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["steps", "lr", "loss"])
        for step, lr, loss in rows:
            w.writerow([step, f"{lr:.2E}", f"{loss:g}"])
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
