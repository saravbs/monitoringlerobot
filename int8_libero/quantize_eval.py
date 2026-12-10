"""Quantize selected SmolVLA modules, then immediately run LeRobot evaluation."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import fields
from pathlib import Path

# This repository uses a ``src`` layout. ``PYTHONPATH=.`` makes the standalone
# int8_libero package importable, but does not expose the matching LeRobot source
# package. Prefer that source tree so its eval config and monitor implementation
# stay in lockstep with this wrapper instead of silently using an older install.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_LEROBOT_SOURCE = _REPO_ROOT / "src"
if (_LEROBOT_SOURCE / "lerobot").is_dir():
    sys.path.insert(0, str(_LEROBOT_SOURCE))

from .quantize import PART_CLI_CHOICES, quantize_checkpoint


DEFAULT_SOURCE = "outputs/train/200k-test/smolvla_200k_lr64/checkpoints/last/pretrained_model"
EVAL_DEFAULTS = (
    ("--env.type", "libero"),
    ("--env.task", "libero_spatial"),
    ("--eval.batch_size", "2"),
    ("--eval.n_episodes", "50"),
    ("--policy.n_action_steps", "10"),
    (
        "--rename_map",
        '{"observation.images.image": "observation.images.camera1", '
        '"observation.images.image2": "observation.images.camera2"}',
    ),
    ("--policy.empty_cameras", "1"),
    ("--seed", "1000"),
    ("--env.init_states", "true"),
)


def _option_present(argv: list[str], option: str) -> bool:
    return any(item == option or item.startswith(option + "=") for item in argv)


def _validate_monitor_support(enabled: str | None) -> None:
    if enabled != "true":
        return
    try:
        from lerobot.configs.default import EvalConfig

        supported_options = {field.name for field in fields(EvalConfig)}
    except (ImportError, TypeError) as exc:
        raise RuntimeError(
            "GPU monitoring was requested, but the matching LeRobot source could not be loaded. "
            f"Expected it under {_LEROBOT_SOURCE}."
        ) from exc
    if "monitor_gpu" not in supported_options:
        import lerobot

        raise RuntimeError(
            "GPU monitoring was requested, but the loaded LeRobot EvalConfig has no monitor_gpu option. "
            f"Loaded LeRobot from {lerobot.__file__}; expected the checkout at {_LEROBOT_SOURCE}."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="LIBERO evaluation defaults are applied when omitted; explicit arguments override them.",
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE, help=f"Fine-tuned checkpoint (default: {DEFAULT_SOURCE})")
    parser.add_argument("--output", required=True, help="Output directory for the quantized checkpoint")
    parser.add_argument("--precision", choices=("int8",), default="int8")
    parser.add_argument("--target", choices=("weights",), default="weights")
    parser.add_argument(
        "--part", action="append", choices=PART_CLI_CHOICES, required=True,
        help="Part to quantize; repeat for multiple parts, or use 'all'.",
    )
    parser.add_argument(
        "--monitor-gpu", choices=("true", "false"), default="false",
        help="Write per-task GPU memory/time reports (default: false).",
    )
    # Accept LeRobot's native monitoring options at this wrapper level too.
    # argparse otherwise rejects dotted options in some invocation styles
    # before they can be forwarded to lerobot-eval.
    parser.add_argument(
        "--eval.monitor_gpu",
        dest="eval_monitor_gpu",
        nargs="?",
        const="true",
        choices=("true", "false"),
        help="Enable GPU monitoring during the evaluation phase (default: false). A bare flag means true.",
    )
    parser.add_argument("--eval.monitor_interval_s", dest="eval_monitor_interval_s", type=float)
    parser.add_argument("--eval.monitor_device", dest="eval_monitor_device", type=int)
    args, eval_args = parser.parse_known_args()
    if eval_args and eval_args[0] == "--":
        eval_args = eval_args[1:]

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    output = quantize_checkpoint(
        args.source,
        args.output,
        precision=args.precision,
        target=args.target,
        parts=args.part,
    )

    # The quantized output must be the evaluated policy. Remove any policy.path
    # forwarded after `--` so it cannot accidentally select the source model.
    filtered_eval_args: list[str] = []
    skip_next = False
    for item in eval_args:
        if skip_next:
            skip_next = False
            continue
        if item == "--policy.path":
            skip_next = True
            continue
        if item.startswith("--policy.path="):
            continue
        filtered_eval_args.append(item)

    for option, default in EVAL_DEFAULTS:
        if not _option_present(filtered_eval_args, option):
            filtered_eval_args.append(f"{option}={default}")
    monitor_gpu = args.eval_monitor_gpu
    if monitor_gpu is None and args.monitor_gpu != "false":
        monitor_gpu = args.monitor_gpu
    _validate_monitor_support(monitor_gpu)
    if monitor_gpu is not None:
        filtered_eval_args.append(f"--eval.monitor_gpu={monitor_gpu}")
    if args.eval_monitor_interval_s is not None:
        filtered_eval_args.append(f"--eval.monitor_interval_s={args.eval_monitor_interval_s}")
    if args.eval_monitor_device is not None:
        filtered_eval_args.append(f"--eval.monitor_device={args.eval_monitor_device}")

    sys.argv = [
        sys.argv[0],
        *filtered_eval_args,
        f"--policy.path={Path(output)}",
    ]
    from .evaluate import main as evaluate_main
    evaluate_main()


if __name__ == "__main__":
    main()

