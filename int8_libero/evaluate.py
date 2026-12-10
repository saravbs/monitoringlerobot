"""Run LeRobot evaluation with a saved Brevitas INT8 weight-only policy."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .weight_only import WeightOnlyInt8Linear

logger = logging.getLogger("vit_int8_libero")


def load_quantized_policy(checkpoint_dir: str | Path, device: str | torch.device) -> nn.Module:
    """Rebuild SmolVLA with the serialized INT8 linears before loading weights."""
    from safetensors.torch import load_file
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    root = Path(checkpoint_dir).expanduser().resolve()
    metadata_path = root / "quantization.json"
    if not metadata_path.is_file():
        # Backward compatibility with the original ViT-only checkpoint format.
        metadata_path = root / "vit_int8.json"
    weights_path = root / "model.safetensors"
    if not metadata_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"{root} is not an INT8 checkpoint (expected quantization.json and model.safetensors)."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("quantizer") != "Brevitas" or metadata.get("weight_bits") != 8:
        raise RuntimeError("Checkpoint quantization metadata is not Brevitas INT8.")
    if metadata.get("precision", "int8") != "int8" or metadata.get("target", "weights") != "weights":
        raise RuntimeError("This runner supports INT8 weight quantization only.")
    if metadata.get("activation_quantization") is not False:
        raise RuntimeError("This runner only supports weight-only quantization.")

    config = SmolVLAConfig.from_pretrained(str(root))
    # All non-quantized tensors are included in the saved safetensors file.
    # Avoid loading another pretrained VLM copy while creating the structure.
    config.load_vlm_weights = False
    config.device = str(device)
    policy = SmolVLAPolicy(config)

    for spec in metadata["layers"]:
        name = spec["name"]
        original = policy.get_submodule(name)
        if not isinstance(original, nn.Linear):
            raise TypeError(f"Expected nn.Linear at saved target {name}, got {type(original).__name__}")
        dummy_qweight = torch.zeros(
            (spec["out_features"], spec["in_features"]), dtype=torch.int8
        )
        dummy_scales = torch.ones(spec["out_features"], dtype=torch.float32)
        dummy_bias = (
            torch.zeros(spec["out_features"], dtype=original.weight.dtype)
            if spec["has_bias"]
            else None
        )
        dtype_name = spec.get("compute_dtype", str(original.weight.dtype)).removeprefix("torch.")
        compute_dtype = getattr(torch, dtype_name, None)
        if compute_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Unsupported saved compute dtype {dtype_name!r} for layer {name}")
        replacement = WeightOnlyInt8Linear(
            spec["in_features"],
            spec["out_features"],
            qweight=dummy_qweight,
            scales=dummy_scales,
            bias=dummy_bias,
            compute_dtype=compute_dtype,
        )
        parent_name, _, child_name = name.rpartition(".")
        parent = policy.get_submodule(parent_name) if parent_name else policy
        setattr(parent, child_name, replacement)

    state = load_file(str(weights_path), device="cpu")
    incompatible = policy.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint state mismatch: {incompatible}")

    policy.to(device)
    policy.eval()
    actual = [
        name for name, module in policy.named_modules() if isinstance(module, WeightOnlyInt8Linear)
    ]
    expected = [spec["name"] for spec in metadata["layers"]]
    if actual != expected:
        raise RuntimeError("Loaded INT8 layer set differs from checkpoint metadata.")
    logger.info(
        "Loaded %d Brevitas INT8 weight-only layers for %s on %s",
        len(actual),
        metadata.get("parts", ["vit"]),
        device,
    )
    return policy


def _checkpoint_path(policy_config: Any) -> Path:
    for attr in ("pretrained_path", "path"):
        value = getattr(policy_config, attr, None)
        if value:
            candidate = Path(value).expanduser()
            if (candidate / "quantization.json").is_file() or (candidate / "vit_int8.json").is_file():
                return candidate
    raise ValueError(
        "Pass the quantized model directory with --policy.path=<quantized-directory>."
    )


def _forward_legacy_monitor_flag() -> None:
    """Translate the wrapper's legacy flag to LeRobot's standard eval options."""
    cleaned = [sys.argv[0]]
    args = sys.argv[1:]
    enabled = None
    index = 0
    while index < len(args):
        item = args[index]
        if item.startswith("--monitor-gpu="):
            enabled = item.split("=", 1)[1].lower()
        elif item == "--monitor-gpu":
            index += 1
            if index >= len(args):
                raise ValueError("--monitor-gpu requires true or false")
            enabled = args[index].lower()
        else:
            cleaned.append(item)
        index += 1
    if enabled is not None:
        if enabled not in {"true", "false"}:
            raise ValueError("--monitor-gpu must be true or false")
        if not any(arg == "--eval.monitor_gpu" or arg.startswith("--eval.monitor_gpu=") for arg in cleaned):
            cleaned.append(f"--eval.monitor_gpu={enabled}")
    sys.argv = cleaned


def main() -> None:
    """Load the quantized policy and run LeRobot evaluation."""
    _forward_legacy_monitor_flag()
    from lerobot.scripts import lerobot_eval

    original_make_policy = lerobot_eval.make_policy

    def make_quantized_policy(
        cfg: Any,
        ds_meta: Any = None,
        env_cfg: Any = None,
        rename_map: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> nn.Module:
        root = _checkpoint_path(cfg)
        device = getattr(cfg, "device", None) or "cuda"
        policy = load_quantized_policy(root, device)
        logger.info("LIBERO actions will use the saved INT8 weight-only backend.")
        return policy

    lerobot_eval.make_policy = make_quantized_policy
    try:
        # Keep LeRobot's environment construction, processors, episode loop,
        # success accounting, and output handling intact.
        lerobot_eval.eval_main()
    finally:
        lerobot_eval.make_policy = original_make_policy


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
