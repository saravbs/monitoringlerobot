# Standalone SmolVLA INT8 weight-only quantization and LIBERO evaluation

This package is independent of `lerobot_edge/`. It uses Brevitas to quantize
selected SmolVLA `nn.Linear` weights to signed INT8 with symmetric
per-output-channel scales. Activations retain their incoming dtype. The
original fine-tuned checkpoint is read but not modified.

## Supported options

The first version intentionally supports only:

- `--precision int8`
- `--target weights`
- `--part vit`, `projector`, `llm`, `action`, or `all`

Repeat `--part` to select multiple groups in one pass. Each matched layer and
its part are printed and written to `quantization.json`; ambiguous matches or
empty selections stop before saving. `--part all` expands to all four supported
groups.

The selectors are scoped to SmolVLA module names:

- `vit`: vision encoder transformer layers.
- `projector`: visual connector/projector layers under the VLM branch.
- `llm`: language-model transformer linears (`text_model` or `language_model`).
- `action`: action expert and named state/action projection/head linears.

Layer names vary by LeRobot/Transformers model version. Always review the
printed selection and `quantization.json` before evaluation. The selector
fails closed for a requested part with no matching linear layers.
The selectors follow the standard SmolVLA layout, but they have not been run
against your server checkpoint; confirm the printed module list for each
requested part before relying on its results.

## Runtime and hardware behavior

The custom Triton layer stores each selected weight as INT8 plus scales. It
loads INT8 tiles, applies scales within the kernel, and performs the dot
product in the incoming activation dtype. It does not create a full-size
dequantized weight matrix or model, and it does not restore selected weights
to their source precision. This is weight-only execution, not pure integer
INT8-by-INT8 GEMM; activations are deliberately not quantized. Brevitas
provides quantization and Triton provides the inference kernel. TorchAO is not
used.

For compatibility with SmolVLA attention code that inspects
`q_proj.weight.dtype`, the INT8 module exposes a metadata-only `weight` view on
PyTorch's `meta` device. It contains no values and is not part of the state
dict; the real stored weights remain the INT8 `qweight` buffers.

The runtime requires CUDA and Triton and has no full-precision fallback for
selected layers.

## Install

Use the same Python environment as LeRobot and LIBERO:

```bash
python -m pip install -r int8_libero/requirements.txt
```

## Quantize only

```bash
PYTHONPATH=. python -m int8_libero.quantize \
  --source outputs/train/smolvla_libero_200k/checkpoints/last/pretrained_model \
  --output outputs/quantized/smolvla_libero_200k_int8 \
  --precision int8 \
  --target weights \
  --part vit
```

Choose a different part with `--part projector`, `--part llm`, or
`--part action`, or use `--part all`. To quantize multiple parts, repeat the
flag, for example `--part vit --part projector`.

## Quantize and then evaluate

The combined runner uses the defaults below when the matching options are
omitted. `--source` defaults to
`outputs/train/200k-test/smolvla_200k_lr64/checkpoints/last/pretrained_model`, and the
evaluation defaults are LIBERO spatial, batch size 2, 50 episodes, 10 action
steps, the camera rename map, one empty camera, seed 1000, and initial states
enabled. Any evaluation option you provide overrides its default. `--output`
and `--part` are still required; precision and target default to INT8 weights.

```bash
PYTHONPATH=. python -m int8_libero.quantize_eval \
  --output outputs/quantized/smolvla_libero_200k_vit_int8 \
  --part vit \
  --eval.monitor_gpu=true \
  --eval.monitor_interval_s=0.5 \
  --eval.monitor_device=0 \
  --env.max_parallel_tasks=1 \
  --output_dir=outputs/eval/libero_monitor
```

Monitoring can also be enabled on the combined runner with its legacy
`--monitor-gpu true` alias. Set `--monitor-gpu false` to disable monitoring (the default). You may still
pass `--source` and any evaluation options to override their defaults. Use
`--part all` to quantize all supported ViT, projector, LLM, and action linear
layers.

LeRobot retains its normal environment setup, processor pipeline, rollout,
episode accounting, and success reporting. Policy construction rebuilds each
selected INT8 module before strict state loading. The runner does not convert
selected model weights to their original precision.

## GPU monitoring during evaluation

Monitoring is disabled by default. Install the NVML Python binding in the same
environment as LeRobot with `uv pip install nvidia-ml-py`; the NVIDIA driver
must be installed and expose NVML. For the combined runner, use
`--eval.monitor_gpu=true`; the legacy `--monitor-gpu true` alias is also
accepted. The sample interval defaults to 0.5 seconds and the NVML GPU index
defaults to 0. Override them with `--eval.monitor_interval_s` and
`--eval.monitor_device`. Monitoring is supported for LIBERO and LIBERO+ when
`--env.max_parallel_tasks=1`. `--eval.batch_size` still controls environment
batch size within a task.

Monitoring begins after policy/environment setup and measures only the
evaluation phase. In addition to NVML process/device context, it records
PyTorch CUDA allocator usage at each task boundary and resets PyTorch's peak
counters for that task. The task CSV includes:

- `torch_allocated_start_mib` / `torch_allocated_end_mib`: live tensor memory
  allocated by PyTorch at the task boundaries.
- `torch_allocated_peak_mib`: highest live PyTorch allocation during that task.
- `torch_allocated_sampled_average_mib`: average of periodic live-allocation
  samples during that task; it is an interval-based estimate.
- `torch_allocated_peak_increase_mib`: allocated peak minus the task-start
  allocation; this is the clearest per-task measure of additional live tensor
  memory.
- `torch_reserved_start_mib` / `torch_reserved_end_mib`: total memory held by
  PyTorch's caching allocator at the task boundaries. Reserved memory includes
  both live tensors and reusable cached blocks.
- `torch_reserved_peak_mib` and `torch_reserved_peak_increase_mib`: maximum
  reserved memory and its increase above the task-start baseline.
- `torch_reserved_sampled_average_mib`: average of periodic allocator-reserved
  samples during that task.

These are PyTorch allocator measurements, not all CUDA allocations made by
every library. Allocator peaks are reset per task and are meaningful because
monitoring requires `--env.max_parallel_tasks=1`. Equal results are possible
when tasks have the same memory profile. The periodic samples CSV also includes
current `torch_allocated_mib` and `torch_reserved_mib` readings. NVML process
memory remains process-wide, device memory can include other processes, and
CPU RAM is not collected. The three CSV reports are written to the evaluation
`--output_dir`: `libero_task_results.csv`, `libero_suite_results.csv`, and
`libero_memory_samples.csv`.

To evaluate an already quantized checkpoint without quantizing again:

```bash
PYTHONPATH=. python -m int8_libero.evaluate \
  --policy.path=outputs/quantized/smolvla_libero_200k_vit_int8 \
  --env.type=libero \
  --env.task=libero_spatial \
  --eval.batch_size=2 \
  --eval.n_episodes=50 \
  --policy.n_action_steps=10 \
  --eval.monitor_gpu=true \
  --eval.monitor_interval_s=0.5 \
  --eval.monitor_device=0 \
  --env.max_parallel_tasks=1 \
  --output_dir=outputs/eval/libero_monitor
```

## Output files

- `model.safetensors`: non-selected model state plus selected INT8 `qweight`,
  per-output-channel scales, and original biases.
- `quantization.json`: quantizer, precision, target, selected parts, layer
  names/shapes, activation policy, and backend metadata.
- `layer_error_report.csv` and `.json`: per-layer source dtype, stored dtype,
  quantized range, and MAE, MSE, maximum absolute error, relative L2 error,
  and relative RMSE against the source weight values.
- `config.json` and the source checkpoint's processor, tokenizer, and normalizer
  artifacts, copied recursively. Model weight files are excluded from this
  artifact copy.

The error report measures weight reconstruction error. LIBERO success rate
measures task-level behavior; both are needed to assess the quantization
effect.
