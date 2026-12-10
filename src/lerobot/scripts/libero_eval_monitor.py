"""Opt-in NVML telemetry for sequential LIBERO evaluation tasks."""

from __future__ import annotations

import csv
import logging
import os
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class LiberoEvalMonitor:
    """Collect NVML context and per-task PyTorch CUDA allocator statistics."""

    def __init__(self, output_dir: Path, device_index: int, interval_s: float, torch_device: str | None = None):
        try:
            import pynvml
        except ImportError as exc:
            raise RuntimeError(
                "GPU monitoring requires nvidia-ml-py. Install it with `uv pip install nvidia-ml-py`."
            ) from exc

        self._nvml = pynvml
        self.output_dir = Path(output_dir)
        self.device_index = device_index
        self.interval_s = interval_s
        self._torch_device_name = torch_device
        self._torch_device = None
        self._torch = None
        self._device = None
        self._device_name = ""
        self._samples: list[dict[str, Any]] = []
        self._tasks: list[dict[str, Any]] = []
        self._active: dict[str, Any] | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._suite_times: dict[str, list[float]] = defaultdict(list)

    def start(self) -> None:
        try:
            self._nvml.nvmlInit()
            self._device = self._nvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._device_name = self._nvml.nvmlDeviceGetName(self._device)
        except self._nvml.NVMLError as exc:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            raise RuntimeError(f"Could not initialize NVML GPU {self.device_index}: {exc}") from exc
        try:
            import torch

            if torch.cuda.is_available() and (self._torch_device_name is None or "cuda" in self._torch_device_name):
                self._torch = torch
                if self._torch_device_name is None or self._torch_device_name == "cuda":
                    self._torch_device = torch.device("cuda", torch.cuda.current_device())
                else:
                    self._torch_device = torch.device(self._torch_device_name)
        except Exception as exc:
            logger.warning("PyTorch CUDA allocator monitoring is unavailable: %s", exc)
        self._thread = threading.Thread(target=self._sample_loop, name="libero-gpu-monitor", daemon=True)
        self._thread.start()

    def _torch_memory(self, *, synchronize: bool = False) -> dict[str, float | None]:
        """Read allocator usage on the evaluation device, in MiB."""
        fields = {"torch_allocated_mib": None, "torch_reserved_mib": None}
        if self._torch is None or self._torch_device is None:
            return fields
        try:
            if synchronize:
                self._torch.cuda.synchronize(self._torch_device)
            fields["torch_allocated_mib"] = (
                self._torch.cuda.memory_allocated(self._torch_device) / (1024 * 1024)
            )
            fields["torch_reserved_mib"] = self._torch.cuda.memory_reserved(self._torch_device) / (1024 * 1024)
        except Exception as exc:
            logger.warning("Could not read PyTorch CUDA allocator usage: %s", exc)
            self._torch = None
        return fields

    def _task_allocator_start(self) -> dict[str, float | None]:
        memory = self._torch_memory(synchronize=True)
        if self._torch is not None and self._torch_device is not None:
            try:
                self._torch.cuda.reset_peak_memory_stats(self._torch_device)
            except Exception as exc:
                logger.warning("Could not reset per-task CUDA peak counters: %s", exc)
                self._torch = None
        return memory

    def _task_allocator_end(self) -> dict[str, float | None]:
        memory = self._torch_memory(synchronize=True)
        if self._torch is None or self._torch_device is None:
            return {"torch_allocated_peak_mib": None, "torch_reserved_peak_mib": None}
        try:
            return {
                "torch_allocated_peak_mib": (
                    self._torch.cuda.max_memory_allocated(self._torch_device) / (1024 * 1024)
                ),
                "torch_reserved_peak_mib": self._torch.cuda.max_memory_reserved(self._torch_device) / (1024 * 1024),
                **memory,
            }
        except Exception as exc:
            logger.warning("Could not read per-task CUDA peak counters: %s", exc)
            self._torch = None
            return {"torch_allocated_peak_mib": None, "torch_reserved_peak_mib": None, **memory}

    def _read_memory(self) -> tuple[float | None, float | None, float | None]:
        assert self._device is not None
        device_used = self._nvml.nvmlDeviceGetMemoryInfo(self._device).used / (1024 * 1024)
        utilization = self._nvml.nvmlDeviceGetUtilizationRates(self._device).gpu
        process_used = None
        pid = os.getpid()
        try:
            processes = self._nvml.nvmlDeviceGetComputeRunningProcesses(self._device)
            for process in processes:
                if process.pid == pid and process.usedGpuMemory is not None:
                    process_used = process.usedGpuMemory / (1024 * 1024)
                    break
        except self._nvml.NVMLError:
            pass
        return process_used, device_used, float(utilization)

    def _capture(self, marker: str) -> dict[str, Any] | None:
        active = self._active
        if active is None:
            return None
        now = time.monotonic()
        try:
            process_mem, device_mem, utilization = self._read_memory()
        except self._nvml.NVMLError as exc:
            logger.warning("NVML sample failed: %s", exc)
            process_mem = device_mem = utilization = None
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "timestamp_monotonic_s": now,
            "suite": active["suite"],
            "task_number": active["task_number"],
            "elapsed_task_s": now - active["started"],
            "marker": marker,
            "process_memory_mib": process_mem,
            "process_memory_change_mib": (
                None
                if process_mem is None or active["baseline"] is None
                else process_mem - active["baseline"]
            ),
            "device_memory_used_mib": device_mem,
            "gpu_utilization_percent": utilization,
            "gpu_index": self.device_index,
            "gpu_name": self._device_name,
            **self._torch_memory(),
        }
        self._samples.append(row)
        if marker == "task_start" and process_mem is not None:
            active["baseline"] = process_mem
            row["process_memory_change_mib"] = 0.0
        return row

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            with self._lock:
                self._capture("periodic")

    def run_task(self, suite: str, task_number: int, function, *args, **kwargs):
        allocator_start = self._task_allocator_start()
        with self._lock:
            active = {"suite": suite, "task_number": task_number, "started": time.monotonic(), "baseline": None}
            self._active = active
            start = active["started"]
            first_sample_index = len(self._samples)
            self._capture("task_start")
        error = ""
        try:
            return function(*args, **kwargs)
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            allocator_end = self._task_allocator_end()
            ended = time.monotonic()
            with self._lock:
                self._capture("task_end")
                task_samples = self._samples[first_sample_index:]
                process = [r["process_memory_mib"] for r in task_samples if r["process_memory_mib"] is not None]
                changes = [
                    r["process_memory_change_mib"]
                    for r in task_samples
                    if r["process_memory_change_mib"] is not None
                ]
                device = [r["device_memory_used_mib"] for r in task_samples if r["device_memory_used_mib"] is not None]
                torch_allocated_samples = [
                    r["torch_allocated_mib"] for r in task_samples if r["torch_allocated_mib"] is not None
                ]
                torch_reserved_samples = [
                    r["torch_reserved_mib"] for r in task_samples if r["torch_reserved_mib"] is not None
                ]
                self._tasks.append({
                    "suite": suite,
                    "task_number": task_number,
                    "duration_s": ended - start,
                    "sample_count": len(task_samples),
                    "process_memory_baseline_mib": active["baseline"],
                    "process_memory_average_mib": sum(process) / len(process) if process else None,
                    "process_memory_peak_mib": max(process) if process else None,
                    "process_memory_change_average_mib": sum(changes) / len(changes) if changes else None,
                    "process_memory_change_peak_mib": max(changes) if changes else None,
                    "device_memory_average_mib": sum(device) / len(device) if device else None,
                    "device_memory_peak_mib": max(device) if device else None,
                    "torch_allocated_start_mib": allocator_start["torch_allocated_mib"],
                    "torch_allocated_end_mib": allocator_end.get("torch_allocated_mib"),
                    "torch_allocated_sampled_average_mib": (
                        sum(torch_allocated_samples) / len(torch_allocated_samples)
                        if torch_allocated_samples
                        else None
                    ),
                    "torch_allocated_peak_mib": allocator_end.get("torch_allocated_peak_mib"),
                    "torch_allocated_peak_increase_mib": _increase(
                        allocator_start["torch_allocated_mib"], allocator_end.get("torch_allocated_peak_mib")
                    ),
                    "torch_reserved_start_mib": allocator_start["torch_reserved_mib"],
                    "torch_reserved_end_mib": allocator_end.get("torch_reserved_mib"),
                    "torch_reserved_sampled_average_mib": (
                        sum(torch_reserved_samples) / len(torch_reserved_samples)
                        if torch_reserved_samples
                        else None
                    ),
                    "torch_reserved_peak_mib": allocator_end.get("torch_reserved_peak_mib"),
                    "torch_reserved_peak_increase_mib": _increase(
                        allocator_start["torch_reserved_mib"], allocator_end.get("torch_reserved_peak_mib")
                    ),
                    "error": error,
                })
                self._suite_times[suite].extend((start, ended))
                self._active = None

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._write_csv("libero_task_results.csv", self._tasks)
        suite_rows = []
        for suite, tasks in _group_by(self._tasks, "suite").items():
            durations = [row["duration_s"] for row in tasks]
            suite_rows.append({
                "suite": suite,
                "task_count": len(tasks),
                "elapsed_s": max(self._suite_times[suite]) - min(self._suite_times[suite]),
                "task_duration_sum_s": sum(durations),
                "task_duration_average_s": sum(durations) / len(durations),
                "process_memory_peak_mib": _max(tasks, "process_memory_peak_mib"),
                "process_memory_average_mib": _mean(tasks, "process_memory_average_mib"),
                "device_memory_peak_mib": _max(tasks, "device_memory_peak_mib"),
                "device_memory_average_mib": _mean(tasks, "device_memory_average_mib"),
                "torch_allocated_peak_mib": _max(tasks, "torch_allocated_peak_mib"),
                "torch_allocated_peak_increase_mib": _max(tasks, "torch_allocated_peak_increase_mib"),
                "torch_reserved_peak_mib": _max(tasks, "torch_reserved_peak_mib"),
                "torch_reserved_peak_increase_mib": _max(tasks, "torch_reserved_peak_increase_mib"),
                "torch_allocated_sampled_average_mib": _mean(tasks, "torch_allocated_sampled_average_mib"),
                "torch_reserved_sampled_average_mib": _mean(tasks, "torch_reserved_sampled_average_mib"),
            })
        self._write_csv("libero_suite_results.csv", suite_rows)
        self._write_csv("libero_memory_samples.csv", self._samples)
        self._nvml.nvmlShutdown()
        logger.info("LIBERO GPU monitoring CSVs saved to %s", self.output_dir)

    def _write_csv(self, filename: str, rows: list[dict[str, Any]]) -> None:
        schemas = {
            "libero_task_results.csv": [
                "suite", "task_number", "duration_s", "sample_count", "process_memory_baseline_mib",
                "process_memory_average_mib", "process_memory_peak_mib", "process_memory_change_average_mib",
                "process_memory_change_peak_mib", "device_memory_average_mib", "device_memory_peak_mib", "error",
                "torch_allocated_start_mib", "torch_allocated_end_mib", "torch_allocated_peak_mib",
                "torch_allocated_sampled_average_mib", "torch_allocated_peak_increase_mib",
                "torch_reserved_start_mib", "torch_reserved_end_mib", "torch_reserved_sampled_average_mib",
                "torch_reserved_peak_mib", "torch_reserved_peak_increase_mib",
            ],
            "libero_suite_results.csv": [
                "suite", "task_count", "elapsed_s", "task_duration_sum_s", "task_duration_average_s",
                "process_memory_peak_mib", "process_memory_average_mib", "device_memory_peak_mib",
                "device_memory_average_mib",
                "torch_allocated_peak_mib", "torch_allocated_peak_increase_mib", "torch_reserved_peak_mib",
                "torch_reserved_peak_increase_mib", "torch_allocated_sampled_average_mib",
                "torch_reserved_sampled_average_mib",
            ],
            "libero_memory_samples.csv": [
                "timestamp_utc", "timestamp_monotonic_s", "suite", "task_number", "elapsed_task_s", "marker",
                "process_memory_mib", "process_memory_change_mib", "device_memory_used_mib",
                "gpu_utilization_percent", "gpu_index", "gpu_name",
                "torch_allocated_mib", "torch_reserved_mib",
            ],
        }
        fieldnames = list(rows[0]) if rows else schemas[filename]
        with (self.output_dir / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            if fieldnames:
                writer.writeheader()
                writer.writerows(rows)


def _group_by(rows: list[dict[str, Any]], field: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row[field]].append(row)
    return grouped


def _mean(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [row[field] for row in rows if row[field] is not None]
    return sum(values) / len(values) if values else None


def _max(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [row[field] for row in rows if row[field] is not None]
    return max(values) if values else None


def _increase(baseline: float | None, peak: float | None) -> float | None:
    if baseline is None or peak is None:
        return None
    return max(0.0, peak - baseline)
