"""Collect reproducible LoDiQ vLLM latency, throughput, and memory metrics.

The benchmark intentionally keeps the KV-cache allocation fixed across BF16,
RTN, and LoDiQ variants.  It records raw repetitions and per-request streaming
latencies so paper tables can be selected after the complete run.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import platform
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pynvml
import torch
import transformers
import vllm

import lodiq.vllm_plugin  # noqa: F401  Registers quantization="lodiq".
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def describe(values: list[float], prefix: str) -> dict[str, float | None]:
    return {
        f"{prefix}_mean": statistics.fmean(values) if values else None,
        f"{prefix}_p50": percentile(values, 0.50),
        f"{prefix}_p95": percentile(values, 0.95),
        f"{prefix}_min": min(values) if values else None,
        f"{prefix}_max": max(values) if values else None,
    }


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def command_output(command: list[str], cwd: Path | None = None) -> str:
    try:
        return subprocess.check_output(command, cwd=cwd, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


class NvmlMonitor:
    def __init__(self, physical_gpu_index: int, interval_s: float = 0.05) -> None:
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(physical_gpu_index)
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self._phase = "process_start"
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def _run(self) -> None:
        start = time.perf_counter()
        while not self._stop.is_set():
            with self._lock:
                phase = self._phase
            try:
                memory = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
                utilization = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
                self.samples.append(
                    {
                        "time_s": time.perf_counter() - start,
                        "phase": phase,
                        "memory_used_mib": memory.used / (1024**2),
                        "gpu_util_percent": utilization.gpu,
                        "memory_util_percent": utilization.memory,
                        "power_w": pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0,
                        "temperature_c": pynvml.nvmlDeviceGetTemperature(
                            self.handle, pynvml.NVML_TEMPERATURE_GPU
                        ),
                    }
                )
            except pynvml.NVMLError:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        pynvml.nvmlShutdown()

    def phase_summary(self, phase: str) -> dict[str, float | None]:
        selected = [sample for sample in self.samples if sample["phase"] == phase]
        if not selected:
            return {
                "peak_memory_mib": None,
                "mean_memory_mib": None,
                "mean_gpu_util_percent": None,
                "mean_power_w": None,
                "max_temperature_c": None,
            }
        return {
            "peak_memory_mib": max(sample["memory_used_mib"] for sample in selected),
            "mean_memory_mib": statistics.fmean(
                sample["memory_used_mib"] for sample in selected
            ),
            "mean_gpu_util_percent": statistics.fmean(
                sample["gpu_util_percent"] for sample in selected
            ),
            "mean_power_w": statistics.fmean(sample["power_w"] for sample in selected),
            "max_temperature_c": max(sample["temperature_c"] for sample in selected),
        }


@dataclass
class RequestMetric:
    request_id: str
    input_tokens: int
    output_tokens: int
    ttft_s: float
    tpot_s: float | None
    e2e_s: float


def prompt_tokens(input_len: int, request_number: int) -> list[int]:
    token = 1000 + (request_number % 127)
    return [token] * input_len


async def run_request(
    engine: AsyncLLM,
    request_id: str,
    input_len: int,
    output_len: int,
    request_number: int,
) -> RequestMetric:
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=output_len,
        min_tokens=output_len,
        ignore_eos=True,
    )
    prompt = {"prompt_token_ids": prompt_tokens(input_len, request_number)}
    started = time.perf_counter()
    first_token_at: float | None = None
    output_tokens = 0
    async for result in engine.generate(prompt, sampling, request_id):
        now = time.perf_counter()
        current_tokens = len(result.outputs[0].token_ids)
        if current_tokens > 0 and first_token_at is None:
            first_token_at = now
        output_tokens = current_tokens
    finished = time.perf_counter()
    if first_token_at is None:
        raise RuntimeError(f"request {request_id} returned no output token")
    ttft_s = first_token_at - started
    tpot_s = None
    if output_tokens > 1:
        tpot_s = (finished - first_token_at) / (output_tokens - 1)
    return RequestMetric(
        request_id=request_id,
        input_tokens=input_len,
        output_tokens=output_tokens,
        ttft_s=ttft_s,
        tpot_s=tpot_s,
        e2e_s=finished - started,
    )


def summarize_group(
    *,
    phase: str,
    kind: str,
    input_len: int,
    output_len: int,
    concurrency: int,
    repeat: int | None,
    wall_s: float,
    requests: list[RequestMetric],
) -> dict[str, Any]:
    input_tokens = sum(request.input_tokens for request in requests)
    output_tokens = sum(request.output_tokens for request in requests)
    ttft_ms = [request.ttft_s * 1000.0 for request in requests]
    tpot_ms = [
        request.tpot_s * 1000.0
        for request in requests
        if request.tpot_s is not None
    ]
    e2e_ms = [request.e2e_s * 1000.0 for request in requests]
    record: dict[str, Any] = {
        "phase": phase,
        "kind": kind,
        "input_len": input_len,
        "output_len": output_len,
        "concurrency": concurrency,
        "repeat": repeat,
        "requests": len(requests),
        "wall_s": wall_s,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "request_throughput_per_s": len(requests) / wall_s,
        "input_throughput_tok_s": input_tokens / wall_s,
        "output_throughput_tok_s": output_tokens / wall_s,
        "total_throughput_tok_s": (input_tokens + output_tokens) / wall_s,
    }
    record.update(describe(ttft_ms, "ttft_ms"))
    record.update(describe(tpot_ms, "tpot_ms"))
    record.update(describe(e2e_ms, "e2e_ms"))
    return record


async def run_fixed_group(
    engine: AsyncLLM,
    *,
    phase: str,
    kind: str,
    input_len: int,
    output_len: int,
    batch_size: int,
    repeat: int,
) -> tuple[dict[str, Any], list[RequestMetric]]:
    started = time.perf_counter()
    requests = await asyncio.gather(
        *[
            run_request(
                engine,
                f"{phase}-r{repeat}-q{index}",
                input_len,
                output_len,
                repeat * 1000 + index,
            )
            for index in range(batch_size)
        ]
    )
    wall_s = time.perf_counter() - started
    return (
        summarize_group(
            phase=phase,
            kind=kind,
            input_len=input_len,
            output_len=output_len,
            concurrency=batch_size,
            repeat=repeat,
            wall_s=wall_s,
            requests=requests,
        ),
        requests,
    )


async def run_closed_loop(
    engine: AsyncLLM,
    *,
    phase: str,
    input_len: int,
    output_len: int,
    concurrency: int,
    num_requests: int,
) -> tuple[dict[str, Any], list[RequestMetric]]:
    queue: asyncio.Queue[int] = asyncio.Queue()
    for index in range(num_requests):
        queue.put_nowait(index)
    requests: list[RequestMetric] = []

    async def worker(worker_index: int) -> None:
        while True:
            try:
                index = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            metric = await run_request(
                engine,
                f"{phase}-w{worker_index}-q{index}",
                input_len,
                output_len,
                index,
            )
            requests.append(metric)
            queue.task_done()

    started = time.perf_counter()
    await asyncio.gather(*[worker(index) for index in range(concurrency)])
    wall_s = time.perf_counter() - started
    return (
        summarize_group(
            phase=phase,
            kind="streaming_closed_loop",
            input_len=input_len,
            output_len=output_len,
            concurrency=concurrency,
            repeat=None,
            wall_s=wall_s,
            requests=requests,
        ),
        requests,
    )


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()


def write_memory_trace(path: Path, samples: list[dict[str, Any]]) -> None:
    if not samples:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)


def write_summary_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    columns: list[str] = []
    for record in records:
        for key in record:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


async def benchmark(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    requests_path = output_dir / "serving_requests.jsonl"
    for path in (records_path, requests_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing results: {path}")

    repo = Path(args.repo).resolve()
    model = args.model.resolve()
    monitor = NvmlMonitor(args.physical_gpu_index)
    monitor.start()
    manifest: dict[str, Any] = {
        "label": args.label,
        "format": args.format,
        "method": args.method,
        "model": str(model),
        "quantization": args.quantization,
        "physical_gpu_index": args.physical_gpu_index,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "checkpoint_bytes": directory_bytes(model),
        "kv_cache_memory_bytes": args.kv_cache_gib * 1024**3,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "vllm": vllm.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "hostname": platform.node(),
        "git_commit": command_output(["git", "rev-parse", "HEAD"], repo),
        "git_status": command_output(["git", "status", "--short"], repo),
        "started_unix_s": time.time(),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    engine: AsyncLLM | None = None
    records: list[dict[str, Any]] = []
    try:
        monitor.set_phase("engine_load")
        load_started = time.perf_counter()
        engine_args = AsyncEngineArgs(
            model=str(model),
            quantization=None if args.quantization == "none" else args.quantization,
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            kv_cache_memory_bytes=args.kv_cache_gib * 1024**3,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            enable_prefix_caching=False,
            enforce_eager=False,
            disable_log_stats=True,
            seed=0,
        )
        engine = AsyncLLM.from_engine_args(engine_args)
        manifest["engine_load_s"] = time.perf_counter() - load_started

        monitor.set_phase("warmup")
        await run_fixed_group(
            engine,
            phase="warmup",
            kind="warmup",
            input_len=32,
            output_len=16,
            batch_size=2,
            repeat=0,
        )
        await asyncio.sleep(0.2)

        fixed_workloads: list[tuple[str, int, int, int, int]] = []
        for input_len in (512, 1024, 2048):
            for batch_size in (1, 4, 8):
                fixed_workloads.append(("prefill", input_len, 1, batch_size, 5))
        for input_len in (32, 1024, 2048):
            for output_len in (128, 512):
                for batch_size in (1, 4, 8):
                    fixed_workloads.append(
                        ("generation", input_len, output_len, batch_size, 3)
                    )

        for kind, input_len, output_len, batch_size, repeats in fixed_workloads:
            for repeat in range(repeats):
                phase = (
                    f"{kind}_b{batch_size}_i{input_len}_o{output_len}_r{repeat}"
                )
                monitor.set_phase(phase)
                record, request_metrics = await run_fixed_group(
                    engine,
                    phase=phase,
                    kind=kind,
                    input_len=input_len,
                    output_len=output_len,
                    batch_size=batch_size,
                    repeat=repeat,
                )
                await asyncio.sleep(0.05)
                record.update(monitor.phase_summary(phase))
                records.append(record)
                append_jsonl(records_path, record)
                for request in request_metrics:
                    append_jsonl(
                        requests_path,
                        {
                            "phase": phase,
                            "kind": kind,
                            **asdict(request),
                        },
                    )

        for concurrency in (1, 4, 8):
            phase = f"streaming_c{concurrency}_i2048_o256"
            monitor.set_phase(phase)
            record, request_metrics = await run_closed_loop(
                engine,
                phase=phase,
                input_len=2048,
                output_len=256,
                concurrency=concurrency,
                num_requests=args.serving_requests,
            )
            await asyncio.sleep(0.05)
            record.update(monitor.phase_summary(phase))
            records.append(record)
            append_jsonl(records_path, record)
            for request in request_metrics:
                append_jsonl(
                    requests_path,
                    {
                        "phase": phase,
                        "kind": "streaming_closed_loop",
                        **asdict(request),
                    },
                )

        manifest["completed"] = True
    except BaseException as exc:
        manifest["completed"] = False
        manifest["error"] = repr(exc)
        raise
    finally:
        monitor.set_phase("engine_shutdown")
        if engine is not None:
            engine.shutdown()
        await asyncio.sleep(0.2)
        monitor.stop()
        manifest["finished_unix_s"] = time.time()
        manifest["overall_peak_memory_mib"] = max(
            (sample["memory_used_mib"] for sample in monitor.samples), default=None
        )
        manifest["phase_summaries"] = {
            phase: monitor.phase_summary(phase)
            for phase in sorted({sample["phase"] for sample in monitor.samples})
        }
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        write_memory_trace(output_dir / "memory_trace.csv", monitor.samples)
        write_summary_csv(output_dir / "summary.csv", records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--format", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--quantization", default="lodiq")
    parser.add_argument("--physical-gpu-index", type=int, required=True)
    parser.add_argument("--kv-cache-gib", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--serving-requests", type=int, default=32)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(benchmark(parse_args()))
