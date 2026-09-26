"""Merge per-checkpoint LoDiQ vLLM benchmark artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


METRICS = (
    "wall_s",
    "request_throughput_per_s",
    "input_throughput_tok_s",
    "output_throughput_tok_s",
    "total_throughput_tok_s",
    "ttft_ms_mean",
    "ttft_ms_p50",
    "ttft_ms_p95",
    "tpot_ms_mean",
    "tpot_ms_p50",
    "tpot_ms_p95",
    "e2e_ms_mean",
    "e2e_ms_p50",
    "e2e_ms_p95",
    "peak_memory_mib",
    "mean_gpu_util_percent",
    "mean_power_w",
)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    status_rows: list[dict[str, Any]] = []
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)

    for run_dir in sorted((root / "runs").iterdir()):
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        identity = {
            "label": manifest.get("label", run_dir.name),
            "format": manifest.get("format"),
            "method": manifest.get("method"),
        }
        status_rows.append(
            {
                **identity,
                "completed": manifest.get("completed", False),
                "error": manifest.get("error"),
                "model": manifest.get("model"),
                "checkpoint_gib": (
                    manifest.get("checkpoint_bytes", 0) / (1024**3)
                ),
                "engine_load_s": manifest.get("engine_load_s"),
                "overall_peak_memory_mib": manifest.get(
                    "overall_peak_memory_mib"
                ),
                "git_commit": manifest.get("git_commit"),
            }
        )
        records_path = run_dir / "records.jsonl"
        if not manifest.get("completed") or not records_path.is_file():
            continue
        for line in records_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            key = (
                identity["label"],
                identity["format"],
                identity["method"],
                record["kind"],
                record["input_len"],
                record["output_len"],
                record["concurrency"],
            )
            groups[key].append(record)

    aggregate_rows: list[dict[str, Any]] = []
    for key, records in sorted(groups.items()):
        label, quant_format, method, kind, input_len, output_len, concurrency = key
        row: dict[str, Any] = {
            "label": label,
            "format": quant_format,
            "method": method,
            "kind": kind,
            "input_len": input_len,
            "output_len": output_len,
            "concurrency": concurrency,
            "repetitions": len(records),
        }
        for metric in METRICS:
            values = [
                float(record[metric])
                for record in records
                if record.get(metric) is not None
            ]
            row[metric] = statistics.median(values) if values else None
        aggregate_rows.append(row)

    write_csv(root / "run_status.csv", status_rows)
    write_csv(root / "aggregate_summary.csv", aggregate_rows)
    print(
        json.dumps(
            {
                "runs": len(status_rows),
                "completed": sum(bool(row["completed"]) for row in status_rows),
                "aggregate_rows": len(aggregate_rows),
                "root": str(root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
