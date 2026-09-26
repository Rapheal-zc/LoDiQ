"""Single public command-line entry point for the LoDiQ pipeline."""

from __future__ import annotations

import importlib
import sys


COMMANDS = {
    "prepare-data": ("scripts.prepare_data", "prepare local calibration JSONL"),
    "build-cache": ("scripts.build_cache", "build top-k-plus-remainder teacher targets"),
    "calibrate": ("scripts.calibrate", "localize channels and compute GRCA scores"),
    "select": ("scripts.select_policy", "allocate a 0-100% GRCA policy"),
    "train": ("scripts.train", "distill a LoDiQ profile or export a baseline"),
    "export-rtn": ("scripts.export_packed", "export a complete 4-bit RTN checkpoint"),
    "build-nvfp4": ("scripts.build_nvfp4_backend", "build the optional SM120 NVFP4 backend"),
    "build-mxfp4-cutlass": ("scripts.build_mxfp4_cutlass_backend", "build the optional SM120 CUTLASS MXFP4 backend"),
    "eval-kld": ("scripts.eval_kld", "compare a checkpoint against its BF16 source"),
    "eval-lm": ("scripts.eval_lm", "run the bundled lm-eval task suite"),
    "eval-ppl": ("scripts.eval_ppl", "evaluate WikiText-2 perplexity"),
    "eval-mmlu": ("scripts.eval_mmlu", "evaluate standard 5-shot MMLU"),
    "eval-reasoning": ("scripts.eval_reasoning", "run the paper's AIME, GPQA, or GSM8K protocol"),
}


def _usage() -> str:
    rows = ["usage: lodiq <command> [arguments]", "", "commands:"]
    width = max(map(len, COMMANDS))
    rows.extend(f"  {name:<{width}}  {description}" for name, (_, description) in COMMANDS.items())
    rows.append("")
    rows.append("run 'lodiq <command> --help' for command-specific options")
    return "\n".join(rows)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print(_usage())
        return
    command = sys.argv[1]
    target = COMMANDS.get(command)
    if target is None:
        print(f"unknown command: {command}\n\n{_usage()}", file=sys.stderr)
        raise SystemExit(2)
    module_name, _ = target
    sys.argv = [f"lodiq {command}", *sys.argv[2:]]
    importlib.import_module(module_name).main()


if __name__ == "__main__":
    main()
