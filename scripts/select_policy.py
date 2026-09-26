"""Allocate a 0-100% residual-compensation budget with GRCA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lodiq.method import allocate_grca
from lodiq.io import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Allocate residual compensation with GRCA.")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--budget-percent", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.budget_percent <= 100.0:
        raise ValueError("--budget-percent must be in [0, 100]")
    artifact = json.loads(args.artifact.read_text(encoding="utf-8"))
    if artifact.get("format") != "lodiq_grca_calibration_v1":
        raise ValueError("Unsupported LoDiQ calibration artifact")
    policy = allocate_grca(artifact["fisher_scores"], budget_ratio=args.budget_percent / 100.0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, policy)
    print(f"policy={args.output}")
    print(f"profile={policy['profile']}")
    print(f"budget_percent={args.budget_percent:g} selected_rc_linears={policy['selected_count']}")
    print(f"budget_used_parameters={policy['budget_used_parameters']}/{policy['budget_effective_parameters']}")


if __name__ == "__main__":
    main()
