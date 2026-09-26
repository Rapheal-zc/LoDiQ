"""Explicit complete checkpoint export for an already prepared model."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lodiq.export.packed import export_packed_rtn
from lodiq.models.runtime import load_causal_lm, load_tokenizer, pick_dtype, prepare_model_for_hf_save


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a complete LoDiQ 4-bit RTN checkpoint.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--quant-format", choices=("mxfp4", "nvfp4", "int4"), default="mxfp4")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.model, args.trust_remote_code)
    model = load_causal_lm(args.model, pick_dtype(args.dtype), args.trust_remote_code, torch.device(args.device))
    prepare_model_for_hf_save(model)
    count = export_packed_rtn(model, tokenizer, args.output, quant_format=args.quant_format)
    print(f"packed_linears={count} output={args.output}")


if __name__ == "__main__":
    main()
