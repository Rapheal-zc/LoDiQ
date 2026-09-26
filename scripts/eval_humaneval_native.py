"""Evaluate a self-contained LoDiQ packed checkpoint with native Transformers kernels.

This deliberately avoids the vLLM plugin.  The model is loaded through LoDiQ's
packed checkpoint runtime, which replaces Linear modules with the native MXFP4
or NVFP4 modules before calling Hugging Face ``generate``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


# Leeuwenhoek is an optional evaluation dependency rather than a LoDiQ runtime
# dependency.  A source checkout can be supplied without embedding a host path.
if leeuwenhoek_root := os.environ.get("LODIQ_LEEUWENHOEK_ROOT"):
    sys.path.insert(0, str(Path(leeuwenhoek_root).expanduser().resolve()))

from leeuwenhoek.assay.humaneval_assay import HumanEvalAssay  # noqa: E402
from leeuwenhoek.condenser import Condenser  # noqa: E402
from leeuwenhoek.scope import Scope  # noqa: E402
from leeuwenhoek.types import Output, RawTrace, Slide, Usage  # noqa: E402
from lodiq.models.runtime import load_causal_lm, load_tokenizer  # noqa: E402


class NativeLoDiQInstrument:
    """A local Leeuwenhoek instrument backed by LoDiQ packed CUDA modules."""

    def __init__(
        self,
        model,
        tokenizer,
        max_new_tokens: int,
        backend: str,
        thinking: bool,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.backend = backend
        self.thinking = thinking
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k

    @torch.inference_mode()
    def run(self, slide: Slide) -> Output:
        messages = [{"role": message.role, "content": message.content} for message in slide.messages]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=self.thinking,
            return_tensors="pt",
        )
        prompt_ids = prompt["input_ids"] if hasattr(prompt, "keys") else prompt
        prompt_ids = prompt_ids.to("cuda")
        start = time.perf_counter()
        generation_kwargs = dict(
            input_ids=prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=self.max_new_tokens,
            do_sample=self.do_sample,
            use_cache=True,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        if self.do_sample:
            generation_kwargs.update(
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
            )
        generated = self.model.generate(**generation_kwargs)
        latency_ms = int((time.perf_counter() - start) * 1000)
        completion_ids = generated[0, prompt_ids.shape[1] :]
        text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        return Output(
            text=text,
            usage=Usage(
                prompt_tokens=int(prompt_ids.shape[1]),
                completion_tokens=int(completion_ids.numel()),
                total_tokens=int(generated.shape[1]),
            ),
            latency_ms=latency_ms,
            finish_reason="length" if completion_ids.numel() >= self.max_new_tokens else "stop",
            raw=RawTrace(
                provider=f"lodiq-transformers-{self.backend}",
                request={"messages": messages, "max_tokens": self.max_new_tokens, "temperature": 0},
                response={},
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--format", choices=["bf16", "mxfp4", "nvfp4"], required=True)
    parser.add_argument("--examples", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--output", required=True)
    parser.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking mode (off by default).")
    parser.add_argument("--do-sample", action="store_true", help="Use stochastic decoding.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    # HumanEval sampling is evaluated once per explicit seed.  Scope's seed
    # records the run; the Torch generators control model.generate.
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Native selects LoDiQ's SM120 CUDA extension.  Set this before the first
    # packed Linear forward; it is read dynamically in the backend modules.
    if args.format == "mxfp4":
        os.environ["LODIQ_MXFP4_BACKEND"] = "native"
    elif args.format == "nvfp4":
        os.environ["LODIQ_NVFP4_BACKEND"] = "native"

    model = load_causal_lm(
        args.model,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        device=torch.device("cuda"),
    ).eval()
    tokenizer = load_tokenizer(args.model, trust_remote_code=True)

    assay = HumanEvalAssay()
    samples = list(assay)[: args.examples]
    scope = Scope(
        instrument=NativeLoDiQInstrument(
            model,
            tokenizer,
            args.max_new_tokens,
            args.format,
            args.thinking,
            args.do_sample,
            args.temperature,
            args.top_p,
            args.top_k,
        ),
        assay=assay,
        repeats=1,
        max_workers=1,
        seed=args.seed,
    )
    records = scope.run(samples)
    summary = Condenser().collect(records, scope.run_id, assay.dataset_id)
    summary.model = f"LoDiQ-{args.format}:{Path(args.model).name}"
    summary.provider = f"lodiq-transformers-{args.format}-native"
    summary.assay = "HumanEvalAssay"
    Condenser().write(summary, records, Path(args.output))
    print(json.dumps({"counts": summary.counts, "metrics": summary.metrics}, indent=2))


if __name__ == "__main__":
    main()
