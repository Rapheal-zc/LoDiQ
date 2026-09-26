# LoDiQ

**Distill Globally, Train Locally: Error-Localized Recovery for 4-bit LLMs**

LoDiQ is an error-localized distillation framework for 4-bit LLM quantization.
Its KL objective is defined on the model's final token distribution, while
optimization is restricted to corrective weights associated with
propagated-error-sensitive input channels. LoDiQ combines propagated-error
channel localization, optional quantized residual compensation under a global
parameter budget, and compact teacher targets. After distillation, the learned
weights are quantized and packed with the frozen weights for W4A4 inference in
MXFP4, NVFP4, or symmetric group-wise INT4.

## Method at a glance

1. **Stable activation ordering.** Input channels are stably sorted by
   activation amax. The same reorder indices are applied to the corresponding
   weight columns.
2. **Propagated-impact localization.** Under the initial layout, LoDiQ scores
   each channel by the product of its activation-residual energy and quantized
   weight-column energy. A second stable reorder places the top-`K` channels at
   the end while preserving the initial order within the selected and
   unselected regions.
3. **Localized low-bit recovery.** The unselected weight block is quantized
   once and frozen. The selected block uses FP32 master weights with
   target-format fake quantization. Residual-compensated layers add an
   independently trainable FP32 master block initialized from the selected
   pretrained columns.
4. **Budgeted allocation.** Gradient-guided residual compensation allocation
   (GRCA) scores the benefit of residual compensation for each eligible linear
   projection and solves an exact 0-1 knapsack under a global parameter budget.
5. **Compact model-level supervision.** Distillation caches the teacher's
   top-16 token log-probabilities plus one log-probability for the vocabulary
   remainder. The student is optimized with KL divergence over this 17-part
   partition.
6. **Packed inference.** Training evaluates the frozen, selected, and optional
   residual contributions separately. Export combines them into one packed
   low-bit weight matrix per linear projection. Residual-compensated layers use
   one expanded reduction dimension, not an auxiliary correction GEMM.

| Configuration | Residual-compensation budget | Trainable weights |
|---|---:|---|
| LoDiQ-Lite | 0% | selected primary block in every eligible projection |
| LoDiQ-Pro | 50%, allocated by GRCA | primary blocks plus allocated residual blocks |
| LoDiQ-Max | 100% | primary and residual blocks in every eligible projection |

The default localized width is `K=128`. MXFP4 uses groups of 32 values,
NVFP4 uses groups of 16 values, and INT4 uses groups of 128 values with FP32
scales and zero point zero.

## Training and inference environments

The paper experiments use NVIDIA H20 GPUs for calibration, GRCA, and
distillation, with the teacher evaluated in BF16. H20 does not provide native
MXFP4 or NVFP4 tensor-core execution, so student weights and activations undergo
target-format fake quantization during training. The frozen weight region is
quantized once and materialized as BF16 dequantized values. The localized FP32
master weights pass through the target-format quantizer with straight-through
gradients, and student activations are dynamically fake-quantized. BF16 is the
storage dtype of the dequantized frozen proxy rather than the student's
numerical format. This path reproduces the target W4A4 numerical behavior for
optimization; it is not used to measure native FP4 latency.

Packed inference and the reported performance measurements use an NVIDIA RTX
5090 (Blackwell SM120). The native CUDA/CUTLASS backends consume packed MXFP4
or NVFP4 codes and scales and execute the corresponding low-bit GEMMs. A
portable reference backend remains available for correctness evaluation on
systems without the native SM120 extensions.

## Installation

Create an isolated environment and install the package in editable mode:

```bash
conda env create -f environment.yml
conda activate lodiq
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[eval,dev]"
pytest -q
lodiq --help
```

Moonlight checkpoints additionally require
`python -m pip install -e ".[moonlight]"`.

Calibration and distillation do not require a custom extension. Select the
portable reference implementations with:

```bash
export LODIQ_MXFP4_BACKEND=reference
export LODIQ_NVFP4_BACKEND=reference
```

## Reproduce a LoDiQ configuration

Set local paths for the source model, a C4 calibration shard, and prepared
AceReason prompt-answer records:

```bash
export MODEL=/path/to/model
export C4=/path/to/c4-train.00000-of-01024.json
export FORMAT=mxfp4                 # or nvfp4 or int4
export DISTILL_JSONL=data/acereason.jsonl
```

Build compact teacher targets for approximately one million supervised tokens:

```bash
lodiq build-cache \
  --model "$MODEL" \
  --input-jsonl "$DISTILL_JSONL" \
  --output-dir cache/teacher \
  --chat-format qwen \
  --max-total-len 2048 \
  --train-tokens 1000000 \
  --val-tokens 100000 \
  --top-k 16 \
  --trust-remote-code
```

Localize channels and compute GRCA scores with the paper defaults:

```bash
lodiq calibrate \
  --model "$MODEL" \
  --calib-data "$C4" \
  --output "artifacts/${FORMAT}_calibration.json" \
  --quant-format "$FORMAT" \
  --calib-samples 128 \
  --calib-seq-len 2048 \
  --score-samples 64 \
  --score-seq-len 512 \
  --score-tokens 511 \
  --top-k-channels 128 \
  --seed 42 \
  --confidence-z 1 \
  --trust-remote-code
```

Train the default LoDiQ-Pro profile:

```bash
lodiq train \
  --mode lodiq \
  --model "$MODEL" \
  --cache-dir cache/teacher \
  --calibration-artifact "artifacts/${FORMAT}_calibration.json" \
  --profile pro \
  --output-dir "runs/${FORMAT}_pro" \
  --epochs 1 \
  --learning-rate 1e-5 \
  --weight-decay 0 \
  --max-grad-norm 1 \
  --trust-remote-code
```

Use `--profile lite` or `--profile max` for the other public configurations.
Omitting both profile and budget also selects LoDiQ-Pro. For allocation studies,
replace `--profile` with a custom `--budget-percent` in `[0, 100]`; the two
options are mutually exclusive. Each run writes a self-contained packed
checkpoint to `final/`.
See [docs/REPRODUCE.md](docs/REPRODUCE.md) for data preparation, all defaults,
artifact checks, and evaluation commands.

## Evaluation

Run the bundled six-task zero-shot suite:

```bash
lodiq eval-lm \
  --model runs/mxfp4_pro/final \
  --data-root /path/to/lm_eval_hf \
  --batch-size auto \
  --max-batch-size 64 \
  --bootstrap-iters 0 \
  --output results/zero_shot.json
```

WikiText-2 perplexity and five-shot MMLU use the same packed checkpoint:

```bash
lodiq eval-ppl \
  --model runs/mxfp4_pro/final \
  --dataset wikitext2 \
  --output results/wikitext2_ppl.json

lodiq eval-mmlu \
  --model runs/mxfp4_pro/final \
  --output results/mmlu_5shot.json \
  --batch-size auto \
  --max-batch-size 2
```

These commands define the evaluation interface but do not encode paper result
values. Reproduce reported numbers with the matching model, datasets, profile,
and environment.

The exact AIME, GPQA-Diamond, and GSM8K generative protocols are recorded in
[docs/REPRODUCE_REASONING.md](docs/REPRODUCE_REASONING.md). They run against an
external OpenAI-compatible endpoint and do not require a particular serving
runtime.

## Packed inference and backend source

The portable runtime loads MXFP4, NVFP4, and INT4 packed checkpoints. INT4 is
a correctness-oriented PyTorch reference path; this release makes no native
INT4-kernel or INT4-latency claim. Optional CUDA/CUTLASS sources for the FP4
formats are retained under `lodiq/kernels/`, and the vLLM adapter source is
retained under `lodiq/vllm_plugin/`. The vLLM integration is not part of this
release's quickstart and does not accept INT4 checkpoints. No native backend is
required for calibration or distillation.

The native SM120 extensions were validated against CUTLASS commit
`ec8daf642d69fc31352ac6fa6e14a0de9019604b`:

```bash
lodiq build-mxfp4-cutlass --cutlass /path/to/cutlass
lodiq build-nvfp4 --cutlass /path/to/cutlass
```

Build the extensions locally rather than committing generated `.so` files.

## Documentation

- [Paper experiment manifest](configs/paper_experiments.yaml)
- [Method-to-code map](docs/METHOD_TO_CODE.md)
- [Artifact formats and compatibility](docs/ARTIFACT_FORMAT.md)
- [Reproduction protocol](docs/REPRODUCE.md)
- [Generative reasoning protocols](docs/REPRODUCE_REASONING.md)
- [Release validation](docs/VALIDATION.md)

## Repository layout

```text
lodiq/backend/       4-bit quantization, packing, and portable runtime modules
lodiq/kernels/       optional CUDA/CUTLASS backend sources
lodiq/selection/     stable reordering and propagated-impact localization
lodiq/method.py      GRCA scoring, allocation, and training-time linear modules
lodiq/training/      compact-target distillation
lodiq/export/        packed LoDiQ and RTN checkpoint exporters
lodiq/models/        model compatibility and packed-checkpoint loading
scripts/             command implementations
tests/               numerical, allocation, cache, and export invariants
```
