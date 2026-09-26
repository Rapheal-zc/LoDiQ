# Reproduction protocol

This protocol records the default LoDiQ calibration, allocation, distillation,
export, and evaluation settings. Replace local paths without changing the
method parameters when reproducing a paper configuration.

The machine-readable experiment matrix is provided in
[`configs/paper_experiments.yaml`](../configs/paper_experiments.yaml). Upstream
model revisions are left null where an immutable upstream revision is not
available.

## Inputs

Prepare these local resources:

- a supported Hugging Face causal language model;
- the English C4 training shard used for static calibration and GRCA scoring;
- AceReason-1.1-SFT prompt-answer records for distillation;
- local copies of evaluation datasets when running offline.

The calibration loader accepts `.pt`, `.jsonl`, `.json`, text, and the standard
compressed C4 JSON shard. The data-preparation command converts Arrow or
Parquet records with `input` and `output` fields into the prompt-answer JSONL
consumed by the teacher-cache builder:

```bash
export MODEL=/path/to/model

lodiq prepare-data \
  --input /path/to/acereason.parquet \
  --output-jsonl data/acereason.jsonl \
  --model "$MODEL" \
  --chat-format qwen \
  --max-total-len 2048 \
  --trust-remote-code
```

Choose `moonlight`, `llama_base`, or `llama_instruct` when required by the
source model.

## Paper defaults

| Stage | Setting |
|---|---|
| channel localization | C4, 128 sequences, length 2048, seed 42 |
| localized width | `K=128` for every eligible linear projection |
| GRCA scoring | C4, 64 sequences, length 512, 511 scored positions |
| GRCA confidence coefficient | 1 standard error |
| LoDiQ-Lite / Pro / Max budget | 0% / 50% / 100% of full residual parameters |
| distillation data | AceReason-1.1-SFT |
| target train / validation volume | 1,000,000 / 100,000 supervised tokens |
| sequence limit | 2048 tokens |
| teacher target | top-16 log-probabilities plus vocabulary-remainder log-probability |
| optimizer | AdamW, learning rate `1e-5`, weight decay 0 |
| schedule | one epoch, no warmup |
| gradient clipping | global norm 1 |
| batch / accumulation | 1 / 1 |
| teacher | BF16 |
| corrective master weights | FP32 |
| MXFP4 / NVFP4 / INT4 group size | 32 / 16 / 128 |

The final variable-length example can make the serialized token total slightly
larger than the requested target.

## 1. Build compact teacher targets

```bash
lodiq build-cache \
  --model "$MODEL" \
  --input-jsonl data/acereason.jsonl \
  --output-dir cache/teacher \
  --chat-format qwen \
  --max-total-len 2048 \
  --train-tokens 1000000 \
  --val-tokens 100000 \
  --top-k 16 \
  --dtype bf16 \
  --trust-remote-code
```

Inspect `cache/teacher/metadata.json` and confirm the model path, formatting
mode, top-`K`, and realized supervised-token counts before training.

## 2. Calibrate one target format

```bash
export C4=/path/to/c4-train.00000-of-01024.json
export FORMAT=mxfp4  # or nvfp4 or int4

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
  --seed 42 \
  --top-k-channels 128 \
  --confidence-z 1 \
  --trust-remote-code
```

The command performs both stable reorders, writes the channel partition for
every eligible projection, and records the per-projection GRCA statistics.

To materialize the 50% allocation as a separate audit artifact:

```bash
lodiq select \
  --artifact "artifacts/${FORMAT}_calibration.json" \
  --budget-percent 50 \
  --output "artifacts/${FORMAT}_pro_policy.json"
```

Training consumes the calibration artifact and deterministically recomputes
the same policy from the selected public profile or custom budget.

## 3. Distill and export

The following shell loop produces the three public configurations:

```bash
for PROFILE in lite pro max; do
  lodiq train \
    --mode lodiq \
    --model "$MODEL" \
    --cache-dir cache/teacher \
    --calibration-artifact "artifacts/${FORMAT}_calibration.json" \
    --profile "$PROFILE" \
    --output-dir "runs/${FORMAT}_${PROFILE}" \
    --epochs 1 \
    --batch-size 1 \
    --gradient-accumulation-steps 1 \
    --learning-rate 1e-5 \
    --weight-decay 0 \
    --max-grad-norm 1 \
    --deterministic \
    --trust-remote-code
done
```

LoDiQ-Pro is also the default when neither allocation option is provided.
Custom allocation studies use `--budget-percent` in `[0, 100]` instead of
`--profile`; the options cannot be combined.

The `final/` subdirectory contains the exported checkpoint. Calibration fixes
the quantization format, so training rejects a conflicting format override.

## 4. Structural validation

Run the release tests before long experiments:

```bash
pytest -q tests
```

For each completed run, check:

- `run_summary.json` reports the expected public profile and budget;
- only localized corrective master weights were trainable;
- `final/lodiq_packed.json` and `final/lodiq_packed.safetensors` both exist;
- the metadata format matches the calibrated format;
- localized width and group size agree with the calibration artifact;
- LoDiQ-Lite has no residual-compensated projection, LoDiQ-Pro respects the
  50% global residual budget, and LoDiQ-Max covers every eligible projection.

## 5. Evaluate the packed checkpoint

```bash
export CHECKPOINT="runs/${FORMAT}_pro/final"

lodiq eval-ppl \
  --model "$CHECKPOINT" \
  --dataset wikitext2 \
  --output "results/${FORMAT}_pro_wikitext2.json"

lodiq eval-lm \
  --model "$CHECKPOINT" \
  --data-root /path/to/lm_eval_hf \
  --batch-size auto \
  --max-batch-size 64 \
  --bootstrap-iters 0 \
  --output "results/${FORMAT}_pro_zero_shot.json"

lodiq eval-mmlu \
  --model "$CHECKPOINT" \
  --batch-size auto \
  --max-batch-size 2 \
  --output "results/${FORMAT}_pro_mmlu.json"
```

Use identical model revisions, dataset snapshots, prompts, batch settings, and
backend selection when comparing configurations. Smoke-test limits are useful
for interface validation but must not be mixed with formal evaluation results.

## Optional backend sources

Portable fake quantization is sufficient for calibration and distillation.
Optional CUDA/CUTLASS backend sources are retained in `lodiq/kernels/`; vLLM
integration source is retained in `lodiq/vllm_plugin/`. These integrations are
outside the release quickstart and do not change the artifact contract above.
