# Artifact formats

LoDiQ writes three artifact classes: calibration records, compact teacher
caches, and packed model directories. JSON examples below omit long arrays.

## Calibration artifact

`lodiq calibrate` writes one JSON object with format identifier
`lodiq_grca_calibration_v1`.

```json
{
  "format": "lodiq_grca_calibration_v1",
  "model": "/path/to/model",
  "quant_format": "mxfp4",
  "group_size": 32,
  "top_k_channels": 128,
  "channel_localization": "propagated_impact",
  "calibration": {
    "data": "/path/to/c4.json.gz",
    "samples": 128,
    "seq_len": 2048,
    "seed": 42
  },
  "channel_records": {},
  "fisher_scores": {},
  "preview_policies": {}
}
```

Each `channel_records[linear_name]` contains:

| Field | Meaning |
|---|---|
| `perm` | final reorder indices after localization |
| `amax_order` | initial stable activation-amax order |
| `propagated_impact` | one localization score per original input channel |
| `head_channels` | original indices assigned to frozen region `H` |
| `selected_channels` | original indices assigned to selected region `T` |
| `localized_channels` | selected width `K` |

`fisher_scores` records the GRCA protocol and one entry per eligible linear.
Important per-linear fields are `rc_gain`, `rc_gain_std`, `rc_gain_se`,
`rc_conservative_gain`, and `rc_parameter_cost`. The artifact also records the
quantization format, group size, sample count, sequence length, scored token
count, seed, and full residual parameter cost.

## Allocation policy

`lodiq select` writes a JSON policy derived from the calibration artifact:

```json
{
  "method": "exact_01_knapsack_on_fisher_diagonal_gain",
  "profile": "LoDiQ-Pro",
  "budget_ratio": 0.5,
  "full_rc_parameter_cost": 0,
  "budget_requested_parameters": 0,
  "budget_effective_parameters": 0,
  "budget_used_parameters": 0,
  "selected_count": 0,
  "selected_rc_names": []
}
```

The zeroes above are placeholders. Parameter counts depend on the model.
Training recomputes the policy from the calibration artifact and requested
budget, so a separately written policy is primarily an auditable allocation
record.

## Compact teacher cache

The cache directory contains `train.pt`, `val.pt`, and `metadata.json`. Each
`.pt` file is a dictionary with `info` and `samples` keys. Newly written caches
use `cache_mode=topk_remainder`,
`cache_kind=structured_fullseq_topk_remainder`, and
`cache_format=lodiq_topk_remainder_v1`.

For each supervised sequence, a sample contains:

| Field | Dtype | Shape or meaning |
|---|---|---|
| `input_ids` | `int64` | `[1, sequence_length]` |
| `target_positions` | `int64` | `[supervised_tokens]` |
| `topk_indices` | `int32` | `[supervised_tokens, 16]` |
| `topk_remainder_log_probs` | `float16` | `[supervised_tokens, 17]` |
| `supervised_tokens` | integer | number of scored next-token positions |

The first 16 log-probabilities correspond to `topk_indices`. The final value is
the log-probability of the vocabulary remainder. The stored values are
unconditional probabilities under the full teacher vocabulary distribution.

Cache metadata records the teacher model, tokenizer formatting mode, sequence
limit, split policy, token counts, top-`K`, dtype, and build statistics.

## Run directory

`lodiq train` writes:

- `metrics.jsonl` with token-weighted train and validation losses;
- `run_summary.json` with the model, format, public profile, requested budget,
  selected residual projections, optimizer settings, and elapsed time;
- `final/`, the self-contained model directory.

## Packed model directory

A LoDiQ `final/` directory contains ordinary Hugging Face configuration and
tokenizer files plus:

| File | Purpose |
|---|---|
| `model.safetensors` | model tensors outside packed localized projections |
| `lodiq_packed.safetensors` | packed 4-bit codes, scales, and packed biases |
| `lodiq_packed.json` | format and per-projection layout metadata |

The metadata format is `lodiq_packed_mxfp4_v1`,
`lodiq_packed_nvfp4_v1`, or `lodiq_packed_int4_v1`. Each projection record
stores the packed-state key, input and output widths, localized width, group
size, quantization format, final reorder indices, residual-layout marker, and
optional bias key.

MXFP4 packed state uses `qweight` and `scales`. NVFP4 packed state uses
`qweight`, `block_scales`, and `global_scale`. INT4 packed state uses
low-nibble-first two's-complement `qweight` bytes and FP32 `scales`; weights
use codes in `[-8,7]`, activations use `[-7,7]`, groups contain 128 values, and
the zero point is zero. Loader validation rejects missing pairs, unsupported
format identifiers, and per-projection format mismatches. The INT4 runtime is
a portable correctness reference and is not supported by the native/vLLM path.

## Legacy compatibility names

Some internal identifiers are retained so existing experiment artifacts remain
loadable. They are not separate public methods.

| Internal identifier | Current meaning |
|---|---|
| `tail_only` | selected primary correction without residual compensation; used by LoDiQ-Lite and by unallocated projections in LoDiQ-Pro |
| `rc` | a projection with quantized residual compensation |
| `selected_rc_names` | projection names allocated residual compensation |
| `topk_tail` | compact top-`K` plus vocabulary-remainder target mode |
| `structured_fullseq_topk_tail` | legacy cache-kind identifier |
| `lodiq_topk_tail_v1` | serialized compact-cache format identifier |
| `topk_tail_log_probs` | 16 selected log-probabilities followed by one remainder log-probability when `K=16` |

These names are accepted only when reading old artifacts and are canonicalized
in memory to the current remainder terminology. In the legacy compact-cache
names, “tail” means the complement of the selected vocabulary tokens. It is
unrelated to the selected input-channel region. Old top-`K` caches that
renormalized only over selected tokens are rejected rather than silently
reinterpreted.
