# Method-to-code map

This document maps the LoDiQ method described in the paper to the release
implementation. Symbols follow the paper: `H` is the frozen channel region,
`T` is the selected primary region, and `R` is the optional quantized residual
component.

## 1. Stable activation ordering

For each eligible linear projection, calibration collects

```text
a_j = max_t |X_tj|.
```

`lodiq.selection.activation_amax_permutation` returns a stable ascending sort
of these per-channel maxima. The reorder indices are applied to activation
channels and the corresponding weight columns. The implementation is invoked
by `lodiq.method.collect_activation_amax` and stored in each channel record as
`amax_order`.

Expected invariants:

- the reorder indices contain every input channel exactly once;
- equal amax values retain their original channel order;
- applying the same indices to activations and weight columns leaves the
  full-precision linear function unchanged.

## 2. Propagated-impact localization

Under the initial amax layout, LoDiQ computes the channel proxy

```text
phi_j = ||[X - Q(X)]_:,j||_2^2 ||Q(W)_:,j||_2^2.
```

`lodiq.method.collect_propagated_impact_scores` accumulates activation-residual
energy over the calibration sequences. The format-aware quantized weight-column
factor is applied by `lodiq.selection.quantization_impact_scores`.

`lodiq.method.build_channel_records` selects the top-`K` scores. A second
stable reorder moves those channels to the final `K` positions and preserves
the initial amax order within `H` and `T`. The final indices are stored as
`perm`, while `head_channels` and `selected_channels` make the partition
explicit.

Tests should verify the score formula, deterministic selection, stable order
within both partitions, group-size alignment, and identical activation/weight
column reordering.

## 3. Localized trainable weights

The training-time linear wrapper in `lodiq.method` realizes this dataflow. For
a localized width `K`, the original input width is partitioned as
`d = (d-K) + K`.

- `Q(W_H)` is materialized once and frozen.
- `W_T` is initialized from the reordered pretrained columns and retained as
  an FP32 master parameter.
- the selected activation component and `W_T` receive target-format fake
  quantization in the forward pass.
- the frozen and selected contributions are evaluated separately and summed.
- gradients still propagate through the frozen contribution to the module
  input, but no frozen model parameter is updated.

`lodiq.method.freeze_non_candidate_parameters` enforces the trainable-parameter
boundary. Relevant tests in `tests/test_method.py` check parameter dtypes,
trainability, input-gradient preservation, and numerical agreement between the
separate computation and its joined reference.

## 4. Quantized residual compensation

For an allocated projection, LoDiQ forms

```text
X_R = X_T - Q(X_T),    Q(X_R) = target-format quantization of X_R.
```

The residual master weight `W_R` is initialized as an independent copy of
`W_T`. It has separate storage and receives separate gradients. The training
output is

```text
Y_hat = Q(X_H) Q(W_H)^T
      + Q(X_T) Q(W_T)^T
      + Q(X_R) Q(W_R)^T.
```

Residual construction and the separate residual contribution are implemented
by the same training-time wrapper. Tests check independent initialization,
target-format quantization, and the expanded reduction width.

## 5. GRCA

Gradient-guided residual compensation allocation compares the zero-step base
candidate and the residual-compensated candidate for each eligible projection.
For calibration sequence `i` and projection `l`, the implementation measures

```text
Delta_i,l = ||g_i,l * e_i,l||_F^2 - ||g_i,l * e'_i,l||_F^2,
G_l       = mean_i(Delta_i,l) - std_i(Delta_i,l) / sqrt(N),
```

where `g_i,l` is the gradient of mean next-token negative log-likelihood with
respect to the full-precision projection output. `e_i,l` and `e'_i,l` are the
base and residual-compensated output perturbations.

`lodiq.method.collect_fisher_scores` collects these quantities. The residual
parameter cost is `K * d_out` for each projection.
`lodiq.method.allocate_grca` solves an exact cost-discretized 0-1 knapsack to
maximize the summed positive conservative gain under the requested global
parameter budget.

Allocation tests in `tests/test_method.py` cover the 0% and 100% endpoints,
budget feasibility, and a counterexample where exact allocation outperforms a
gain-density greedy rule.

## 6. Compact top-16+remainder KL

For every supervised token, the teacher cache stores:

- 16 teacher-selected vocabulary indices;
- the unconditional teacher log-probability of each selected token;
- one log-probability for the summed probability of every unselected token.

The student constructs the same 17-part vocabulary partition from its logits.
Training minimizes `KL(teacher || student)` on that partition. The top-16
probabilities are not renormalized, so the remainder bin preserves the omitted
probability mass.

The cache builder is `scripts/build_cache.py`. The partition and KL functions
live in `lodiq.training.compact_kl` and are called through
`lodiq.training.losses.batch_loss`. Tests verify agreement with the exact
coarsened full-vocabulary distribution, sensitivity to changed remainder mass,
cache dtypes, and chunk invariance.

## 7. Target-format fake quantization

`lodiq.quantization` dispatches weight and activation fake quantization to the
selected format:

| Format | Element format | Group size | Scale representation |
|---|---|---:|---|
| MXFP4 | E2M1 | 32 | E8M0 block scale |
| NVFP4 | E2M1 | 16 | E4M3 block scale and tensor scale |
| INT4 | signed symmetric integer | 128 | FP32 block scale, zero point 0 |

The frozen block is quantized once. FP32 master corrective weights and student
activations are fake-quantized during training, with straight-through
estimators for corrective-weight optimization.

## 8. Packed export and inference

`lodiq.export.packed.export_packed_lodiq` constructs a single logical weight
matrix for each localized projection. Base projections retain width `d`.
Residual-compensated projections use width `d+K`, with selected primary and
residual groups interleaved before packing.

The exporter writes packed codes, format-specific scales, the final reorder
indices, and the per-projection layout metadata. `lodiq.models.packed` restores
the corresponding packed runtime modules. There is no separately loaded
high-precision correction matrix and no auxiliary residual GEMM after export.

Tests in `tests/test_method.py`, `tests/test_quantization.py`,
`tests/test_int4.py`, and `tests/test_checkpoint.py` cover interleaving,
expected reduction width, format-specific group sizes, CPU reference
execution, INT4 nibble order, and strict checkpoint recognition.

## 9. Public configurations

| Configuration | Allocation rule |
|---|---|
| LoDiQ-Lite | no projection receives residual compensation |
| LoDiQ-Pro | GRCA allocates 50% of the full residual-parameter budget |
| LoDiQ-Max | every eligible projection receives residual compensation |

All configurations train the selected primary weights. The residual budget
changes only the presence of `W_R` across projections.
