# Validation Status

This document separates measurements completed for the public artifact from
recommended thresholds for future regression testing. Datasets, model
checkpoints, logs, generated results, build directories, and compiled
extensions are excluded from the source repository.

## Completed packed-inference parity checks

The public implementation and a frozen reference implementation were run with
the same packed Qwen3-8B LoDiQ-Max MXFP4 checkpoint, inputs, and reference
backend. Both smoke tests matched exactly:

| Check | Reference | Public artifact | Absolute difference |
| --- | ---: | ---: | ---: |
| Compact-target KLD | 0.1530265361070633 | 0.1530265361070633 | 0.0 |
| WikiText-2 PPL, 8 blocks of 2,048 tokens | 8.51364982858568 | 8.51364982858568 | 0.0 |

These results establish parity for the tested packed MXFP4 reference-inference
path. The WikiText-2 result is a short smoke test, not the full-corpus result
reported in the paper.

The packed Qwen3-8B LoDiQ-Max NVFP4 checkpoint was also loaded independently
through the reference and public implementations. On the same four 32-token
inputs, all `4 x 32 x 151936` BF16 logits
were bit-exact: mean and maximum absolute differences were both `0.0`, and
top-1 token agreement was `100%`. This check exercises the complete packed
checkpoint loader and all 252 quantized linear projections rather than an
isolated linear layer.

The paper-aligned split training forward was also compared with the joined
fake-quantized linear reference over ten random seeds. MXFP4 outputs
were bit-exact for both localized-only and residual-compensated projections.
For NVFP4, the worst observed mean absolute difference was `5.86e-4`, the
maximum absolute difference was `7.8125e-3`, and cosine similarity remained
above `0.9999975`.

## Recommended regression tolerances

The following thresholds are recommended for deterministic comparisons that
use the same checkpoint, data, tokenization, batch construction, and backend:

| Quantity | Recommended tolerance |
| --- | ---: |
| Compact-target KLD | absolute difference at most `1e-4` |
| Short (8-block) WikiText-2 PPL | absolute difference at most `0.01` |
| Full WikiText-2 PPL | absolute difference at most `0.03` |
| Logits, mean absolute difference | at most `2e-3` |
| Logits, maximum absolute difference | at most `2e-2` |
| Top-1 token agreement | at least `99.9%` |

These are acceptance thresholds for subsequent validation runs, not additional
measurements completed for this release.

## CI scope

The GitHub Actions workflow exercises the portable CPU/reference paths. It pins
both LoDiQ backends to `reference`, excludes the optional vLLM integration test,
and relies on the existing CUDA guards to avoid native SM120 tests. This keeps
the default CI independent of a GPU, CUTLASS checkout, and prebuilt extension.

The four vLLM adapter contract tests also passed under the repository's vLLM
0.11 environment. These tests cover configuration and projection-level
metadata handling; they are not an end-to-end serving benchmark.

## Isolated SM120 native build

Both optional extensions were rebuilt from the release source in an isolated
temporary tree on an RTX 5090 (SM120) with PyTorch 2.8.0, CUDA 12.8, and
CUTLASS commit `ec8daf642d69fc31352ac6fa6e14a0de9019604b`. The complete suite
then reported 88 passed tests and four vLLM skips; the four vLLM adapter tests
passed separately in the vLLM 0.11 environment.

The MXFP4 native reorder/quantize path was bit-exact with the reference path
for residual widths 0 and 32, and native/reference GEMM outputs were bit-exact
for the tested widths. NVFP4 packed codes and blocked scales were bit-exact for
residual widths 0 and 128. Its native/reference GEMM cosine similarity exceeded
0.99999, with maximum absolute error `0.0078125`, for both tested widths.
Generated extensions were kept outside the release tree.

## Validation not claimed here

The checks above do not establish:

- equality of a complete distillation or optimizer trajectory;
- parity for the full WikiText-2 corpus or every downstream benchmark;
- exhaustive correctness or performance coverage of every native-kernel shape;
- end-to-end vLLM latency, throughput, tensor parallelism, or MoE execution.

Native kernels should be built and tested from a clean, isolated environment on
the intended SM120 hardware. The environment must not expose extension modules
from another editable checkout or stale `.so` files. Each native result should
be compared against the reference backend before publishing or packaging, and
compiled binaries should not be committed to the source release.
