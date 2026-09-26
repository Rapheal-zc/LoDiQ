# LoDiQ vLLM plugin

This out-of-tree adapter preserves LoDiQ's per-projection reorder indices and residual
representation when loading a packed checkpoint into vLLM.  It is intentionally
limited to one GPU in its first revision. Both MXFP4 and NVFP4 packed
checkpoints are recognized. Tensor parallelism and MoE are rejected rather
than silently changing checkpoint semantics.

## Convert a checkpoint

```bash
python -m lodiq.vllm_plugin.convert_checkpoint /path/to/lodiq-packed /path/to/lodiq-vllm
```

The conversion copies the source directory without modifying it, renames the
packed tensors into vLLM's loader namespace, and writes `lodiq_vllm.json`.

## Load in vLLM

```python
import lodiq.vllm_plugin  # registers quantization="lodiq"
from vllm import LLM

llm = LLM(model="/path/to/lodiq-vllm", quantization="lodiq", dtype="bfloat16")
```

The adapter invokes format-specific activation reordering, residual
construction, quantization, and packed GEMM for every localized linear projection. Fused
QKV and gate/up containers retain each source projection's own reorder and
scale metadata.
