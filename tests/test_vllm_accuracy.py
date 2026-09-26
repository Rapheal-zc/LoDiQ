from __future__ import annotations

import pytest
import torch


def test_hf_accuracy_config_uses_graphs_without_inductor():
    pytest.importorskip("vllm")

    from lodiq.vllm_plugin.accuracy import hf_accuracy_compilation_config
    from vllm.config import CUDAGraphMode

    config = hf_accuracy_compilation_config()
    assert config.level == 0
    assert config.cudagraph_mode == CUDAGraphMode.FULL


@pytest.mark.parametrize(
    "implementation", ["forward", "forward_native", "forward_cuda"]
)
def test_hf_rmsnorm_order_matches_transformers_reference(
    monkeypatch, implementation
):
    pytest.importorskip("vllm")
    monkeypatch.setenv("LODIQ_VLLM_HF_RMSNORM", "1")

    from lodiq.vllm_plugin.accuracy import maybe_enable_hf_rmsnorm_order
    from vllm.model_executor.layers.layernorm import RMSNorm

    assert maybe_enable_hf_rmsnorm_order()
    uses_cuda = implementation in {"forward", "forward_cuda"}
    if uses_cuda and not torch.cuda.is_available():
        pytest.skip("CUDA is required for the native vLLM RMSNorm kernel")

    device = "cuda" if uses_cuda else "cpu"
    norm = RMSNorm(16, eps=1.0e-6, dtype=torch.bfloat16).to(device)
    torch.manual_seed(7)
    x = torch.randn(3, 16, dtype=torch.bfloat16, device=device)
    residual = torch.randn(3, 16, dtype=torch.bfloat16, device=device)

    actual, actual_residual = getattr(norm, implementation)(x, residual)
    expected_residual = x + residual
    normalized = expected_residual.float()
    variance = normalized.pow(2).mean(dim=-1, keepdim=True)
    normalized = normalized * torch.rsqrt(variance + norm.variance_epsilon)
    expected = norm.weight * normalized.to(expected_residual.dtype)

    assert torch.equal(actual_residual, expected_residual)
    assert torch.equal(actual, expected)
