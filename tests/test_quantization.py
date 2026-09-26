import pytest
import torch

from lodiq.backend.e8m0 import decode_e8m0, encode_e8m0, fp32_scales_to_e8m0
from lodiq.backend.fp4 import (
    fp4_weight_group_quant,
    nvfp4_scales_to_blocked,
    nvfp4_weight_group_dequant,
    nvfp4_weight_group_quant,
    quantize_to_fp4_e2m1,
    quantize_to_fp4_e2m1_lower_ties,
)
from lodiq.backend.mxfp4 import MXFP4QuantLinear, RCMXFP4Linear, mxfp4_scales_to_cutlass
from lodiq.backend.nvfp4 import NVFP4QuantLinear
from lodiq.quantization import fake_quant_activation, fake_quant_weight


def test_e8m0_round_trip_is_power_of_two():
    values = torch.tensor([0.125, 1.0, 3.0, 64.0], dtype=torch.float32)
    assert torch.equal(decode_e8m0(encode_e8m0(values)), torch.tensor([0.125, 1.0, 4.0, 64.0]))


def test_mxfp4_fake_qdq_shapes_and_finite():
    x = torch.randn(2, 64, dtype=torch.float32)
    w = torch.randn(8, 64, dtype=torch.float32)
    assert fake_quant_activation(x).shape == x.shape
    assert fake_quant_weight(w).shape == w.shape
    assert torch.isfinite(fake_quant_activation(x)).all()


def test_mxfp4_inference_midpoints_use_paper_tie_rule():
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    lower_ties = quantize_to_fp4_e2m1_lower_ties(midpoints)
    nearest_even = quantize_to_fp4_e2m1(midpoints)
    assert torch.equal(lower_ties, torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.uint8))
    assert torch.equal(nearest_even, torch.tensor([0, 2, 2, 4, 4, 6, 6, 7], dtype=torch.uint8))


def test_packed_mxfp4_linear_cpu():
    linear = torch.nn.Linear(64, 8, bias=True)
    packed = MXFP4QuantLinear.from_linear(linear)
    out = packed(torch.randn(2, 64))
    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()

def test_mxfp4_scales_to_cutlass_matches_sm120_blocked_layout():
    # One 128-row, four-group tile exposes CUTLASS' 32x4 scale swizzle.
    scales = torch.arange(128 * 4, dtype=torch.uint8).view(128, 4)
    expected = scales.view(1, 128, 1, 4).permute(0, 2, 1, 3)
    expected = expected.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()
    assert torch.equal(mxfp4_scales_to_cutlass(scales), expected)


def test_mxfp4_scales_to_cutlass_pads_predicated_lanes():
    scales = torch.tensor([[120]], dtype=torch.uint8)
    packed = mxfp4_scales_to_cutlass(scales)
    assert packed.numel() == 128 * 4
    assert 120 in packed
    assert (packed == 127).any()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires a compiled SM120 CUTLASS extension",
)
@pytest.mark.parametrize("residual_features", [0, 32])
def test_cutlass_fused_reorder_matches_portable_reference(residual_features):
    try:
        from lodiq import _lodiq_mxfp4_cutlass
    except ImportError:
        pytest.skip("CUTLASS extension is not built")

    torch.manual_seed(11)
    source = torch.nn.Linear(64, 32, bias=False, dtype=torch.bfloat16, device="cuda")
    layer = RCMXFP4Linear.from_linear(
        source,
        perm=torch.randperm(64, device="cuda"),
        localized_channels=residual_features,
    )
    x = torch.randn(3, 64, dtype=torch.bfloat16, device="cuda")
    expected_packed, expected_scales = layer._augment_activation_quantized_reference(x)
    actual_packed, actual_scales = _lodiq_mxfp4_cutlass.reorder_quantize(
        x.contiguous(), layer.perm.to(torch.int32).contiguous(), residual_features
    )
    assert torch.equal(actual_packed, expected_packed)
    assert torch.equal(actual_scales, mxfp4_scales_to_cutlass(expected_scales))


def test_nvfp4_fake_qdq_and_ste():
    x = torch.randn(2, 64, dtype=torch.float32, requires_grad=True)
    w = torch.randn(8, 64, dtype=torch.float32, requires_grad=True)
    x_q = fake_quant_activation(x, quant_format="nvfp4")
    w_q = fake_quant_weight(w, quant_format="nvfp4")
    assert x_q.shape == x.shape and w_q.shape == w.shape
    assert torch.isfinite(x_q).all() and torch.isfinite(w_q).all()
    x_q.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_packed_nvfp4_linear_cpu():
    linear = torch.nn.Linear(64, 8, bias=True)
    packed = NVFP4QuantLinear.from_linear(linear)
    out = packed(torch.randn(2, 64))
    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires a compiled SM120 NVFP4 extension",
)
@pytest.mark.parametrize("residual_features", [0, 128])
def test_nvfp4_fused_reorder_matches_portable_reference(residual_features):
    try:
        from lodiq import _lodiq_nvfp4
    except ImportError:
        pytest.skip("NVFP4 extension is not built")

    torch.manual_seed(17)
    width = 512
    x = torch.randn(7, width, dtype=torch.bfloat16, device="cuda")
    perm = torch.randperm(width, device="cuda")
    alpha = (_lodiq_nvfp4.compute_global_amax(x) / 2688.0).clamp_min(1.0e-8)
    actual_packed, actual_scales = _lodiq_nvfp4.reorder_quantize_x_scaled(
        x, perm.to(torch.int16).contiguous(), residual_features, alpha
    )

    normalized = (x.index_select(1, perm).float() / alpha).to(torch.bfloat16)
    primary, primary_scales, _ = nvfp4_weight_group_quant(
        normalized, global_scale=torch.ones_like(alpha)
    )
    if residual_features:
        split = width - residual_features
        primary_dequant = nvfp4_weight_group_dequant(
            primary, primary_scales, torch.ones_like(alpha)
        )
        residual, residual_scales, _ = nvfp4_weight_group_quant(
            (normalized[:, split:] - primary_dequant[:, split:]).to(torch.bfloat16),
            global_scale=torch.ones_like(alpha),
        )
        primary_tail = primary[:, split // 2 :].unflatten(1, (-1, 8))
        residual_tail = residual.unflatten(1, (-1, 8))
        expected_packed = torch.cat(
            (primary[:, : split // 2], torch.stack((primary_tail, residual_tail), dim=2).flatten(1)),
            dim=1,
        )
        primary_scale_tail = primary_scales[:, split // 16 :]
        expected_scale_matrix = torch.cat(
            (
                primary_scales[:, : split // 16],
                torch.stack((primary_scale_tail, residual_scales), dim=2).flatten(1),
            ),
            dim=1,
        )
    else:
        expected_packed = primary
        expected_scale_matrix = primary_scales

    expected_scales = nvfp4_scales_to_blocked(expected_scale_matrix).view(torch.uint8)
    assert torch.equal(actual_packed, expected_packed)
    assert torch.equal(actual_scales, expected_scales)
