from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from lodiq.backend.int4 import (
    INT4QuantLinear,
    int4_act_dequant,
    int4_act_quant,
    int4_weight_group_quant,
    pack_signed_int4,
    unpack_signed_int4,
)
from lodiq.export.packed import _pack_weight_state, _packed_weight
from lodiq.method import FakeQuantRCLinear
from lodiq.models.packed import (
    _make_int4_linear,
    _metadata_quant_format,
    attach_packed_checkpoint,
)
from lodiq.quantization import fake_quant_activation, fake_quant_weight, get_quant_format_spec


def _legacy_int4_qdq(x: torch.Tensor, *, weight: bool) -> torch.Tensor:
    groups = x.float().reshape(*x.shape[:-1], -1, 128)
    scales = (groups.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-12)
    minimum = -8 if weight else -7
    codes = (groups / scales).round().clamp(minimum, 7)
    return (codes * scales).reshape_as(x).to(x.dtype)


def test_int4_spec_is_group_128_with_fp32_scales():
    spec = get_quant_format_spec("int4")
    assert spec.weight_dtype == "int4"
    assert spec.activation_dtype == "int4"
    assert spec.group_size == 128
    assert spec.scale_fmt == "fp32"


def test_signed_int4_golden_bytes_are_low_nibble_first():
    values = torch.tensor([[-8, -7, -1, 0, 1, 7]], dtype=torch.int8)
    packed = pack_signed_int4(values)
    assert torch.equal(packed, torch.tensor([[0x98, 0x0F, 0x71]], dtype=torch.uint8))
    assert torch.equal(unpack_signed_int4(packed), values)


def test_int4_fake_qdq_matches_legacy_reference_and_ste():
    torch.manual_seed(3)
    activation = torch.randn(2, 256, requires_grad=True)
    weight = torch.randn(7, 256, requires_grad=True)
    activation_q = fake_quant_activation(activation, quant_format="int4")
    weight_q = fake_quant_weight(weight, quant_format="int4")
    torch.testing.assert_close(
        activation_q.detach(), _legacy_int4_qdq(activation.detach(), weight=False)
    )
    torch.testing.assert_close(
        weight_q.detach(), _legacy_int4_qdq(weight.detach(), weight=True)
    )
    (activation_q.square().mean() + weight_q.square().mean()).backward()
    assert activation.grad is not None and torch.isfinite(activation.grad).all()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()


def test_int4_activation_codes_use_symmetric_activation_range():
    x = torch.linspace(-10.0, 10.0, 128).reshape(1, 128)
    packed, scales = int4_act_quant(x)
    codes = unpack_signed_int4(packed)
    assert int(codes.min()) >= -7
    assert int(codes.max()) <= 7
    restored = int4_act_dequant(packed, scales, out_dtype=torch.float32)
    assert restored.shape == x.shape and torch.isfinite(restored).all()


def test_int4_packed_rtn_linear_cpu():
    torch.manual_seed(5)
    linear = torch.nn.Linear(256, 8, bias=True)
    packed = INT4QuantLinear.from_linear(linear)
    output = packed(torch.randn(2, 256))
    assert output.shape == (2, 8)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("candidate_type", ["tail_only", "rc"])
def test_int4_lodiq_export_runtime_matches_fake_quant_reference(candidate_type):
    torch.manual_seed(7)
    source = torch.nn.Linear(256, 8, bias=True, dtype=torch.bfloat16)
    module = FakeQuantRCLinear.from_linear(
        source,
        perm=torch.randperm(256),
        localized_channels=128,
        group_size=128,
        quant_format="int4",
        candidate_type=candidate_type,
    )
    weight = _packed_weight(module)
    qweight, scales = int4_weight_group_quant(weight)
    record = {
        "in_features": 256,
        "out_features": 8,
        "group_size": 128,
        "localized_channels": 128,
        "candidate_type": candidate_type,
        "perm": module.perm.tolist(),
        "has_bias": True,
    }
    runtime = _make_int4_linear(
        source,
        record,
        qweight,
        scales,
        lodiq_candidate=True,
        saved_bias=module.bias.detach(),
    )
    x = torch.randn(3, 256, dtype=torch.bfloat16)
    expected = module(x)
    actual = runtime(x)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=2e-2, atol=2e-2)


def test_int4_export_state_and_metadata_protocol(tmp_path):
    state: dict[str, torch.Tensor] = {}
    _pack_weight_state(
        state,
        "layer",
        torch.randn(8, 256),
        quant_format="int4",
        group_size=128,
    )
    assert state["layer.qweight"].shape == (8, 128)
    assert state["layer.qweight"].dtype == torch.uint8
    assert state["layer.scales"].shape == (8, 2)
    assert state["layer.scales"].dtype == torch.float32

    metadata = {"format": "lodiq_packed_int4_v1", "quant_format": "int4"}
    metadata_path = tmp_path / "lodiq_packed.json"
    metadata_path.write_text(json.dumps(metadata))
    assert _metadata_quant_format(metadata, "lodiq", metadata_path) == "int4"


def test_int4_checkpoint_reload_replaces_linear_and_runs(tmp_path):
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(256, 8, bias=True)

        def forward(self, x):
            return self.proj(x)

    torch.manual_seed(9)
    model = ToyModel()
    qweight, scales = int4_weight_group_quant(model.proj.weight.detach())
    state = {
        "proj.qweight": qweight.cpu(),
        "proj.scales": scales.cpu(),
        "proj.bias": model.proj.bias.detach().cpu(),
    }
    save_file(state, str(tmp_path / "lodiq_packed.safetensors"))
    metadata = {
        "format": "lodiq_packed_int4_v1",
        "quant_format": "int4",
        "modules": {
            "proj": {
                "key": "proj",
                "in_features": 256,
                "out_features": 8,
                "localized_channels": 128,
                "group_size": 128,
                "quant_format": "int4",
                "perm": list(range(256)),
                "candidate_type": "tail_only",
                "has_bias": True,
                "bias_key": "proj.bias",
            }
        },
    }
    (tmp_path / "lodiq_packed.json").write_text(json.dumps(metadata))

    assert attach_packed_checkpoint(model, tmp_path) == 1
    assert isinstance(model.proj, INT4QuantLinear)
    output = model(torch.randn(2, 256))
    assert output.shape == (2, 8)
    assert torch.isfinite(output).all()


def test_int4_rejects_noncanonical_group_size():
    with pytest.raises(ValueError, match="group_size=128"):
        fake_quant_activation(torch.randn(1, 128), quant_format="int4", group_size=64)
