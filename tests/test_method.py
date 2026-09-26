from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from lodiq.export.packed import _packed_weight
from lodiq.method import (
    FakeQuantRCLinear,
    allocate_grca,
    freeze_non_candidate_parameters,
)
from lodiq.backend.fp4 import compute_nvfp4_global_scale
from lodiq.quantization import fake_quant_activation, fake_quant_weight


def _scores():
    return {"linears": [
        {"name": "a", "rc_parameter_cost": 10, "rc_conservative_gain": 5.0},
        {"name": "b", "rc_parameter_cost": 20, "rc_conservative_gain": 6.0},
        {"name": "c", "rc_parameter_cost": 10, "rc_conservative_gain": 1.0},
    ]}


def test_exact_policy_supports_zero_and_full_budget():
    lite = allocate_grca(_scores(), budget_ratio=0.0)
    maximum = allocate_grca(_scores(), budget_ratio=1.0)
    assert lite["selected_rc_names"] == [] and lite["profile"] == "LoDiQ-Lite"
    assert maximum["selected_rc_names"] == ["a", "b", "c"] and maximum["profile"] == "LoDiQ-Max"


def test_exact_policy_uses_available_budget():
    policy = allocate_grca(_scores(), budget_ratio=0.5)
    assert policy["selected_rc_names"] == ["b"]
    assert policy["budget_used_parameters"] == 20
    assert policy["profile"] == "LoDiQ-Pro"


def test_exact_policy_beats_gain_density_greedy_counterexample():
    scores = {"linears": [
        {"name": "a", "rc_parameter_cost": 4, "rc_conservative_gain": 5.0},
        {"name": "b", "rc_parameter_cost": 3, "rc_conservative_gain": 4.0},
        {"name": "c", "rc_parameter_cost": 3, "rc_conservative_gain": 4.0},
    ]}
    policy = allocate_grca(scores, budget_ratio=0.6)
    assert policy["budget_requested_parameters"] == 6
    assert policy["selected_rc_names"] == ["b", "c"]
    assert policy["objective_conservative_gain"] == 8.0


def test_rc_linear_forward():
    source = torch.nn.Linear(64, 8)
    module = FakeQuantRCLinear.from_linear(
        source,
        perm=torch.arange(64),
        localized_channels=32,
        candidate_type="rc",
    )
    out = module(torch.randn(2, 64))
    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    ("candidate_type", "expected_trainable_names"),
    [
        ("tail_only", {"primary_weight"}),
        ("rc", {"primary_weight", "residual_weight"}),
    ],
)
def test_only_corrective_fp32_master_parameters_are_trainable(
    candidate_type,
    expected_trainable_names,
):
    source = torch.nn.Linear(128, 16, bias=True, dtype=torch.bfloat16)
    module = FakeQuantRCLinear.from_linear(
        source,
        perm=torch.randperm(128),
        localized_channels=32,
        candidate_type=candidate_type,
    )

    trainable_count = freeze_non_candidate_parameters(module)
    trainable = {name for name, parameter in module.named_parameters() if parameter.requires_grad}

    assert trainable == expected_trainable_names
    assert trainable_count == sum(
        parameter.numel()
        for name, parameter in module.named_parameters()
        if name in expected_trainable_names
    )
    assert module.weight.dtype == torch.bfloat16
    assert not module.weight.requires_grad
    if module.bias is not None:
        assert module.bias.dtype == torch.bfloat16
        assert not module.bias.requires_grad
    assert module.primary_weight.dtype == torch.float32
    if candidate_type == "rc":
        assert module.residual_weight.dtype == torch.float32


@pytest.mark.parametrize("candidate_type", ["tail_only", "rc"])
def test_frozen_path_preserves_input_gradient(candidate_type):
    torch.manual_seed(11)
    source = torch.nn.Linear(128, 16, bias=False, dtype=torch.bfloat16)
    module = FakeQuantRCLinear.from_linear(
        source,
        perm=torch.randperm(128),
        localized_channels=32,
        candidate_type=candidate_type,
    )
    freeze_non_candidate_parameters(module)
    x = torch.randn(3, 128, dtype=torch.bfloat16, requires_grad=True)

    module(x).float().square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad).item() > 0
    assert module.weight.grad is None
    assert module.primary_weight.grad is not None
    if candidate_type == "rc":
        assert module.residual_weight.grad is not None


def test_residual_weight_copies_primary_initialization_without_sharing_storage():
    torch.manual_seed(13)
    source = torch.nn.Linear(64, 8, bias=False, dtype=torch.bfloat16)
    module = FakeQuantRCLinear.from_linear(
        source,
        perm=torch.randperm(64),
        localized_channels=32,
        candidate_type="rc",
    )

    assert torch.equal(module.primary_weight, module.residual_weight)
    assert module.primary_weight.data_ptr() != module.residual_weight.data_ptr()
    with torch.no_grad():
        module.primary_weight[0, 0].add_(1.0)
    assert not torch.equal(module.primary_weight, module.residual_weight)


def _legacy_joined_forward(module: FakeQuantRCLinear, x: torch.Tensor) -> torch.Tensor:
    """Reference the pre-release whole-matrix fake-QDQ implementation."""
    x_perm = x.index_select(-1, module.perm)
    activation_global_scale = (
        compute_nvfp4_global_scale(x_perm)
        if module.quant_format == "nvfp4"
        else None
    )
    primary = fake_quant_activation(
        x_perm,
        quant_format=module.quant_format,
        group_size=module.group_size,
        out_dtype=x.dtype,
        ste=module.ste,
        global_scale=activation_global_scale,
    )
    weight_perm = module.weight.index_select(1, module.perm)

    if module.candidate_type == "tail_only":
        activation = primary
        weight = torch.cat(
            (weight_perm[:, : module.split], module.primary_weight), dim=1
        )
    else:
        residual = fake_quant_activation(
            x_perm[..., module.split :] - primary[..., module.split :],
            quant_format=module.quant_format,
            group_size=module.group_size,
            out_dtype=x.dtype,
            ste=module.ste,
            global_scale=activation_global_scale,
        )
        activation_tail = torch.stack(
            (
                primary[..., module.split :].unflatten(
                    -1, (-1, module.group_size)
                ),
                residual.unflatten(-1, (-1, module.group_size)),
            ),
            dim=-2,
        ).flatten(-3)
        activation = torch.cat(
            (primary[..., : module.split], activation_tail), dim=-1
        )
        weight_tail = torch.stack(
            (
                module.primary_weight.unflatten(1, (-1, module.group_size)),
                module.residual_weight.unflatten(1, (-1, module.group_size)),
            ),
            dim=2,
        ).flatten(1)
        weight = torch.cat((weight_perm[:, : module.split], weight_tail), dim=1)

    weight_q = fake_quant_weight(
        weight,
        quant_format=module.quant_format,
        group_size=module.group_size,
        out_dtype=weight.dtype,
        ste=module.ste,
    )
    bias = None if module.bias is None else module.bias.float()
    return F.linear(activation.float(), weight_q.float(), bias).to(x.dtype)


@pytest.mark.parametrize(
    ("quant_format", "group_size", "in_features", "localized_channels"),
    [
        ("mxfp4", 32, 128, 32),
        ("nvfp4", 16, 128, 32),
        ("int4", 128, 256, 128),
    ],
)
@pytest.mark.parametrize("candidate_type", ["tail_only", "rc"])
def test_split_forward_matches_legacy_joined_reference(
    quant_format,
    group_size,
    in_features,
    localized_channels,
    candidate_type,
):
    torch.manual_seed(17)
    source = torch.nn.Linear(in_features, 24, bias=True, dtype=torch.bfloat16)
    module = FakeQuantRCLinear.from_linear(
        source,
        perm=torch.randperm(in_features),
        localized_channels=localized_channels,
        group_size=group_size,
        quant_format=quant_format,
        candidate_type=candidate_type,
    )
    x = torch.randn(4, in_features, dtype=torch.bfloat16)

    expected = _legacy_joined_forward(module, x)
    with patch("lodiq.method.F.linear", wraps=F.linear) as linear_spy, patch(
        "lodiq.method.fake_quant_weight", wraps=fake_quant_weight
    ) as weight_q_spy:
        actual = module(x)

    # Training must evaluate the immutable low-bit head separately from the
    # FP32-master corrective block, rather than rebuilding one joined matrix.
    assert linear_spy.call_count >= 2
    qdq_widths = [call.args[0].shape[-1] for call in weight_q_spy.call_args_list]
    assert qdq_widths
    assert max(qdq_widths) <= (
        module.localized_channels
        if candidate_type == "tail_only"
        else 2 * module.localized_channels
    )
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=2e-2, atol=2e-2
    )


def test_rc_packed_tail_interleaves_primary_and_residual_groups():
    source = torch.nn.Linear(64, 1, bias=False)
    module = FakeQuantRCLinear.from_linear(
        source,
        perm=torch.arange(64),
        localized_channels=64,
        candidate_type="rc",
    )
    with torch.no_grad():
        module.primary_weight[:, :32].fill_(1.0)
        module.primary_weight[:, 32:].fill_(2.0)
        module.residual_weight[:, :32].fill_(3.0)
        module.residual_weight[:, 32:].fill_(4.0)
    packed = _packed_weight(module)
    expected = torch.cat(
        [
            torch.full((1, 32), 1.0),
            torch.full((1, 32), 3.0),
            torch.full((1, 32), 2.0),
            torch.full((1, 32), 4.0),
        ],
        dim=1,
    )
    assert torch.equal(packed, expected)


@pytest.mark.parametrize(
    ("candidate_type", "expected_width"),
    [("tail_only", 96), ("rc", 128)],
)
def test_packed_export_has_expected_reduction_width(candidate_type, expected_width):
    source = torch.nn.Linear(96, 2, bias=False)
    module = FakeQuantRCLinear.from_linear(
        source,
        perm=torch.arange(96),
        localized_channels=32,
        candidate_type=candidate_type,
    )

    packed = _packed_weight(module)

    assert packed.shape == (2, expected_width)
    torch.testing.assert_close(
        packed[:, : module.split], source.weight[:, : module.split].float()
    )


def test_nvfp4_rc_linear_uses_group_sixteen():
    source = torch.nn.Linear(64, 8)
    module = FakeQuantRCLinear.from_linear(
        source,
        perm=torch.arange(64),
        localized_channels=16,
        group_size=16,
        quant_format="nvfp4",
        candidate_type="rc",
    )
    out = module(torch.randn(2, 64))
    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()


def test_int4_rc_linear_uses_group_128():
    source = torch.nn.Linear(256, 8)
    module = FakeQuantRCLinear.from_linear(
        source,
        perm=torch.arange(256),
        localized_channels=128,
        group_size=128,
        quant_format="int4",
        candidate_type="rc",
    )
    out = module(torch.randn(2, 256))
    assert out.shape == (2, 8)
    assert torch.isfinite(out).all()
