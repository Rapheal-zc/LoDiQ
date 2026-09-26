from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from .quantization import (
    MXFP4_GROUP_SIZE,
    fake_quant_activation,
    fake_quant_weight,
    get_quant_format_spec,
)
from .backend.fp4 import compute_nvfp4_global_scale
from .models.compat import is_moonlight_model, is_moonlight_synthetic_split_kv_name
from .selection import (
    activation_amax_permutation,
    quantization_impact_scores,
    stable_score_tail_permutation,
)


@dataclass(frozen=True)
class InjectionReport:
    replaced: int
    skipped: dict[str, str]
    channel_records: dict[str, dict[str, object]]


def _matches(name: str, patterns: Iterable[str] | None) -> bool:
    if patterns is None:
        return True
    return any(re.search(pattern, name) for pattern in patterns)


def _validate_localization(
    *,
    in_features: int,
    localized_channels: int,
    group_size: int,
) -> int:
    s = min(int(localized_channels), int(in_features))
    if s <= 0:
        raise ValueError(f"localized_channels must be positive, got {localized_channels}")
    if s % group_size != 0:
        raise ValueError(f"localized_channels={s} must be divisible by group_size={group_size}")
    return s


def _select_channel_record(
    *,
    in_features: int,
    activation_amax: torch.Tensor,
    score: torch.Tensor,
    localized_channels: int,
    group_size: int,
) -> dict[str, object]:
    s = _validate_localization(
        in_features=in_features,
        localized_channels=localized_channels,
        group_size=group_size,
    )
    base_perm = activation_amax_permutation(activation_amax.detach().cpu().float())
    score = score.detach().cpu().float()
    if score.dim() != 1 or score.numel() != in_features:
        raise ValueError(f"score must have {in_features} entries, got shape={tuple(score.shape)}")
    final_perm = stable_score_tail_permutation(base_perm, score, s)
    split = in_features - s
    return {
        "perm": final_perm,
        "amax_order": base_perm,
        "propagated_impact": score,
        "head_channels": final_perm[:split],
        "selected_channels": final_perm[split:],
        "localized_channels": s,
    }



def _calibration_batches(
    tokenizer,
    *,
    calib_set: str,
    n_samples: int,
    seq_len: int,
    seed: int,
):
    from lodiq.data.calibration import load_calibration_batches

    return load_calibration_batches(
        tokenizer,
        calib_set,
        n_samples=n_samples,
        seq_len=seq_len,
        seed=seed,
    )


def collect_activation_amax(
    model: nn.Module,
    tokenizer,
    *,
    calib_set: str,
    n_samples: int,
    seq_len: int,
    seed: int,
    input_device: torch.device,
    include: Iterable[str] | None,
    exclude: Iterable[str] | None,
    group_size: int = MXFP4_GROUP_SIZE,
) -> dict[str, torch.Tensor]:
    """Collect per-input-channel activation maxima for impact localization."""
    dataloader = _calibration_batches(
        tokenizer,
        calib_set=calib_set,
        n_samples=n_samples,
        seq_len=seq_len,
        seed=seed,
    )

    amax_by_name: dict[str, torch.Tensor] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def hook_fn(name: str, module: nn.Linear, inputs, output) -> None:
        del module, output
        x = inputs[0] if isinstance(inputs, tuple) else inputs
        if x.numel() == 0:
            return
        x_abs = x.detach().abs().reshape(-1, x.shape[-1])
        pc = x_abs.amax(0).to(device="cpu", dtype=torch.float32)
        if name in amax_by_name:
            amax_by_name[name] = torch.maximum(amax_by_name[name], pc)
        else:
            amax_by_name[name] = pc

    skipped: dict[str, str] = {}
    skip_moonlight_split_kv = is_moonlight_model(model)
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if skip_moonlight_split_kv and is_moonlight_synthetic_split_kv_name(name):
            skipped[name] = "moonlight synthetic split-kv not in forward"
            continue
        if not _matches(name, include):
            skipped[name] = "not included"
            continue
        if exclude is not None and _matches(name, exclude):
            skipped[name] = "excluded"
            continue
        if module.in_features % group_size != 0:
            skipped[name] = f"in_features not divisible by group_size={group_size}"
            continue
        hooks.append(module.register_forward_hook(lambda m, i, o, n=name: hook_fn(n, m, i, o)))

    if not hooks:
        raise RuntimeError("No nn.Linear modules were eligible for rc calibration.")

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for input_ids in dataloader:
                input_ids = input_ids.to(input_device)
                attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for handle in hooks:
            handle.remove()
        if was_training:
            model.train()

    return amax_by_name


def collect_propagated_impact_scores(
    model: nn.Module,
    tokenizer,
    amax_by_name: dict[str, torch.Tensor],
    *,
    calib_set: str,
    n_samples: int,
    seq_len: int,
    seed: int,
    input_device: torch.device,
    include: Iterable[str] | None,
    exclude: Iterable[str] | None,
    group_size: int = MXFP4_GROUP_SIZE,
    quant_format: str = "mxfp4",
) -> dict[str, torch.Tensor]:
    """Estimate propagated output impact for every input channel."""
    dataloader = _calibration_batches(
        tokenizer,
        calib_set=calib_set,
        n_samples=n_samples,
        seq_len=seq_len,
        seed=seed,
    )
    base_perm_by_name = {
        name: activation_amax_permutation(amax.detach().cpu().float())
        for name, amax in amax_by_name.items()
    }

    activation_residual_l2_by_name: dict[str, torch.Tensor] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []
    modules = dict(model.named_modules())

    def hook_fn(name: str, module: nn.Linear, inputs, output) -> None:
        del output
        perm_cpu = base_perm_by_name.get(name)
        if perm_cpu is None:
            return
        x = inputs[0] if isinstance(inputs, tuple) else inputs
        if x.numel() == 0:
            return
        perm = perm_cpu.to(device=x.device, dtype=torch.long)
        x_flat = x.detach().reshape(-1, x.shape[-1])
        x_perm = x_flat.index_select(-1, perm)
        x_perm_q = fake_quant_activation(
            x_perm,
            quant_format=quant_format,
            group_size=group_size,
            out_dtype=x_perm.dtype,
            ste=False,
        )
        pc_perm = (x_perm - x_perm_q).float().square().sum(0).to(device="cpu", dtype=torch.float32)
        pc = torch.zeros(module.in_features, dtype=torch.float32)
        pc[perm_cpu] = pc_perm
        if name in activation_residual_l2_by_name:
            activation_residual_l2_by_name[name] = activation_residual_l2_by_name[name] + pc
        else:
            activation_residual_l2_by_name[name] = pc

    skipped: dict[str, str] = {}
    skip_moonlight_split_kv = is_moonlight_model(model)
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if skip_moonlight_split_kv and is_moonlight_synthetic_split_kv_name(name):
            skipped[name] = "moonlight synthetic split-kv not in forward"
            continue
        if name not in base_perm_by_name:
            skipped[name] = "no activation_amax record"
            continue
        if not _matches(name, include):
            skipped[name] = "not included"
            continue
        if exclude is not None and _matches(name, exclude):
            skipped[name] = "excluded"
            continue
        if module.in_features % group_size != 0:
            skipped[name] = f"in_features not divisible by group_size={group_size}"
            continue
        hooks.append(module.register_forward_hook(lambda m, i, o, n=name: hook_fn(n, m, i, o)))

    if not hooks:
        raise RuntimeError("No nn.Linear modules were eligible for rc calibration.")

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for input_ids in dataloader:
                input_ids = input_ids.to(input_device)
                attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for handle in hooks:
            handle.remove()
        if was_training:
            model.train()

    scores_by_name: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, activation_residual_l2 in activation_residual_l2_by_name.items():
            module = modules.get(name)
            if not isinstance(module, nn.Linear):
                continue
            base_permutation = base_perm_by_name[name]
            scores_by_name[name] = quantization_impact_scores(
                module.weight,
                activation_residual_l2,
                base_permutation,
                group_size=group_size,
                quant_format=quant_format,
            )
    return scores_by_name


def _static_candidate_linear(
    linear: nn.Linear,
    x: torch.Tensor,
    *,
    record: dict[str, object],
    group_size: int,
    quant_format: str,
    rc: bool,
    fp32_accum: bool,
) -> torch.Tensor:
    """Apply one zero-step candidate to an FP Linear during GRCA scoring."""
    localized_channels = int(record["localized_channels"])
    perm = torch.as_tensor(record["perm"], device=x.device, dtype=torch.long)
    if perm.numel() != linear.in_features:
        raise ValueError(f"channel record has {perm.numel()} entries for a {linear.in_features}-input Linear")
    if localized_channels <= 0 or localized_channels > linear.in_features or localized_channels % group_size != 0:
        raise ValueError(f"Invalid localized_channels={localized_channels} for a {linear.in_features}-input Linear")

    act_dtype = x.dtype
    split = linear.in_features - localized_channels
    x_perm = x.index_select(-1, perm)
    activation_global_scale = compute_nvfp4_global_scale(x_perm) if quant_format == "nvfp4" else None
    x_q = fake_quant_activation(
        x_perm,
        quant_format=quant_format,
        group_size=group_size,
        out_dtype=act_dtype,
        ste=False,
        global_scale=activation_global_scale,
    )
    w_perm = linear.weight.detach().index_select(1, perm)

    if rc:
        residual_q = fake_quant_activation(
            x_perm[..., split:] - x_q[..., split:],
            quant_format=quant_format,
            group_size=group_size,
            out_dtype=act_dtype,
            ste=False,
            global_scale=activation_global_scale,
        )
        x_tail = torch.stack(
            (
                x_q[..., split:].unflatten(-1, (-1, group_size)),
                residual_q.unflatten(-1, (-1, group_size)),
            ),
            dim=-2,
        ).flatten(-3)
        localized_weight = w_perm[:, split:]
        w_tail = torch.stack(
            (
                localized_weight.unflatten(1, (-1, group_size)),
                localized_weight.unflatten(1, (-1, group_size)),
            ),
            dim=2,
        ).flatten(1)
        x_q = torch.cat((x_q[..., :split], x_tail), dim=-1)
        w_perm = torch.cat((w_perm[:, :split], w_tail), dim=1)

    w_q = fake_quant_weight(
        w_perm,
        quant_format=quant_format,
        group_size=group_size,
        out_dtype=w_perm.dtype,
        ste=False,
    )
    if fp32_accum:
        bias = None if linear.bias is None else linear.bias.detach().float()
        return F.linear(x_q.float(), w_q.float(), bias).to(act_dtype)
    if w_q.dtype != x_q.dtype:
        w_q = w_q.to(x_q.dtype)
    bias = None if linear.bias is None else linear.bias.detach().to(x_q.dtype)
    return F.linear(x_q, w_q, bias)


def _projection_name(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def collect_fisher_scores(
    model: nn.Module,
    tokenizer,
    channel_records: dict[str, dict[str, object]],
    *,
    calib_set: str,
    n_samples: int,
    seq_len: int,
    score_tokens: int,
    seed: int,
    input_device: torch.device,
    group_size: int = MXFP4_GROUP_SIZE,
    quant_format: str = "mxfp4",
    fp32_accum: bool = True,
    confidence_z: float = 1.0,
) -> dict[str, object]:
    """Score Tail-only versus RC candidates with a Fisher-diagonal proxy.

    The source model remains FP. For each eligible Linear we compare the output
    perturbations from the two zero-step candidates, weighted by the gradient
    of calibration next-token NLL with respect to that Linear's FP output.
    No model parameters are updated.
    """
    if not channel_records:
        raise ValueError("GRCA scoring requires non-empty channel_records")
    if n_samples < 1 or seq_len < 2 or score_tokens < 1:
        raise ValueError("n_samples, seq_len, and score_tokens must be positive (seq_len >= 2)")
    if confidence_z < 0.0:
        raise ValueError("confidence_z must be non-negative")

    dataloader = _calibration_batches(
        tokenizer,
        calib_set=calib_set,
        n_samples=n_samples,
        seq_len=seq_len,
        seed=seed,
    )
    samples = [input_ids.to(input_device) for input_ids in dataloader]
    if not samples:
        raise RuntimeError("GRCA scoring received no calibration samples")

    modules = dict(model.named_modules())
    eligible: dict[str, tuple[nn.Linear, dict[str, object]]] = {}
    for name, record in sorted(channel_records.items()):
        module = modules.get(name)
        if isinstance(module, nn.Linear):
            eligible[name] = (module, record)
    if not eligible:
        raise RuntimeError("GRCA scoring found no calibrated nn.Linear modules")

    sums = {candidate: {name: 0.0 for name in eligible} for candidate in ("tail_only", "rc")}
    gain_sum = {name: 0.0 for name in eligible}
    gain_sq_sum = {name: 0.0 for name in eligible}
    state: dict[str, object] = {"active": False, "rc": False, "scores": {}}
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def forward_hook(name: str, module: nn.Linear, inputs, output) -> None:
        if not bool(state["active"]) or not isinstance(output, torch.Tensor) or not output.requires_grad:
            return
        x = inputs[0] if isinstance(inputs, tuple) else inputs
        if not isinstance(x, torch.Tensor):
            return
        _, record = eligible[name]
        with torch.no_grad():
            candidate = _static_candidate_linear(
                module,
                x.detach(),
                record=record,
                group_size=group_size,
                quant_format=quant_format,
                rc=bool(state["rc"]),
                fp32_accum=fp32_accum,
            )
            output_diff = candidate - output.detach()

        def accumulate_gradient(grad: torch.Tensor, *, _name=name, _diff=output_diff) -> torch.Tensor:
            score = (grad.float() * _diff.float()).clamp(-1e10, 1e10).square().sum()
            current_scores = state["scores"]
            assert isinstance(current_scores, dict)
            current_scores[_name] = float(current_scores[_name]) + float(score.detach().cpu())
            return grad

        output.register_hook(accumulate_gradient)

    for name, (module, _) in eligible.items():
        hooks.append(module.register_forward_hook(lambda m, i, o, n=name: forward_hook(n, m, i, o)))

    was_training = model.training
    parameter_states = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    model.eval()
    for parameter, _ in parameter_states:
        parameter.requires_grad_(False)
    try:
        embedding_layer = model.get_input_embeddings()
        for sample_index, input_ids in enumerate(samples):
            sample_candidate_scores: dict[str, dict[str, float]] = {}
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
            for candidate_name, rc in (("tail_only", False), ("rc", True)):
                state["active"] = True
                state["rc"] = rc
                state["scores"] = {name: 0.0 for name in eligible}
                model.zero_grad(set_to_none=True)
                inputs_embeds = embedding_layer(input_ids).detach().requires_grad_(True)
                output = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
                logits = output.logits[:, :-1].float()
                labels = input_ids[:, 1:]
                token_count = min(score_tokens, logits.shape[1])
                loss = F.cross_entropy(
                    logits[:, -token_count:].reshape(-1, logits.shape[-1]),
                    labels[:, -token_count:].reshape(-1),
                    reduction="mean",
                )
                loss.backward()
                current_scores = state["scores"]
                assert isinstance(current_scores, dict)
                sample_candidate_scores[candidate_name] = {name: float(value) for name, value in current_scores.items()}
                state["active"] = False
                del output, inputs_embeds, loss

            for name in eligible:
                tail_score = sample_candidate_scores["tail_only"][name]
                rc_score = sample_candidate_scores["rc"][name]
                gain = tail_score - rc_score
                sums["tail_only"][name] += tail_score
                sums["rc"][name] += rc_score
                gain_sum[name] += gain
                gain_sq_sum[name] += gain * gain
            print(f"grca_score_sample={sample_index + 1}/{len(samples)}")
    finally:
        state["active"] = False
        for handle in hooks:
            handle.remove()
        for parameter, requires_grad in parameter_states:
            parameter.requires_grad_(requires_grad)
        if was_training:
            model.train()

    results: list[dict[str, object]] = []
    for name, (module, record) in eligible.items():
        count = len(samples)
        mean_gain = gain_sum[name] / count
        if count > 1:
            variance = max((gain_sq_sum[name] - (gain_sum[name] * gain_sum[name] / count)) / (count - 1), 0.0)
            gain_std = math.sqrt(variance)
            gain_se = gain_std / math.sqrt(count)
        else:
            gain_std = 0.0
            gain_se = 0.0
        results.append(
            {
                "name": name,
                "projection": _projection_name(name),
                "in_features": module.in_features,
                "out_features": module.out_features,
                "localized_channels": int(record["localized_channels"]),
                "tail_only_fisher_score": sums["tail_only"][name] / count,
                "rc_fisher_score": sums["rc"][name] / count,
                "rc_gain": mean_gain,
                "rc_gain_std": gain_std,
                "rc_gain_se": gain_se,
                "rc_conservative_gain": mean_gain - confidence_z * gain_se,
                "rc_parameter_cost": int(module.out_features * int(record["localized_channels"])),
            }
        )

    by_projection: dict[str, dict[str, object]] = {}
    for projection in sorted({_projection_name(str(item["name"])) for item in results}):
        values = [item for item in results if item["projection"] == projection]
        gains = torch.tensor([float(item["rc_gain"]) for item in values])
        by_projection[projection] = {
            "num_linears": len(values),
            "mean_rc_gain": float(gains.mean().item()),
            "median_rc_gain": float(gains.median().item()),
            "p90_rc_gain": float(torch.quantile(gains, 0.9).item()),
            "rc_parameter_cost": sum(int(item["rc_parameter_cost"]) for item in values),
        }
    return {
        "metric": "fisher_diagonal_next_token_nll",
        "quant_format": quant_format,
        "group_size": group_size,
        "calib_set": calib_set,
        "n_samples": len(samples),
        "seq_len": seq_len,
        "score_tokens": score_tokens,
        "seed": seed,
        "confidence_z": confidence_z,
        "full_rc_parameter_cost": sum(int(item["rc_parameter_cost"]) for item in results),
        "linears": results,
        "by_projection": by_projection,
    }


def profile_name(budget_ratio: float) -> str:
    if budget_ratio == 0.0:
        return "LoDiQ-Lite"
    if budget_ratio == 0.5:
        return "LoDiQ-Pro"
    if budget_ratio == 1.0:
        return "LoDiQ-Max"
    percent = f"{budget_ratio * 100:g}"
    return f"LoDiQ-GRCA@{percent}%"


def allocate_grca(
    fisher_scores: dict[str, object],
    *,
    budget_ratio: float,
) -> dict[str, object]:
    """Run GRCA with an exact cost-discretized 0/1 knapsack."""
    if not 0.0 <= budget_ratio <= 1.0:
        raise ValueError("budget_ratio must be in [0, 1]")
    linears = fisher_scores.get("linears")
    if not isinstance(linears, list) or not linears:
        raise ValueError("fisher_scores must contain non-empty linears")
    costs = [int(item["rc_parameter_cost"]) for item in linears]
    if any(cost <= 0 for cost in costs):
        raise ValueError("rc_parameter_cost must be positive")
    cost_unit = math.gcd(*costs)
    full_cost = sum(costs)
    requested_budget = math.floor(full_cost * budget_ratio)
    budget_units = requested_budget // cost_unit
    effective_budget = budget_units * cost_unit
    if budget_ratio == 0.0:
        selected_items = []
    elif budget_ratio == 1.0:
        selected_items = list(linears)
    else:
        items = sorted(linears, key=lambda item: str(item["name"]))
        dp = [0.0] * (budget_units + 1)
        decisions: list[list[bool]] = []
        for item in items:
            value = float(item.get("rc_conservative_gain", item.get("rc_gain", 0.0)))
            cost_units = int(item["rc_parameter_cost"]) // cost_unit
            next_dp = dp.copy()
            take = [False] * (budget_units + 1)
            if value > 0.0 and cost_units <= budget_units:
                for capacity in range(cost_units, budget_units + 1):
                    candidate = dp[capacity - cost_units] + value
                    if candidate > next_dp[capacity]:
                        next_dp[capacity] = candidate
                        take[capacity] = True
            decisions.append(take)
            dp = next_dp
        best_capacity = max(range(budget_units + 1), key=lambda index: dp[index])
        capacity = best_capacity
        selected_items = []
        for item, take in zip(reversed(items), reversed(decisions)):
            if take[capacity]:
                selected_items.append(item)
                capacity -= int(item["rc_parameter_cost"]) // cost_unit
        selected_items.reverse()
    selected_names = sorted(str(item["name"]) for item in selected_items)
    used_cost = sum(int(item["rc_parameter_cost"]) for item in selected_items)
    return {
        "method": "exact_01_knapsack_on_fisher_diagonal_gain",
        "profile": profile_name(budget_ratio),
        "budget_ratio": budget_ratio,
        "full_rc_parameter_cost": full_cost,
        "budget_requested_parameters": requested_budget,
        "budget_effective_parameters": effective_budget,
        "budget_used_parameters": used_cost,
        "cost_unit": cost_unit,
        "objective_conservative_gain": sum(
            float(item.get("rc_conservative_gain", item.get("rc_gain", 0.0)))
            for item in selected_items
        ),
        "selected_count": len(selected_names),
        "selected_rc_names": selected_names,
        "selected_rc_by_projection": dict(Counter(_projection_name(name) for name in selected_names)),
    }


def build_channel_records(
    model: nn.Module,
    amax_by_name: dict[str, torch.Tensor],
    scores_by_name: dict[str, torch.Tensor],
    *,
    localized_channels: int,
    group_size: int = MXFP4_GROUP_SIZE,
) -> dict[str, dict[str, object]]:
    """Build Propagated-Impact Channel Localization records with fixed Top-K."""
    records: dict[str, dict[str, object]] = {}
    modules = dict(model.named_modules())
    for name, amax in amax_by_name.items():
        module = modules.get(name)
        score = scores_by_name.get(name)
        if not isinstance(module, nn.Linear) or score is None:
            continue
        records[name] = _select_channel_record(
            in_features=module.in_features,
            activation_amax=amax,
            score=score,
            localized_channels=localized_channels,
            group_size=group_size,
        )
    return records



class FakeQuantRCLinear(nn.Module):
    """Training wrapper for one error-localized low-bit linear projection.

    The pretrained columns outside the localized region are quantized once and
    remain immutable.  ``primary_weight`` and, when enabled,
    ``residual_weight`` are independent FP32 master parameters whose quantized
    proxies are evaluated in separate training contributions.  Export merges
    those contributions into one packed low-bit matrix.

    ``tail_only`` and ``rc`` are retained as checkpoint-compatible internal
    identifiers.  They correspond to LoDiQ-Lite and residual-compensated
    LoDiQ-Pro/Max layers, respectively.
    """

    def __init__(
        self,
        linear: nn.Linear,
        *,
        perm: torch.Tensor,
        localized_channels: int,
        group_size: int = MXFP4_GROUP_SIZE,
        ste: bool = True,
        fp32_accum: bool = True,
        quant_format: str = "mxfp4",
        candidate_type: str = "rc",
    ):
        super().__init__()
        if candidate_type not in {"tail_only", "rc"}:
            raise ValueError("candidate_type must be 'tail_only' or 'rc'")
        quant_spec = get_quant_format_spec(quant_format)
        if group_size != quant_spec.group_size:
            raise ValueError(
                f"{quant_spec.name} requires group_size={quant_spec.group_size}, got {group_size}"
            )
        if linear.in_features % group_size != 0:
            raise ValueError(f"in_features={linear.in_features} must be divisible by group_size={group_size}")
        if not 0 < localized_channels <= linear.in_features or localized_channels % group_size != 0:
            raise ValueError(
                f"localized_channels={localized_channels} must be in (0, {linear.in_features}] "
                f"and divisible by group_size={group_size}"
            )
        perm = perm.detach().to(device=linear.weight.device, dtype=torch.long)
        if perm.dim() != 1 or perm.numel() != linear.in_features:
            raise ValueError(f"perm must have {linear.in_features} entries, got shape={tuple(perm.shape)}")
        if not torch.equal(torch.sort(perm.cpu()).values, torch.arange(linear.in_features, dtype=torch.long)):
            raise ValueError("perm must be a full permutation of input channels")

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = group_size
        self.localized_channels = int(localized_channels)
        self.ste = ste
        self.fp32_accum = fp32_accum
        self.quant_format = quant_spec.name
        self.candidate_type = candidate_type
        self.weight = linear.weight
        self.bias = linear.bias
        self.register_buffer("perm", perm, persistent=True)

        split = self.in_features - self.localized_channels
        with torch.no_grad():
            w_perm = self.weight.detach().index_select(1, self.perm)
            primary_weight_init = w_perm[:, split:].float().clone()
            if self.quant_format == "nvfp4":
                weight_global_scale = compute_nvfp4_global_scale(w_perm)
            else:
                weight_global_scale = torch.empty(
                    0,
                    dtype=torch.float32,
                    device=w_perm.device,
                )

            # Materialize the immutable low-bit head once.  The dequantized
            # proxy is carried in the source dtype on H20, while ``perm`` keeps
            # the original parameter layout checkpoint-compatible.
            if split:
                frozen_weight = fake_quant_weight(
                    w_perm[:, :split],
                    quant_format=self.quant_format,
                    group_size=self.group_size,
                    out_dtype=self.weight.dtype,
                    ste=False,
                    global_scale=(
                        weight_global_scale
                        if self.quant_format == "nvfp4"
                        else None
                    ),
                )
                self.weight.index_copy_(1, self.perm[:split], frozen_weight)
        self.register_buffer(
            "weight_global_scale",
            weight_global_scale.detach().to(torch.float32),
            persistent=True,
        )
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.primary_weight = nn.Parameter(primary_weight_init)
        if self.candidate_type == "rc":
            self.residual_weight = nn.Parameter(primary_weight_init.clone())

    @property
    def split(self) -> int:
        return self.in_features - self.localized_channels

    def _tail_groups(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (-1, self.group_size))

    def _weight_scale(self) -> torch.Tensor | None:
        if self.quant_format != "nvfp4":
            return None
        return self.weight_global_scale

    def _quantized_activations(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x_perm = x.index_select(-1, self.perm)
        activation_global_scale = compute_nvfp4_global_scale(x_perm) if self.quant_format == "nvfp4" else None
        x_deq = fake_quant_activation(
            x_perm,
            quant_format=self.quant_format,
            group_size=self.group_size,
            out_dtype=x.dtype,
            ste=self.ste,
            global_scale=activation_global_scale,
        )
        if self.candidate_type != "rc":
            return x_deq, None
        residual = x_perm[..., self.split:] - x_deq[..., self.split:]
        residual_q = fake_quant_activation(
            residual,
            quant_format=self.quant_format,
            group_size=self.group_size,
            out_dtype=x.dtype,
            ste=self.ste,
            global_scale=activation_global_scale,
        )
        return x_deq, residual_q

    def _quantized_trainable_weight(self, weight: torch.Tensor) -> torch.Tensor:
        return fake_quant_weight(
            weight,
            quant_format=self.quant_format,
            group_size=self.group_size,
            out_dtype=weight.dtype,
            ste=self.ste,
            global_scale=self._weight_scale(),
        )

    def _frozen_contribution(self, x_q: torch.Tensor) -> torch.Tensor:
        output_shape = (*x_q.shape[:-1], self.out_features)
        if self.split == 0:
            return torch.zeros(output_shape, dtype=torch.float32, device=x_q.device)
        w_perm = self.weight.index_select(1, self.perm)
        return F.linear(x_q[..., : self.split].float(), w_perm[:, : self.split].float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act_dtype = x.dtype
        x_q, residual_q = self._quantized_activations(x)
        primary_q = self._quantized_trainable_weight(self.primary_weight)
        if self.fp32_accum:
            output = self._frozen_contribution(x_q)
            output = output + F.linear(
                x_q[..., self.split:].float(),
                primary_q.float(),
            )
            if self.candidate_type == "rc":
                assert residual_q is not None
                residual_weight_q = self._quantized_trainable_weight(self.residual_weight)
                output = output + F.linear(residual_q.float(), residual_weight_q.float())
            if self.bias is not None:
                output = output + self.bias.float()
            return output.to(act_dtype)

        w_perm = self.weight.index_select(1, self.perm)
        output = F.linear(
            x_q[..., : self.split],
            w_perm[:, : self.split].to(x_q.dtype),
        ) if self.split else torch.zeros(
            (*x_q.shape[:-1], self.out_features),
            dtype=x_q.dtype,
            device=x_q.device,
        )
        output = output + F.linear(
            x_q[..., self.split:],
            primary_q.to(x_q.dtype),
        )
        if self.candidate_type == "rc":
            assert residual_q is not None
            residual_weight_q = self._quantized_trainable_weight(self.residual_weight)
            output = output + F.linear(
                residual_q,
                residual_weight_q.to(residual_q.dtype),
            )
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        perm: torch.Tensor,
        localized_channels: int,
        group_size: int = MXFP4_GROUP_SIZE,
        ste: bool = True,
        fp32_accum: bool = True,
        quant_format: str = "mxfp4",
        candidate_type: str = "rc",
    ) -> "FakeQuantRCLinear":
        return cls(
            linear,
            perm=perm,
            localized_channels=localized_channels,
            group_size=group_size,
            ste=ste,
            fp32_accum=fp32_accum,
            quant_format=quant_format,
            candidate_type=candidate_type,
        )


def inject_lodiq_linears(
    model: nn.Module,
    channel_records: dict[str, dict[str, object]],
    *,
    group_size: int = MXFP4_GROUP_SIZE,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    ste: bool = True,
    fp32_accum: bool = True,
    quant_format: str = "mxfp4",
    candidate_type: str = "rc",
    rc_include: Iterable[str] | None = None,
    rc_names: Iterable[str] | None = None,
) -> InjectionReport:
    if rc_include is not None and rc_names is not None:
        raise ValueError("Specify only one of rc_include or rc_names")
    selected_rc_names = set(rc_names) if rc_names is not None else None
    skipped: dict[str, str] = {}
    skip_moonlight_split_kv = is_moonlight_model(model)

    def replace_child(parent: nn.Module, prefix: str) -> int:
        replaced = 0
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, FakeQuantRCLinear):
                continue
            if isinstance(child, nn.Linear):
                if skip_moonlight_split_kv and is_moonlight_synthetic_split_kv_name(full_name):
                    skipped[full_name] = "moonlight synthetic split-kv not in forward"
                    continue
                if not _matches(full_name, include):
                    skipped[full_name] = "not included"
                    continue
                if exclude is not None and _matches(full_name, exclude):
                    skipped[full_name] = "excluded"
                    continue
                record = channel_records.get(full_name)
                if record is None:
                    skipped[full_name] = "no channel-localization record"
                    continue
                if child.in_features % group_size != 0:
                    skipped[full_name] = f"in_features not divisible by group_size={group_size}"
                    continue
                selected_candidate = candidate_type
                if selected_rc_names is not None and candidate_type == "rc":
                    selected_candidate = "rc" if full_name in selected_rc_names else "tail_only"
                elif rc_include is not None and candidate_type == "rc":
                    selected_candidate = "rc" if _matches(full_name, rc_include) else "tail_only"
                setattr(
                    parent,
                    child_name,
                    FakeQuantRCLinear.from_linear(
                        child,
                        perm=torch.as_tensor(record["perm"], dtype=torch.long),
                        localized_channels=int(record["localized_channels"]),
                        group_size=group_size,
                        ste=ste,
                        fp32_accum=fp32_accum,
                        quant_format=quant_format,
                        candidate_type=selected_candidate,
                    ),
                )
                replaced += 1
                continue
            replaced += replace_child(child, full_name)
        return replaced

    replaced = replace_child(model, "")
    return InjectionReport(replaced=replaced, skipped=skipped, channel_records=channel_records)


def freeze_non_candidate_parameters(model: nn.Module) -> int:
    trainable = 0
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, FakeQuantRCLinear):
            module.primary_weight.requires_grad_(True)
            trainable += module.primary_weight.numel()
            if module.candidate_type == "rc":
                module.residual_weight.requires_grad_(True)
                trainable += module.residual_weight.numel()
    return trainable
