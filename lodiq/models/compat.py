from __future__ import annotations

from types import MethodType
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint


MOONLIGHT_MODEL_NAME = "Moonlight-16B-A3B-Instruct"


def is_moonlight_model(model_or_path: Any) -> bool:
    """Return True for Moonshot Moonlight models without importing LoDiQ backend."""
    config = getattr(model_or_path, "config", model_or_path)
    name_or_path = str(
        getattr(config, "_name_or_path", "")
        or getattr(config, "name_or_path", "")
        or getattr(model_or_path, "name_or_path", "")
        or model_or_path
    )
    architectures = getattr(config, "architectures", None) or []
    model_type = getattr(config, "model_type", None)
    name_lower = name_or_path.lower()
    if MOONLIGHT_MODEL_NAME in name_or_path or "moonlight" in name_lower:
        return True
    return (
        model_type == "deepseek_v3"
        and any("DeepseekV3" in str(item) for item in architectures)
        and "moonlight" in name_lower
    )


def is_moonlight_synthetic_split_kv_name(name: str) -> bool:
    """True for synthetic split-KV modules that Moonlight remote forward does not call."""
    return name.endswith("self_attn.k_b_proj") or name.endswith("self_attn.v_b_proj")


def patch_moonlight_transformers_remote_detection(model_or_path: Any) -> None:
    """Patch Transformers remote-code detection before Moonlight from_pretrained/from_config."""
    if not is_moonlight_model(model_or_path):
        return
    try:
        from transformers.modeling_utils import PreTrainedModel
    except Exception:
        return
    if getattr(PreTrainedModel, "_lodiq_moonlight_remote_detection_patched", False):
        return

    def patched_is_remote_code(cls):
        module_name = getattr(cls, "__module__", "")
        return cls._auto_class is not None or module_name.startswith("transformers_modules.")

    PreTrainedModel.is_remote_code = classmethod(patched_is_remote_code)
    PreTrainedModel._lodiq_moonlight_remote_detection_patched = True


def patch_moonlight_generation_cache_compat(model_or_path: Any) -> None:
    """Patch cache attributes expected by Moonlight remote generation code."""
    if not is_moonlight_model(model_or_path):
        return
    try:
        from transformers.cache_utils import DynamicCache
    except Exception:
        return

    if not hasattr(DynamicCache, "from_legacy_cache"):

        @classmethod
        def from_legacy_cache(cls, past_key_values=None):
            if past_key_values is None:
                return cls()
            return cls(ddp_cache_data=past_key_values)

        DynamicCache.from_legacy_cache = from_legacy_cache

    if not hasattr(DynamicCache, "to_legacy_cache"):

        def to_legacy_cache(self):
            return tuple((layer.keys, layer.values) for layer in self.layers)

        DynamicCache.to_legacy_cache = to_legacy_cache

    if not hasattr(DynamicCache, "seen_tokens"):

        def get_seen_tokens(self):
            return getattr(self, "_seen_tokens_compat", self.get_seq_length())

        def set_seen_tokens(self, value):
            self._seen_tokens_compat = value

        DynamicCache.seen_tokens = property(get_seen_tokens, set_seen_tokens)

    if not hasattr(DynamicCache, "get_usable_length"):

        def get_usable_length(self, seq_length=None, layer_idx=0):
            previous_length = self.get_seq_length(layer_idx)
            get_max_cache_shape = getattr(self, "get_max_cache_shape", None)
            max_length = None if get_max_cache_shape is None else get_max_cache_shape(layer_idx)
            if seq_length is None or max_length is None or max_length < 0:
                return previous_length
            return min(previous_length, max(max_length - seq_length, 0))

        DynamicCache.get_usable_length = get_usable_length


def patch_llama_rope_parameters_compat(model_or_path: Any) -> None:
    """Provide rope_parameters for older Moonlight remote config code on newer Transformers."""
    if not is_moonlight_model(model_or_path):
        return
    try:
        from transformers.models.llama.configuration_llama import LlamaConfig
    except Exception:
        return
    if getattr(LlamaConfig, "_lodiq_moonlight_rope_parameters_compat", False):
        return
    original_init = LlamaConfig.__init__

    def init_with_rope_parameters_compat(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if getattr(self, "rope_parameters", None) is None:
            self.rope_parameters = {
                "rope_type": "default",
                "rope_theta": getattr(self, "rope_theta", 10000.0),
            }

    LlamaConfig.__init__ = init_with_rope_parameters_compat
    LlamaConfig._lodiq_moonlight_rope_parameters_compat = True


def patch_transformers_torch_fx_compat(model_or_path: Any) -> None:
    """Restore the helper imported by Moonlight's older remote modeling code."""
    if not is_moonlight_model(model_or_path):
        return
    try:
        from transformers.utils import import_utils
    except Exception:
        return
    if not hasattr(import_utils, "is_torch_fx_available"):
        import_utils.is_torch_fx_available = lambda: False


def normalize_moonlight_config(config: Any) -> Any:
    """Translate newer Transformers RoPE metadata for Moonlight's remote code."""
    if not is_moonlight_model(config):
        return config
    rope_scaling = getattr(config, "rope_scaling", None)
    if not isinstance(rope_scaling, dict) or "type" in rope_scaling:
        return config
    rope_type = rope_scaling.get("rope_type")
    if rope_type == "default":
        config.rope_scaling = None
    elif rope_type is not None:
        config.rope_scaling = {**rope_scaling, "type": rope_type}
    return config


def normalize_moonlight_tied_weights_keys(model: Any) -> int:
    """Translate Moonlight's legacy tied-weight metadata for Transformers 5."""
    if not is_moonlight_model(model):
        return 0
    tied_weights_keys = getattr(model, "_tied_weights_keys", None)
    if not isinstance(tied_weights_keys, (list, tuple)):
        return 0

    if getattr(model.config, "tie_word_embeddings", False):
        if set(tied_weights_keys) != {"lm_head.weight"}:
            raise RuntimeError(
                "Unsupported Moonlight _tied_weights_keys metadata for tied embeddings: "
                f"{tied_weights_keys!r}"
            )
        model._tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    else:
        # Moonlight declares lm_head as a legacy save-ignore pattern even though
        # its config explicitly keeps lm_head and token embeddings independent.
        model._tied_weights_keys = {}
    return 1


def register_moonlight_remote_code_for_save(model: Any) -> int:
    """Register Moonlight's legacy remote class so HF copies modeling code on save."""
    if not is_moonlight_model(model) or getattr(model, "_auto_class", None) is not None:
        return 0
    auto_map = getattr(model.config, "auto_map", None) or {}
    if "AutoModelForCausalLM" not in auto_map:
        return 0
    register = getattr(model.__class__, "register_for_auto_class", None)
    if register is None:
        raise RuntimeError(
            "Moonlight config requires AutoModelForCausalLM remote code, but the model class "
            "cannot register that code for save_pretrained"
        )
    register("AutoModelForCausalLM")
    return 1


def maybe_patch_moonlight_before_load(model_or_path: Any) -> None:
    patch_moonlight_transformers_remote_detection(model_or_path)
    patch_moonlight_generation_cache_compat(model_or_path)
    patch_llama_rope_parameters_compat(model_or_path)
    patch_transformers_torch_fx_compat(model_or_path)


def fix_moonlight_rope_buffers(model: Any) -> Any:
    """Rebuild Moonlight RoPE non-persistent buffers after loading or moving devices."""
    if not is_moonlight_model(model):
        return model
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return model
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "_init_rope") or not hasattr(attn, "rotary_emb"):
            continue
        try:
            device = next(attn.parameters()).device
        except StopIteration:
            continue
        attn._init_rope()
        attn.rotary_emb.to(device=device)
    return model


def maybe_fix_moonlight_after_load(model: Any) -> Any:
    model = fix_moonlight_rope_buffers(model)
    normalize_moonlight_tied_weights_keys(model)
    return model


def _moonlight_gate_train_forward(self, hidden_states: torch.Tensor):
    batch_size, sequence_length, hidden_size = hidden_states.shape
    hidden_states = hidden_states.reshape(-1, hidden_size)
    logits = torch.nn.functional.linear(hidden_states.float(), self.weight.float(), None)
    if self.scoring_func != "sigmoid":
        raise NotImplementedError(f"Unsupported MoE scoring function: {self.scoring_func}")
    scores = logits.sigmoid()
    if self.topk_method != "noaux_tc":
        raise NotImplementedError(f"Unsupported MoE top-k method: {self.topk_method}")

    scores_for_choice = scores.view(batch_size * sequence_length, -1) + self.e_score_correction_bias.unsqueeze(0)
    group_scores = scores_for_choice.view(
        batch_size * sequence_length,
        self.n_group,
        self.n_routed_experts // self.n_group,
    ).topk(2, dim=-1)[0].sum(dim=-1)
    group_index = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_index, 1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(batch_size * sequence_length, self.n_group, self.n_routed_experts // self.n_group)
        .reshape(batch_size * sequence_length, -1)
    )
    masked_scores = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
    topk_index = torch.topk(masked_scores, k=self.top_k, dim=-1, sorted=False)[1]
    topk_weight = scores.gather(1, topk_index)
    if self.top_k > 1 and self.norm_topk_prob:
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_index, topk_weight * self.routed_scaling_factor


def _moonlight_moe_train_forward(self, hidden_states: torch.Tensor):
    identity = hidden_states
    original_shape = hidden_states.shape
    topk_index, topk_weight = self.gate(hidden_states)
    hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    next_states = torch.zeros_like(hidden_states)

    with torch.no_grad():
        active_experts = torch.unique(topk_index)

    for expert_index in active_experts:
        expert_id = int(expert_index.item())
        expert = self.experts[expert_id]
        if expert is None:
            continue
        token_index, route_index = torch.where(topk_index == expert_index)
        expert_output = expert(hidden_states[token_index])
        expert_output = expert_output * topk_weight[token_index, route_index, None].to(expert_output.dtype)
        next_states = next_states.index_add(0, token_index, expert_output.to(next_states.dtype))

    output = next_states.view(*original_shape)
    if self.config.n_shared_experts is not None:
        output = output + self.shared_experts(identity)
    return output


def _moonlight_decoder_checkpoint_forward(self, *args, **kwargs):
    original_forward = self._lodiq_original_forward
    if not (
        self.training
        and torch.is_grad_enabled()
        and getattr(self, "gradient_checkpointing", False)
    ):
        return original_forward(*args, **kwargs)
    return checkpoint(
        original_forward,
        *args,
        use_reentrant=False,
        **kwargs,
    )


def patch_moonlight_decoder_gradient_checkpointing(model: Any) -> int:
    """Checkpoint Moonlight decoder layers whose remote forward ignores the HF flag."""
    if not is_moonlight_model(model):
        return 0
    checkpointing_enabled = any(
        bool(getattr(module, "gradient_checkpointing", False))
        for module in model.modules()
    )
    patched = 0
    for module in model.modules():
        if module.__class__.__name__ != "DeepseekV3DecoderLayer":
            continue
        if getattr(module, "_lodiq_gradient_checkpoint_forward_patched", False):
            continue
        module._lodiq_original_forward = module.forward
        module.gradient_checkpointing = checkpointing_enabled
        module.forward = MethodType(_moonlight_decoder_checkpoint_forward, module)
        module._lodiq_gradient_checkpoint_forward_patched = True
        patched += 1
    return patched


def patch_moonlight_moe_train_forward(model: Any) -> int:
    """Patch Moonlight's inference-only MoE into a differentiable routed forward."""
    patched = 0
    for module in model.modules():
        class_name = module.__class__.__name__
        if class_name == "MoEGate" and not getattr(module, "_lodiq_train_forward_patched", False):
            module.forward = MethodType(_moonlight_gate_train_forward, module)
            module._lodiq_train_forward_patched = True
            patched += 1
        elif class_name == "DeepseekV3MoE" and not getattr(module, "_lodiq_train_forward_patched", False):
            if getattr(module, "ep_size", 1) != 1:
                raise NotImplementedError("LoDiQ Moonlight MoE training patch only supports ep_size=1")
            module.forward = MethodType(_moonlight_moe_train_forward, module)
            module._lodiq_train_forward_patched = True
            patched += 1
    patch_moonlight_decoder_gradient_checkpointing(model)
    return patched
