from __future__ import annotations

from pathlib import Path

import torch


def pick_dtype(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def maybe_patch_model_before_load(model_or_path) -> None:
    """Apply LoDiQ's Moonlight compatibility patches before model loading."""
    from lodiq.models.compat import maybe_patch_moonlight_before_load

    maybe_patch_moonlight_before_load(model_or_path)


def maybe_fix_model_after_load(model):
    """Rebuild Moonlight RoPE buffers after the model has been moved to its target device."""
    from lodiq.models.compat import maybe_fix_moonlight_after_load

    return maybe_fix_moonlight_after_load(model)


def prepare_model_for_hf_save(model) -> None:
    """Normalize remote-model metadata and fail early if HF saving cannot consume it."""
    from lodiq.models.compat import (
        normalize_moonlight_tied_weights_keys,
        register_moonlight_remote_code_for_save,
    )

    normalize_moonlight_tied_weights_keys(model)
    register_moonlight_remote_code_for_save(model)
    invalid = []
    for name, module in model.named_modules():
        tied_weights_keys = getattr(module, "_tied_weights_keys", None)
        if tied_weights_keys and not isinstance(tied_weights_keys, dict):
            invalid.append((name or "<root>", type(tied_weights_keys).__name__))
    if invalid:
        details = ", ".join(f"{name}={kind}" for name, kind in invalid[:8])
        raise RuntimeError(
            "Transformers requires _tied_weights_keys to be a dict before save_pretrained; "
            f"incompatible modules: {details}"
        )


def first_parameter_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def model_input_device(model, fallback: torch.device | None = None) -> torch.device:
    input_embeddings = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if input_embeddings is not None:
        try:
            return next(input_embeddings.parameters()).device
        except StopIteration:
            pass
    if fallback is not None:
        return fallback
    return first_parameter_device(model)


def move_batch_to_model_input(batch: dict[str, torch.Tensor], model, fallback: torch.device | None = None) -> dict[str, torch.Tensor]:
    device = model_input_device(model, fallback)
    return {key: value.to(device) for key, value in batch.items()}


def restore_lodiq_train_mode(model) -> int:
    from lodiq.models.compat import patch_moonlight_moe_train_forward

    model.train()
    return patch_moonlight_moe_train_forward(model)


def load_tokenizer(model_path: str, trust_remote_code: bool):
    from transformers import AutoTokenizer

    maybe_patch_model_before_load(model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(
    model_path: str,
    dtype: torch.dtype,
    trust_remote_code: bool,
    device: torch.device | None = None,
    device_map: str | None = None,
):
    from transformers import AutoConfig, AutoModelForCausalLM

    from lodiq.models.compat import is_moonlight_model, normalize_moonlight_config
    from lodiq.models.checkpoint import CheckpointKind, classify_checkpoint
    from lodiq.models.packed import attach_packed_checkpoint

    maybe_patch_model_before_load(model_path)
    model_dir = Path(model_path)
    checkpoint_format = classify_checkpoint(model_dir)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if is_moonlight_model(model_path):
        config = normalize_moonlight_config(config)

    if checkpoint_format.kind is CheckpointKind.FOUR_BIT:
        if device_map:
            raise ValueError("Packed LoDiQ checkpoints currently use one explicit --device; omit --device-map")
        from accelerate import init_empty_weights
        from safetensors.torch import load_file

        base_weights = model_dir / "model.safetensors"
        if not base_weights.is_file():
            raise RuntimeError(f"Packed checkpoint is missing complete base tensors: {base_weights}")
        with init_empty_weights(include_buffers=False):
            model = AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code)
        base_state = load_file(str(base_weights), device="cpu")
        model.load_state_dict(base_state, strict=False, assign=True)
        loaded_packed_linears = attach_packed_checkpoint(
            model,
            model_dir,
            target_device=torch.device("cpu"),
        )
        if loaded_packed_linears <= 0:
            raise RuntimeError(f"Packed checkpoint contains no loadable Linear modules: {model_dir}")
        unresolved = [name for name, parameter in model.named_parameters() if parameter.is_meta]
        if unresolved:
            raise RuntimeError("Packed checkpoint left unresolved parameters: " + ", ".join(unresolved[:8]))
        target_device = device or torch.device("cpu")
        model = model.to(target_device)
        model = maybe_fix_model_after_load(model)
        print(f"loaded_packed_linears={loaded_packed_linears}")
        return model

    kwargs = {"config": config}
    if device_map:
        kwargs["device_map"] = device_map
    else:
        kwargs["device_map"] = None
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
        **kwargs,
    )
    if device is not None and not device_map:
        model = model.to(device)
    return maybe_fix_model_after_load(model)


def cuda_memory(device: torch.device) -> dict[str, float | None]:
    if not torch.cuda.is_available() or device.type != "cuda":
        return {
            "cuda_allocated_mb": None,
            "cuda_reserved_mb": None,
            "cuda_peak_allocated_mb": None,
            "cuda_peak_reserved_mb": None,
        }
    return {
        "cuda_allocated_mb": torch.cuda.memory_allocated(device) / 1024**2,
        "cuda_reserved_mb": torch.cuda.memory_reserved(device) / 1024**2,
        "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 1024**2,
        "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 1024**2,
    }


def save_hf_checkpoint(model, tokenizer, output_dir: Path, step: int, final_alias: bool = False) -> None:
    prepare_model_for_hf_save(model)
    ckpt_dir = output_dir / f"step_{step:06d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    print(f"saved_checkpoint={ckpt_dir}")
    if final_alias:
        final_dir = output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        print(f"saved_checkpoint={final_dir}")
