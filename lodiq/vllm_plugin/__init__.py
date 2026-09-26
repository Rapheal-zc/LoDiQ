"""Out-of-tree vLLM integration for packed LoDiQ checkpoints.

When vLLM is installed, importing this package registers the ``lodiq``
quantization method.  The checkpoint converter remains usable in LoDiQ's
training environment, where vLLM is deliberately not installed.
"""

try:
    from .accuracy import (
        hf_accuracy_compilation_config,
        maybe_enable_hf_rmsnorm_order,
    )

    maybe_enable_hf_rmsnorm_order()
    from .config import LoDiQConfig
except ModuleNotFoundError as exc:
    if exc.name != "vllm":
        raise
    LoDiQConfig = None  # type: ignore[assignment,misc]
    hf_accuracy_compilation_config = None  # type: ignore[assignment]

__all__ = ["LoDiQConfig", "hf_accuracy_compilation_config"]
