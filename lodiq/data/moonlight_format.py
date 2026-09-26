"""Moonlight chat formatting and token-boundary helpers.

Moonlight ships its own chat template in ``tokenizer_config.json``.  Keeping
the template in the tokenizer is important because it also inserts the model's
default system message and special tokens.
"""

from __future__ import annotations

from typing import Any


def format_chat_prompt(prompt: str, tokenizer: Any) -> str:
    """Render a user prompt with Moonlight's generation prompt."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def format_chat_conversation(prompt: str, answer: str, tokenizer: Any) -> str:
    """Render a complete user/assistant conversation."""
    return tokenizer.apply_chat_template(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )


def _as_token_ids(value: Any) -> list[int]:
    """Normalize a tokenizer/BatchEncoding input_ids value to a flat list."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(token_id) for token_id in value]


def tokenize_chat_pair(tokenizer: Any, prompt: str, answer: str) -> tuple[list[int], list[int]]:
    """Tokenize Moonlight prompt and answer without duplicating role headers.

    The complete conversation is tokenized as one sequence.  The prompt-only
    sequence must be its prefix; this is checked because tokenizing two strings
    independently can produce a different boundary under a subword tokenizer.
    """
    prompt_encoding = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
    )
    full_encoding = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        tokenize=True,
        add_generation_prompt=False,
    )
    prompt_ids = _as_token_ids(prompt_encoding["input_ids"])
    full_ids = _as_token_ids(full_encoding["input_ids"])
    if not prompt_ids or not full_ids:
        return prompt_ids, []
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Moonlight full conversation does not preserve the prompt token prefix")
    return prompt_ids, full_ids[len(prompt_ids) :]
