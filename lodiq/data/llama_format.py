from __future__ import annotations


def tokenize_completion_pair(tokenizer, prompt: str, answer: str) -> tuple[list[int], list[int]]:
    """Tokenize base-model supervision as a plain completion, not a chat turn."""
    prompt_text = prompt.rstrip() + "\n"
    prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return prompt_ids, answer_ids


def _as_token_ids(value) -> list[int]:
    if hasattr(value, "input_ids"):
        value = value.input_ids
    elif isinstance(value, dict):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(token_id) for token_id in value]


def tokenize_instruct_chat_pair(tokenizer, prompt: str, answer: str) -> tuple[list[int], list[int]]:
    """Tokenize a native Instruct user/assistant turn without duplicating headers."""
    prompt_ids = _as_token_ids(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
    )
    full_ids = _as_token_ids(
        tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ],
            tokenize=True,
            add_generation_prompt=False,
        )
    )
    if not prompt_ids or not full_ids:
        return prompt_ids, []
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Instruct full conversation does not preserve the prompt token prefix")
    return prompt_ids, full_ids[len(prompt_ids) :]
