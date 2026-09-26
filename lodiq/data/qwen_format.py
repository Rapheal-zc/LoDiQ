from __future__ import annotations


def format_chat_prompt(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def format_chat_answer(answer: str) -> str:
    return f"{answer}<|im_end|>"
