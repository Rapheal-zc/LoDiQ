import gzip
import json
import random
from pathlib import Path

import torch

from lodiq.data.calibration import load_calibration_batches


class _TokenBatch:
    def __init__(self, input_ids: torch.Tensor):
        self.input_ids = input_ids


class _CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, **kwargs):
        values = torch.tensor([[ord(char) for char in text]], dtype=torch.long)
        if kwargs.get("return_tensors") == "pt":
            return _TokenBatch(values)
        return {"input_ids": values[0].tolist()}


def test_c4_json_gz_uses_formal_random_window_protocol(tmp_path: Path):
    texts = ["abcdefghij", "klmnopqrst", "uvwxyzABCD"]
    source = tmp_path / "c4-train.00000-of-01024.json.gz"
    with gzip.open(source, "wt", encoding="utf-8") as handle:
        for text in texts:
            handle.write(json.dumps({"text": text}) + "\n")

    actual = load_calibration_batches(
        _CharacterTokenizer(), source, n_samples=3, seq_len=4, seed=42
    )

    rng = random.Random(42)
    expected = []
    for _ in range(3):
        text = texts[rng.randint(0, len(texts) - 1)]
        start = rng.randint(0, len(text) - 4 - 1)
        expected.append(torch.tensor([[ord(char) for char in text[start : start + 4]]]))
    assert all(torch.equal(left, right) for left, right in zip(actual, expected, strict=True))
