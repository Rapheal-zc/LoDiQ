import math

import pytest
import torch

from lodiq.models import runtime
from scripts.eval_kld import TEACHER_CACHE_FORMAT, _load_teacher_cache
from scripts.eval_mmlu import requested_tasks, summarize_mmlu, validate_mmlu_results_dataset
from scripts.eval_ppl import perplexity_from_totals, prepare_wikitext_blocks, sample_c4_blocks


class TinyDataset:
    column_names = ["text"]

    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        if index == "text":
            return self.texts
        return {"text": self.texts[index]}


class IntegerTokenizer:
    def __call__(self, text, return_tensors, verbose=False):
        del return_tensors, verbose
        values = [int(value) for value in text.replace("\n", " ").split()]
        return type("Encoding", (), {"input_ids": __import__("torch").tensor([values])})


def test_perplexity_from_totals():
    assert perplexity_from_totals(6.0, 3) == pytest.approx(math.exp(2.0))
    with pytest.raises(ValueError, match="positive"):
        perplexity_from_totals(1.0, 0)


def test_teacher_cache_round_trip(tmp_path):
    path = tmp_path / "teacher_cache.pt"
    expected = {
        "format": TEACHER_CACHE_FORMAT,
        "topk": 2,
        "score_tokens": 1,
        "records": [{
            "input_ids": torch.tensor([[1, 2]]),
            "teacher": {
                "indices": torch.tensor([[[0, 1]]]),
                "log_probs": torch.tensor([[[-0.1, -2.0]]]),
                "tail": torch.tensor([[0.1]]),
            },
        }],
    }
    torch.save(expected, path)
    actual = _load_teacher_cache(path)
    assert actual["topk"] == 2
    assert torch.equal(actual["records"][0]["input_ids"], expected["records"][0]["input_ids"])


def test_prepare_wikitext_blocks_uses_non_overlapping_prefix():
    dataset = TinyDataset(["0 1 2", "3 4 5 6"])
    blocks = prepare_wikitext_blocks(dataset, IntegerTokenizer(), sequence_length=3, max_samples=None)
    assert blocks.tolist() == [[0, 1, 2], [3, 4, 5]]


def test_c4_sampling_is_seeded_and_fixed_length():
    dataset = TinyDataset(["0 1", "10 11 12 13 14 15", "20 21 22 23 24 25"])
    first = sample_c4_blocks(dataset, IntegerTokenizer(), sequence_length=4, sample_count=3, seed=7)
    second = sample_c4_blocks(dataset, IntegerTokenizer(), sequence_length=4, sample_count=3, seed=7)
    assert first.shape == (3, 4)
    assert first.tolist() == second.tolist()


def test_requested_mmlu_tasks():
    assert requested_tasks(None) == ["mmlu"]
    assert requested_tasks(["abstract_algebra", "mmlu_anatomy"]) == [
        "mmlu_abstract_algebra",
        "mmlu_anatomy",
    ]
    with pytest.raises(ValueError, match="unique"):
        requested_tasks(["anatomy", "mmlu_anatomy"])


def test_summarize_mmlu_uses_group_accuracy():
    results = {
        "groups": {"mmlu": {"acc,none": 0.4}, "mmlu_stem": {"acc,none": 0.3}},
        "results": {"mmlu_anatomy": {"acc,none": 0.5}},
    }
    assert summarize_mmlu(results) == {
        "accuracy": 0.4,
        "category_accuracies": {"stem": 0.3},
        "subject_accuracies": {"anatomy": 0.5},
    }


def test_summarize_mmlu_weights_subject_subset():
    results = {
        "results": {
            "mmlu_a": {"acc,none": 0.25},
            "mmlu_b": {"acc,none": 0.75},
        },
        "n-samples": {
            "mmlu_a": {"effective": 1},
            "mmlu_b": {"effective": 3},
        },
    }
    assert summarize_mmlu(results)["accuracy"] == pytest.approx(0.625)


def test_mmlu_requires_the_official_dataset_path():
    validate_mmlu_results_dataset({"configs": {"mmlu_anatomy": {"dataset_path": "cais/mmlu"}}})
    with pytest.raises(RuntimeError, match="official MMLU protocol"):
        validate_mmlu_results_dataset({"configs": {"mmlu_anatomy": {"dataset_path": "hails/mmlu_no_train"}}})


def test_load_tokenizer_uses_transformers_native_dispatch(monkeypatch):
    class StubTokenizer:
        pad_token_id = None
        pad_token = None
        eos_token = "<eos>"

    captured = {}

    def fake_from_pretrained(model_path, **kwargs):
        captured["model_path"] = model_path
        captured["kwargs"] = kwargs
        return StubTokenizer()

    monkeypatch.setattr(runtime, "maybe_patch_model_before_load", lambda model_path: None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", fake_from_pretrained)

    tokenizer = runtime.load_tokenizer("checkpoint", trust_remote_code=True)

    assert captured == {
        "model_path": "checkpoint",
        "kwargs": {"trust_remote_code": True},
    }
    assert tokenizer.pad_token == tokenizer.eos_token
