import torch
import pytest
from types import SimpleNamespace

from lodiq.data.cache import (
    TOPK_REMAINDER_CACHE_FORMAT,
    TOPK_REMAINDER_CACHE_KIND,
    TOPK_REMAINDER_CACHE_MODE,
    TOPK_TAIL_CACHE_FORMAT,
    load_cache_samples,
    validate_topk_remainder_cache_info,
    validate_topk_tail_cache_info,
)
from lodiq.training.losses import batch_loss
from lodiq.training.compact_kl import (
    build_topk_remainder_targets,
    topk_remainder_kl_loss,
    topk_remainder_log_distribution,
)
from lodiq.training.topk_tail import (
    build_topk_tail_targets,
    topk_tail_kl_loss,
    topk_tail_log_distribution,
)
from scripts.build_cache import attach_teacher_topk


class _ToyCausalLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 13, hidden_size: int = 7):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, hidden_size)
        self.projection = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        del attention_mask, use_cache
        return SimpleNamespace(logits=self.projection(self.embedding(input_ids)))


def test_topk_remainder_distribution_matches_full_vocab_partition():
    logits = torch.tensor([[4.0, 1.0, -1.0, 0.0], [0.5, 2.0, 1.0, -2.0]])
    indices, log_probs = build_topk_remainder_targets(logits, top_k=2)
    full_log_probs = torch.log_softmax(logits, dim=-1)
    expected_selected = full_log_probs.gather(-1, indices)
    assert torch.allclose(log_probs[:, :-1], expected_selected, atol=1e-6)
    assert torch.allclose(log_probs.exp().sum(dim=-1), torch.ones(logits.shape[0]), atol=1e-6)


def test_top16_plus_remainder_kl_matches_exact_coarsened_distribution():
    teacher_logits = torch.linspace(3.0, -2.0, 20).unsqueeze(0)
    student_logits = teacher_logits.flip(-1) * 0.7
    indices, teacher_log_probs = build_topk_remainder_targets(
        teacher_logits, top_k=16
    )

    teacher_probs = torch.softmax(teacher_logits.float(), dim=-1)
    student_probs = torch.softmax(student_logits.float(), dim=-1)
    selected_teacher = teacher_probs.gather(-1, indices)
    selected_student = student_probs.gather(-1, indices)
    teacher_remainder = 1.0 - selected_teacher.sum(-1)
    student_remainder = 1.0 - selected_student.sum(-1)
    expected = (
        selected_teacher * (selected_teacher.log() - selected_student.log())
    ).sum(-1) + teacher_remainder * (
        teacher_remainder.log() - student_remainder.log()
    )

    actual = topk_remainder_kl_loss(
        student_logits, indices, teacher_log_probs
    )
    torch.testing.assert_close(actual, expected.mean(), rtol=1e-6, atol=1e-6)


def test_compact_teacher_cache_uses_int32_indices_and_fp16_partition():
    torch.manual_seed(19)
    model = _ToyCausalLM(vocab_size=23)
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    sample = {
        "id": "sample",
        "input_ids": input_ids,
        "target_positions": torch.arange(input_ids.shape[1] - 1),
        "total_tokens": input_ids.shape[1],
        "supervised_tokens": input_ids.shape[1] - 1,
    }

    [cached] = attach_teacher_topk(
        model,
        [sample],
        top_k=16,
        device=torch.device("cpu"),
        split="test",
        chunk_tokens=2,
    )

    indices = cached["topk_indices"]
    log_probs = cached["topk_remainder_log_probs"]
    token_count = input_ids.shape[1] - 1
    assert indices.dtype == torch.int32
    assert indices.shape == (token_count, 16)
    assert log_probs.dtype == torch.float16
    assert log_probs.shape == (token_count, 17)
    assert torch.allclose(
        log_probs.float().exp().sum(-1),
        torch.ones(token_count),
        rtol=2e-3,
        atol=2e-3,
    )
    compact_bytes = indices.numel() * indices.element_size()
    compact_bytes += log_probs.numel() * log_probs.element_size()
    assert compact_bytes == token_count * (16 * 4 + 17 * 2)
    assert "topk_tail_log_probs" not in cached


def test_topk_remainder_kl_is_zero_for_identical_logits():
    teacher_logits = torch.randn(5, 11)
    indices, teacher_log_probs = build_topk_remainder_targets(teacher_logits, top_k=3)
    loss = topk_remainder_kl_loss(teacher_logits, indices, teacher_log_probs)
    assert torch.allclose(loss, torch.zeros_like(loss), atol=1e-6)


def test_topk_remainder_detects_changed_remainder_mass_with_same_topk_ratios():
    teacher_logits = torch.tensor([[5.0, 4.0, 0.0, -1.0]])
    indices, teacher_log_probs = build_topk_remainder_targets(teacher_logits, top_k=2)
    # Adding the same constant only to both selected tokens leaves their old
    # within-top-k softmax unchanged, but must change the tail probability.
    student_logits = torch.tensor([[6.0, 5.0, 0.0, -1.0]])
    student_log_probs = topk_remainder_log_distribution(student_logits, indices)
    assert torch.allclose(
        torch.log_softmax(student_logits.gather(-1, indices), dim=-1),
        torch.log_softmax(teacher_logits.gather(-1, indices), dim=-1),
        atol=1e-6,
    )
    assert not torch.allclose(student_log_probs[:, -1], teacher_log_probs[:, -1])
    assert topk_remainder_kl_loss(student_logits, indices, teacher_log_probs).item() > 1e-4


@pytest.mark.parametrize(
    "target_field",
    ["topk_remainder_log_probs", "topk_tail_log_probs"],
)
def test_batched_compact_loss_is_chunk_invariant_and_reads_new_or_legacy_field(
    target_field,
):
    torch.manual_seed(7)
    model = _ToyCausalLM()
    samples = []
    for input_ids in (torch.tensor([[1, 2, 3, 4]]), torch.tensor([[5, 6, 7]])):
        logits = model(input_ids=input_ids).logits[0, :-1]
        indices, log_probs = build_topk_remainder_targets(logits, top_k=3)
        samples.append(
            {
                "input_ids": input_ids,
                "target_positions": torch.arange(input_ids.shape[1] - 1),
                "topk_indices": indices.to(torch.int32),
                target_field: log_probs,
                "total_tokens": input_ids.shape[1],
                "supervised_tokens": input_ids.shape[1] - 1,
            }
        )
    loss_one, details_one = batch_loss(
        model,
        samples,
        torch.device("cpu"),
        chunk_tokens=1,
    )
    loss_all, details_all = batch_loss(
        model,
        samples,
        torch.device("cpu"),
        chunk_tokens=64,
    )
    assert torch.allclose(loss_one, loss_all, atol=1e-6)
    assert torch.allclose(loss_all, torch.zeros_like(loss_all), atol=1e-6)
    assert "topk_remainder_kl_loss" in details_one
    assert "topk_remainder_kl_loss" in details_all
    assert "topk_tail_kl_loss" not in details_one


def test_deprecated_topk_tail_api_reexports_canonical_implementation():
    logits = torch.randn(3, 9)
    canonical_indices, canonical_log_probs = build_topk_remainder_targets(
        logits,
        top_k=4,
    )
    legacy_indices, legacy_log_probs = build_topk_tail_targets(logits, top_k=4)
    assert torch.equal(legacy_indices, canonical_indices)
    assert torch.equal(legacy_log_probs, canonical_log_probs)
    assert torch.equal(
        topk_tail_log_distribution(logits, canonical_indices),
        topk_remainder_log_distribution(logits, canonical_indices),
    )
    assert torch.equal(
        topk_tail_kl_loss(logits, canonical_indices, canonical_log_probs),
        topk_remainder_kl_loss(logits, canonical_indices, canonical_log_probs),
    )


def test_current_and_legacy_compact_cache_schemas_are_accepted():
    with pytest.raises(RuntimeError, match="rebuild"):
        validate_topk_remainder_cache_info(
            {"cache_mode": "topk", "top_k": 16},
            "train",
        )
    validate_topk_remainder_cache_info(
        {
            "cache_mode": TOPK_REMAINDER_CACHE_MODE,
            "cache_format": TOPK_REMAINDER_CACHE_FORMAT,
            "cache_kind": TOPK_REMAINDER_CACHE_KIND,
            "top_k": 16,
        },
        "train",
    )
    validate_topk_remainder_cache_info(
        {
            "cache_mode": "topk_tail",
            "cache_format": TOPK_TAIL_CACHE_FORMAT,
            "cache_kind": "structured_fullseq_topk_tail",
            "top_k": 16,
        },
        "train",
    )


def test_legacy_cache_samples_receive_canonical_field_on_load(tmp_path):
    path = tmp_path / "legacy.pt"
    legacy_log_probs = torch.randn(2, 17, dtype=torch.float16)
    torch.save(
        {
            "info": {},
            "samples": [{"topk_tail_log_probs": legacy_log_probs}],
        },
        path,
    )

    [sample] = load_cache_samples(path)

    assert sample["topk_tail_log_probs"] is sample["topk_remainder_log_probs"]
    validate_topk_tail_cache_info(
        {
            "cache_mode": "topk_tail",
            "cache_format": TOPK_TAIL_CACHE_FORMAT,
            "cache_kind": "structured_fullseq_topk_tail",
            "top_k": 16,
        },
        "train",
    )
