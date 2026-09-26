from pathlib import Path

from lodiq.models.checkpoint import CheckpointKind, FourBitBackend, classify_checkpoint


def test_plain_directory_is_bf16(tmp_path: Path):
    assert classify_checkpoint(tmp_path).kind is CheckpointKind.BF16


def test_packed_pair_is_lodiq(tmp_path: Path):
    (tmp_path / "lodiq_packed_rtn.json").write_text("{}")
    (tmp_path / "lodiq_packed_rtn.safetensors").write_bytes(b"x")
    result = classify_checkpoint(tmp_path)
    assert result.kind is CheckpointKind.FOUR_BIT
    assert result.backend is FourBitBackend.LODIQ_PACKED


def test_packed_nvfp4_pair_is_lodiq(tmp_path: Path):
    (tmp_path / "lodiq_packed.json").write_text('{"format":"lodiq_packed_nvfp4_v1"}')
    (tmp_path / "lodiq_packed.safetensors").write_bytes(b"x")
    result = classify_checkpoint(tmp_path)
    assert result.kind is CheckpointKind.FOUR_BIT
    assert result.backend is FourBitBackend.LODIQ_PACKED


def test_packed_int4_pair_is_lodiq(tmp_path: Path):
    (tmp_path / "lodiq_packed.json").write_text('{"format":"lodiq_packed_int4_v1"}')
    (tmp_path / "lodiq_packed.safetensors").write_bytes(b"x")
    result = classify_checkpoint(tmp_path)
    assert result.kind is CheckpointKind.FOUR_BIT
    assert result.backend is FourBitBackend.LODIQ_PACKED
