from __future__ import annotations

import sys

import pytest

from lodiq.cli import _usage
from scripts.train import parse_args


def test_top_level_usage_aligns_long_command_names() -> None:
    usage = _usage()
    assert "build-mxfp4-cutlass  build the optional" in usage


def test_train_help_renders_public_profiles(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["lodiq train", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        parse_args()
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--profile {lite,pro,max}" in output
    assert "Lite=0%, Pro=50% GRCA, Max=100%" in output
    assert "default: Pro" in output
    assert "--quant-format {mxfp4,nvfp4,int4}" in output
