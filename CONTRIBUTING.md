# Contributing to LoDiQ

Thank you for helping improve LoDiQ. Keep changes focused, reproducible, and
compatible with the reference implementation unless a behavior change is
explicitly documented.

## Development setup

Use Python 3.11 in an isolated environment. The exact research stack is listed
in `requirements.txt`; package and test dependencies can be installed with:

```bash
python -m pip install -e ".[eval,dev]"
```

The portable MXFP4 and NVFP4 paths do not require a compiled extension. Native
SM120 kernels require CUDA 12.8 or newer, an RTX 50-series GPU, and the pinned
CUTLASS revision documented in the repository.

## Before submitting a change

Run the portable test suite without writing local cache files:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider
```

Changes to CUDA/CUTLASS code should also rebuild the affected extension from a
clean build directory and run its native parity tests. Changes to training,
packing, or checkpoint loading should include a deterministic regression test
that compares against the existing reference behavior.

Please also ensure that:

- public commands and configuration remain free of machine-specific paths;
- datasets, model weights, caches, logs, profiles, and generated binaries are
  not committed;
- new dependencies are declared in `pyproject.toml` and reflected in the
  reproducibility environment when appropriate;
- user-facing behavior and limitations are documented; and
- code, comments, tests, and documentation use clear technical English.

Keep commits small enough to review and describe both the intended behavior
and the validation performed.
