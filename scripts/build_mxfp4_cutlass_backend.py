"""Build the optional SM120 CUTLASS MXFP4 extension."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LoDiQ's optional SM120 CUTLASS MXFP4 backend.")
    parser.add_argument("--cutlass", type=Path, default=None, help="CUTLASS checkout (or LODIQ_CUTLASS_ROOT)")
    parser.add_argument("--build-dir", type=Path, default=Path("build/mxfp4_cutlass_sm120"))
    parser.add_argument("--python", default=os.environ.get("LODIQ_PYTHON", "python"))
    parser.add_argument("--cmake", default=os.environ.get("LODIQ_CMAKE", "cmake"))
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / "lodiq" / "kernels" / "mxfp4_cutlass_sm120"
    build_dir = args.build_dir.resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    cutlass = args.cutlass or os.environ.get("LODIQ_CUTLASS_ROOT")
    if cutlass is None:
        raise SystemExit("Pass --cutlass or set LODIQ_CUTLASS_ROOT")
    configure = [
        args.cmake,
        "-S", str(source),
        "-B", str(build_dir),
        f"-DPython3_EXECUTABLE={args.python}",
        f"-DCMAKE_CUDA_HOST_COMPILER={os.environ.get('CXX', 'g++')}",
        f"-DCUTLASS_ROOT={Path(cutlass).resolve()}",
    ]
    build = [args.cmake, "--build", str(build_dir), "--parallel"]
    print(" ".join(configure))
    subprocess.run(configure, check=True)
    subprocess.run(build, check=True)
    print("built=lodiq/_lodiq_mxfp4_cutlass*.so")


if __name__ == "__main__":
    main()
