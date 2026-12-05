# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Print which flydsl and which LLVM this process loads (evidence header)."""

import os
import subprocess
import sys


def describe() -> dict:
    import flydsl
    from flydsl._mlir._mlir_libs import _mlirDialectsFly as fly

    info = {
        "python": sys.version.split()[0],
        "flydsl": flydsl.__version__,
        "flydsl_file": flydsl.__file__,
        "fly_ext": fly.__file__,
        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
        "FLYDSL_RUNTIME_CACHE_DIR": os.environ.get("FLYDSL_RUNTIME_CACHE_DIR"),
        "FLYDSL_GPU_ARCH": os.environ.get("FLYDSL_GPU_ARCH"),
        "COMPILE_ONLY": os.environ.get("COMPILE_ONLY"),
    }
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(flydsl.__file__))))
    try:
        info["worktree_head"] = subprocess.run(
            ["git", "-C", root, "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        info["worktree_head"] = "?"
    cache = os.path.join(os.environ.get("FLY_BUILD_DIR") or os.path.join(root, "build-fly"), "CMakeCache.txt")
    if os.path.isfile(cache):
        for line in open(cache):
            if line.startswith(("MLIR_DIR:", "LLVM_DIR:")):
                info[line.split(":")[0]] = line.strip().split("=", 1)[1]
    return info


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # no argument parser: it takes no arguments; --help would run it
        print("usage: whoami.py")
        print("Prints which flydsl and which LLVM this process loads.")
        sys.exit(0)
    for k, v in describe().items():
        print(f"[whoami] {k} = {v}")
