---
orphan: true
---

<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Region modes: install from a wheel built at a tag (experimental)

You want region modes from a wheel that is built at a tag, and you want to know that the wheel works before you
use it. This page builds the wheel with the repository's own script, installs it into a clean environment, and
runs the compile-only checks of region modes against the installed package. Nothing on it needs a device. The
ordinary install of FlyDSL is [`../installation.rst`](../installation.rst); the reference for region modes is
[`region_modes.md`](region_modes.md).

The numbers on this page are those of a run of the steps below on the tag `region-v0.10`, with `patchelf` 0.19.3, except the first row of
section 3, which is counted on a compile-only run of the source tree this page ships with. The steps are run again
on the tag of the next version, and the numbers are then replaced.

Words used here: a *wheel* is the installable package file built by `scripts/build_wheels.sh`; the *tag* is the
release tag of a version; a *checkout of the tag* is a clean copy of the repository at that tag; the *run* is the steps
below done in order.

## What comes from the wheel and what from a checkout

| Piece | Where it comes from |
| --- | --- |
| `flydsl` (`fx.region`, `fx.rocdl.mir`, `flydsl.experimental.register_allocation`, the region report and lock) | the wheel |
| `tools/asm2region.py`, `tools/region_report.py`, `tools/region_compare.py` (and `tools/asm2raw.py`) | a checkout of the tag; `asm2region.py` and `region_compare.py` do not import `flydsl` themselves |
| `.claude/skills/region-modes/scripts/*.py` (`hotloop.py`, `compare_listing.py`, `run_arm.py`) | a checkout of the tag |
| `examples/experimental/region_modes/`, `examples/experimental/region_kernels/` | a checkout of the tag |
| `llvm-objdump`, `llc`, `llvm-mc` | an LLVM install; the wheel ships none. Point `REF_LLVM` at it |

## 1. Build the wheel

The wheel is built by the repository's own script, against an LLVM/MLIR install, from a clean copy of the tag:

```bash
PYTHON_VERSIONS=3.10 MLIR_PATH=/path/to/llvm-project/mlir_install bash scripts/build_wheels.sh
```

`MLIR_PATH` defaults to `./llvm-project/mlir_install`; `scripts/build_llvm.sh` builds that install (see the
repository `README.md`). Without `PYTHON_VERSIONS` the script builds for every Python version of its list. It
checks the glibc of the build machine (`EXPECTED_GLIBC`, default 2.35). The build takes about 3.5 minutes against
an existing LLVM install; the version comes from git (the run built in a clone of the tag).

The script builds `flydsl-<version>-cp310-cp310-linux_x86_64.whl` (83 MB) and ends with a manylinux repair
(`auditwheel repair`), which needs `patchelf` 0.14.5 or newer on the `PATH`. The repaired
`flydsl-<version>-cp310-cp310-manylinux_2_35_x86_64.whl` (84 MB) is then the only file in `dist/`, and it is the
wheel the checks below install. The repair leaves the ROCm runtime out on purpose (`libamdhip64.so.7`) and copies
`liblzma` and `libzstd` into `flydsl.libs/`. The tag `manylinux_2_35` comes from the glibc symbols of the build
machine (Ubuntu 22.04, glibc 2.35): the machine that installs the wheel needs glibc 2.35 or newer. With an older
`patchelf` the repair stops and the script exits 1; the `linux_x86_64` wheel it built is intact, and the checks
below give the same results on it.

## 2. Install it in a clean environment

```bash
python3.10 -m venv venv
venv/bin/python -m pip install --no-deps <the wheel file>
venv/bin/python -c "import flydsl; print(flydsl.__file__)"
```

The install takes about 10 seconds and 310 MB.

The wheel has no required dependencies (`install_requires` is empty); the run made `torch` 2.8 and `numpy` 2.2.6
visible to the venv from another environment, behind the venv's own packages. `import flydsl` imports `numpy` and
`torch`: install both into the venv, or make them visible to it, before the import above. The printed path must be under
`venv`: with no source tree and no `PYTHONPATH`, the package that is imported is the installed one. Run the checks with
`python -I` so that the current directory is not on the path.

## 3. Check it against the installed package

From a checkout of the tag, with the Python of the venv (and `REF_LLVM` set for the tools that read a code object):

```bash
venv/bin/python -I examples/experimental/region_kernels/compile_all.py --arch gfx950 --check
```

| Check | Result |
| --- | --- |
| `compile_all.py --arch gfx950 --check` | 12 of 12 cases within `numbers.json`, 12 code objects |
| the `compile_demo()` of every `examples/experimental/region_modes/NN-*.py` (what `tests/unit/test_region_examples.py` runs) | gfx942 11 pass, gfx950 11 pass, 0 skipped (example 07 lifts and needs `REF_LLVM`) |
| `tools/region_report.py` over the gfx942 reports | exit 1, as the reports call for: one entry is not ok, the region `mix` of example 03, a violation shown on purpose |
| `tools/region_compare.py -- compile_all.py --arch gfx950 --case fp8_gemm_8wave/small512` | one table, for the region `kpipe`; both compiles import `flydsl` from the install |
| `tools/asm2region.py` with `--slice 0:16` on a code object of `compile_all.py` | 5 files written |

One thing to know: `region_compare.py` cannot take an example as its program: the examples assert their own region state, so the auto
build of one fails by design; use `compile_all.py` cases.

## What this does not show

- A run on a device: every check compiles; the output of a kernel is checked on a device by the author.
- gfx950 beyond compile: see [`region_modes_limits.md`](region_modes_limits.md).
- A wheel for a glibc older than 2.35 (a build inside an older manylinux image), an install from an index (`pip
  install flydsl` and the dependency resolution it does), and Python versions other than 3.10.
- The LLVM build: the wheel was built against an existing install, so no step of `scripts/build_llvm.sh` is
  covered.
