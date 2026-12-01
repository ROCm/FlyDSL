<div align="center" id="logo">
<picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ROCm/FlyDSL/main/docs/assets/flydsl_logo_dark.png">
  <img src="docs/assets/flydsl_logo.png" alt="FlyDSL" width="400">
</picture>

[![Benchmark](https://img.shields.io/github/actions/workflow/status/ROCm/FlyDSL/flydsl.yaml?branch=main&label=Benchmark&logo=githubactions&logoColor=white)](https://github.com/ROCm/FlyDSL/actions/workflows/flydsl.yaml)
[![Dashboard](https://img.shields.io/badge/Performance-Dashboard-blue?logo=speedtest&logoColor=white)](https://rocm.github.io/FlyDSL/ci-dashboard/)
[![Docs](https://img.shields.io/badge/Docs-rocm.github.io%2FFlyDSL-blue?logo=readthedocs&logoColor=white)](https://rocm.github.io/FlyDSL)

[![downstream: ATOM](https://img.shields.io/github/check-runs/ROCm/FlyDSL/main?nameFilter=atom-mono%20unit%20tests&label=downstream%3A%20ATOM&logo=amd)](https://github.com/ROCm/FlyDSL/actions/workflows/flydsl.yaml?query=branch%3Amain)
[![downstream: SGLang](https://img.shields.io/github/check-runs/ROCm/FlyDSL/main?nameFilter=sgl-amd-mono%20unit%20tests&label=downstream%3A%20SGLang&logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAACMAAAAoCAYAAAB0HkOaAAAIxUlEQVR42rWYeXBV9RXHv%2Bd3l5e352V%2F2YCEhLiQoE%2BWQJoQFyAVbRwbhnbUdtoRZ6y1VYuddqQhaltBHWdsrTKjFZIYbYIUASvVDiQ4KGpBBKUqIRAJWSHJy0vecrfTPyCOIoQEwv373vP73O8553vOvYTLeDEgCLAAwu7bZqYMdhzLVj2qObvk2vb4R9%2FpB%2FO37qfLBVINiBrAqpufPoP6ulaBpBskhyvRMjWTI%2BF2d5K7aUFx2guJzxzuJIAvG8yoIq%2FMTS5BcGDbtDkLvFlLl8Hhz4QZjaD3o91o29yAmBHZNefaxHv%2F%2FuLx%2F9UA1uUAIQZoe9WVCRvypK69D%2F%2BYueewxl1fWOZXB9ns%2BMzi%2FmNmzzuvaW%2FMTeGtxe5X%2BI%2FTkwFAmmyYhWWQp7XDukEfuC8rL%2F%2B22auf0VnXFD0yQmxZsHSd9NAQefOuEAzm1uaduYrdtfu5ymCbmGyYvhYwSMCIGTemzStlxekWpqZBSDKICCQEhKLADAXJP7eUnL4EZ0%2FHUCGmlqmTDlMFWCCCIMTbfAkEZhDRd7qGLQuK08Wqw8VaTPNAGpAmHaapCgIWgy30hru7GEIwn9XCDAZJEmLBAYqGghTnUE8hKWxMOkxyLwiwIDttW7ve20mRvm5WHE5Yhg62LLBpgk0TksdrHd%2F5FkdCwYHULM%2FH%2BKBVn3SY8haY1YBIKL2pvquj49AnT1UrpqFrtoQkS3G6oLo9bEtKNY9u28StG%2BtFWpq3viALH1MNLDpfe57JLV%2BK4b1akp5v9vZsS8%2FLz8tYVAl75lSYkRH0fvAuvmr%2BN2S79FrZvOTf%2Bp5tO%2F6tsxig6jLIZ0NVA%2BJigQBg280zffUF0uMbcnFwQ4Fq1OZLgw35aNlennQ3PxHwnvdBAIAkoW%2FlrW7essKBS6zvb8bdVnVlWsM1Pn3HktTHmKvjznU%2FjUq6obIgUfm89T5dM24mSaTBsiKKTdqfOjWttnyt9x26%2BpB2MUDrAlAAIE6L%2F75DxeacLOX2a4v6tqyugVVzOjX8rUHZOC9zpj7Q9YZ%2Fev40f3kF7GkZ0IOD6Ny9Ax37PjR9aZ61FWX2p6imYwATrKOdZZDLW2DUFnp2OuJE5o3XuSri%2F9ZxhM9Vk5sqCxLX50ltH957C2vH9se4r9Xk7i9M7j1scs%2BX%2Bv4%2F%2F8p69UobN1ekPMTVfsc3C3w8IABQW%2BhZsjkQz803JT3IT2fazxdDDH12%2BDcZefnTilY%2BZggSaqz%2FlNBCQREb7Bd6aEguWvFrK7t0EZ84dvLujgH3dAC0ehwwo4rUBRx%2Bm8A%2FoFLznJlqEz3UET1fpwpDM29PX7iEVbdbGNEIhCyDhAQhyadNKhaVplZUwoSS2318aJaQiMca9wzQugCU8hYY6wIOv81UdikqDRbk2B62H%2B%2FsHCvNQlJFqsOfSTAMInHWCwsBNnTYk1NJdjil1qPhFzYGvG%2FvuNG3mLls1AaIAWqsglRdBpkAvmcv9Poi3wKfpexXVKFOyVTunDG9%2B2NqgjmWmjIb1rAWCrpBAmevgWAGhIAxMgwzFrO8XtvrI2GzKDSI7f8q%2FWQNV2eupZqOfgKAMwc1zHWmypr8e1Xw%2FaSId7Nz5Ptn5fUdoJoLL08yg3b17mlZnv%2FDu0wQSWxZICIwM9g0IJwuq2tPC1gLn5w3P%2BuZlCc%2F3%2FfaLM%2FvXBHxp7d2jrh67k1%2BfM%2FeMMc06RoTtJw0%2FEhI0FUHHqkodz5PNR39490opeUzUg4PHGn9uWqPk1OLy01iJiIiSVGgJCRZXbubzYMvPC17fXG1OX7HG%2Br7p6K%2F7I69W5GsBGWTVrWeMCtjulglC%2FFTIchrjxPP5%2Baq95S8eWpLTfNQZHRjGA8MAUDdrPif2IzY%2BtzFtyJz0Q9gS0hiIzxMXe%2B14MjrdTCgvT03kHJf5rq2VgLw3wDk6%2FZCry%2F01LlVcUecU6xRFdq4cEXqAVr2tTkST3C%2BUSMgLQPM2kDCTTTY%2Fwdhd8yxu91qLBKBMRJq9yZ5GopL0v6a9OQXXaOBR20%2Bf6bXKwQf9XrkxopHMh%2BgxQdGGgGpCrAudsiCR2eIEHizJCl%2FY5Gt%2FK35vuLWh4pTIGhMQ6ub6V7dFIg3P12eej1XTdJO3VgF6VyuOLrtn2sIMkCvFzpTGoq8%2BtsLE9byk6nOiTj0uCbtGTBxoaBcfVrR2kLPjk1zvfv77%2FdnXwrMd3aEGsBa1gSTLpB3BqipCXI1IATRds1AQU%2B%2FkTkKeD5Fx%2FSZi%2FlI%2B3q2HIIGAOst2qMw24aHkE6Pfsfcxt3aE4YZVevQnbMTe%2FoG7F6%2FK9Z%2BpIejw1GMaCL30ztysjuDiuFwALkBW9C%2F8sDIBGJPTJGGEm88BvT1bGjzTZDEbAFCSGB4iK0wAA0kmMBQVOVE1hTX6gWJjjdpQ3t00pRpLoNU3gLj5Z6Rn%2BXNyL81665fQBICst0JIzIMFjJk1eYgsMOIhEGKgrbG9b7Ozz5aGS3y7QNwlAEaqw7FRJOkR400W%2BYUM%2Fvm2%2FWMBdezkJkzShdxUsEVYGOYFZed%2FcVlnL6k0vQUXG1pYc0ZDJNrPGmYcM0IgmHquoRYlPf95REyYxEkFy%2FCl5tegmJ3k6nHcGRrPWaveo7MmCZIwGJBfFGtfaHL1EA2jw%2FHttZh4PBBzK55CVpfJ4JHDiGr%2FBZc%2FcAahDracHTTi7B5E2CZ46%2FLCcOQDNZHQvDPXwzF6UH75pfRvec%2FsMUnwZV7FVrXPwU5zoG00qXQhocgxCWY3gVhCBIAy5adw9c9uAZmNIxY8BRylt4BmAbM6AgCDzwBe%2FZ0gIjBAFlMl8VnZEUOGad6xMn3d0FSZCTP%2Bh6MaAREhP6De5G%2BYCm00DD0ve9R9EQ7CZts2WURPWMPY%2BZswj6zaU5ChhaJ%2FRNCFFogwWwRkTh9EBHYMgESEAALNk%2BmpMatLp%2Bv1lFNV3jSTO%2Bb1r5uRUDJ%2BLT1KtOw4qCcLurT341n1kcCK1DgTFB6Srf0tBON7%2Bfh%2FwHqKNfKQvEr4wAAAABJRU5ErkJggg%3D%3D)](https://github.com/ROCm/FlyDSL/actions/workflows/flydsl.yaml?query=branch%3Amain)
[![downstream: vLLM](https://img.shields.io/github/check-runs/ROCm/FlyDSL/main?nameFilter=vllm%20unit%20tests&label=downstream%3A%20vLLM&logo=vllm)](https://github.com/ROCm/FlyDSL/actions/workflows/flydsl.yaml?query=branch%3Amain)

</div>

--------------------------------------------------------------------------------

## FlyDSL (Flexible layout python DSL)

> A Python DSL and a MLIR stack for authoring high‑performance GPU kernels with explicit layouts and tiling.

FlyDSL is the **Python front‑end** of the project: a *Flexible Layout Python DSL* for expressing
tiling, partitioning, data movement, and kernel structure at a high level.

**FlyDSL**: FlyDSL is powered by the Fly dialect:
an end‑to‑end, MLIR‑native compiler stack for GPU kernels. Its core is the `fly` dialect—a first‑class
layout IR with explicit algebra and coordinate mapping, plus a composable lowering pipeline to GPU/ROCDL.

## Overview

- **FlyDSL (Python DSL)**: author kernels in Python, compile them through the Fly dialect,
  and export compiled specializations as linkable C objects
  - Primary package: `python/flydsl/`
  - Kernel examples: `kernels/` (importable as `kernels.*` from a source checkout; not installed in the wheel)
- **Fly dialect**: the layout IR and compiler foundation
  - Core abstractions: `!fly.int_tuple`, `!fly.layout`, `!fly.coord_tensor`, `!fly.memref`
  - Algebra ops: composition/product/divide/partition + coordinate mapping ops
- **Embedded MLIR Python runtime** (`_mlir`)
  - No external `mlir` python wheel is required: MLIR python bindings are included with the FlyDSL package/build artifacts

### Repository layout

```text
FlyDSL/
├── scripts/                   # build & test scripts
│   ├── build_llvm.sh          # build LLVM/MLIR from source (applies thirdparty/llvm-extensions)
│   ├── llvm_extension.sh      # create/rebase an LLVM extension
│   ├── build.sh               # build FlyDSL (C++ + Python bindings)
│   ├── windows/               # build_llvm_windows.ps1, build_windows.ps1: the same on Windows
│   ├── run_tests.sh           # run tests
│   └── run_benchmark.sh       # run performance benchmarks
├── include/flydsl/            # C++ Fly/FlyROCDL dialect headers
├── lib/                       # C++ dialect implementation + Python bindings
├── python/
│   ├── flydsl/                # Python DSL sources
│   │   ├── expr/              # DSL expression API (typing, primitive, derived, arith, gpu, rocdl, math)
│   │   ├── compiler/          # JIT compilation pipeline (ast_rewriter, kernel_function, jit_function, backends/)
│   │   ├── runtime/           # Device runtime (device.py, device_runtime/)
│   │   ├── utils/             # Utilities (env, logger)
│   │   └── autotune.py        # Triton-style autotune module
│   └── mlir_flydsl/           # MLIR Python bindings (built, not edited)
├── examples/                  # Runnable examples
│   ├── 01-vectorAdd.py        # Vector addition with layout algebra
│   ├── 02-tiledCopy.py        # Tiled copy with partitioned tensors
│   ├── 03-tiledMma.py         # Tiled MMA (GEMM) with MFMA atoms
│   └── 04-preshuffle_gemm.py  # Preshuffle GEMM end-to-end example
├── kernels/                   # Source-tree GPU kernels (not installed in the wheel)
├── tests/                     # All tests (kernels/, mlir/, unit/)
├── CMakeLists.txt             # top-level CMake
└── setup.py                   # Python packaging
```

## Getting started

### Prerequisites

- **Python**: Python 3.10+ with `pip`
- **ROCm**: required for GPU execution, tests, and benchmarks (tested on ROCm 6.x, 7.x)

### Install FlyDSL

For most users, install the published package directly:

```bash
python -m pip install flydsl
```

### Verify the install

```bash
python -c "import flydsl; print('FlyDSL installed')"
```

### Build from source

Build from source only if you are developing FlyDSL itself or need a custom MLIR/LLVM build.

Prerequisites for source builds:

- **Build tools**: `cmake` (>=3.20), C++17 compiler, optionally `ninja`
- **Python deps**: `nanobind`, `numpy`, `pybind11` (installed by `scripts/build_llvm.sh`; install them manually if you skip that step)
- **ROCm device bitcode**: `scripts/build.sh` bundles `amdgcn/bitcode/*.bc` from the ROCm found via
  `ROCM_PATH`/`ROCM_ROOT`/`ROCM_HOME` or `/opt/rocm`, so kernels calling `__ocml_*` compile wherever the
  package is later installed. Override with `-DFLYDSL_ROCM_BITCODE_DIR=<dir>`; skipping it only means
  those kernels need `FLYDSL_COMPILE_ROCM_PATH` or `ROCM_PATH` set at compile time.

```bash
# Clone ROCm LLVM and build MLIR (takes ~30min with -j64)
bash scripts/build_llvm.sh -j64

# Build FlyDSL C++ dialects, compiler passes, and Python bindings
bash scripts/build.sh -j64

# Install in development mode
python -m pip install -e .
```

If you already have an MLIR build with Python bindings enabled, point to it instead:

```bash
python -m pip install nanobind numpy pybind11  # build.sh does not install these
export MLIR_PATH=/path/to/llvm-project/build-flydsl/mlir_install
MLIR_PATH=$MLIR_PATH bash scripts/build.sh -j64
python -m pip install -e .
```

> **Note**: If `MLIR_PATH` is set in your environment pointing to a wrong LLVM build, `unset MLIR_PATH` first.

The build scripts use `python3` on `PATH` by default. Set `PYTHON_EXECUTABLE`
to select another Python 3.10+ interpreter (including a virtual environment):

```bash
PYTHON_EXECUTABLE=/path/to/venv/bin/python bash scripts/build_llvm.sh -j64
PYTHON_EXECUTABLE=/path/to/venv/bin/python bash scripts/build.sh -j64
```

LLVM's Python dependencies are installed into that interpreter's environment.
Both CMake Python detection passes are pinned to it. Builds launched by
`python -m pip` or `python setup.py` use that Python interpreter instead of
`PATH` or an inherited `PYTHON_EXECUTABLE`, so newly built bindings match the wheel ABI.
Use a separate `FLY_BUILD_DIR` for each Python version to avoid reusing old bindings.

### Build on Windows

Prerequisites:

- Visual Studio 2022 with the C++ tools and the C++ Clang tools, or pass
  `-ClangCl <path to clang-cl.exe>` to both scripts.
- CMake 3.20+, Ninja and Git on `PATH`.
- 64-bit Python 3.10+ in a venv with `setuptools` and `wheel`.
- In that venv, TheRock wheels for your GPU family
  (`--index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/`): `torch` first, then
  the matching `rocm[libraries,devel]==<rocm_sdk.__version__>`, then `rocm-sdk init`.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\build_llvm_windows.ps1 -Python .venv\Scripts\python.exe
powershell -ExecutionPolicy Bypass -File scripts\windows\build_windows.ps1 -Python .venv\Scripts\python.exe
$env:FLY_BUILD_DIR = "$PWD\build-fly"; .venv\Scripts\python setup.py bdist_wheel
```

Without a torch that sees the GPU, set `FLYDSL_GPU_ARCH` (for example `gfx1201`).
AOT export (`export_to_c`) writes a COFF `.obj`; link it with `amdhip64.lib`
(see [docs/api/compiler.rst](docs/api/compiler.rst)).

### Run tests

Tests and examples require `pytest`, `pandas`, and a ROCm build of `torch` (not installed by `pip install -e .`):

```bash
python -m pip install pytest pandas
# torch must be a ROCm build matching your ROCm version (rocm7.2 shown):
python -m pip install torch --index-url https://download.pytorch.org/whl/rocm7.2

# Run GEMM correctness tests (fast, ~15s)
python -m pytest tests/kernels/test_preshuffle_gemm.py -m "not large_shape"

# Run performance benchmarks
bash scripts/run_benchmark.sh
```

**Test layout, pytest markers, and environment variables** used by the suite are documented in [**`tests/README.md`**](tests/README.md) .

### Quick reference

```bash
# Install from PyPI:
python -m pip install flydsl

# Full source build from scratch:
bash scripts/build_llvm.sh -j64   # one-time: build LLVM/MLIR
bash scripts/build.sh -j64        # build FlyDSL
python -m pip install -e .        # install in dev mode
bash scripts/run_tests.sh         # verify

# Rebuild after code changes (C++ only):
bash scripts/build.sh -j64

# Rebuild after Python-only changes:
# No rebuild needed — editable install picks up changes automatically.
```

### Troubleshooting

- **Wrong LLVM picked up** (`std::gcd not found`, `redeclaration` errors)
  - `unset MLIR_PATH` and let `build.sh` auto-detect, or set it to the correct path.

- **`No module named flydsl`**
  - Run `python -m pip install flydsl`. For source checkouts, run `python -m pip install -e .` after building.

- **MLIR `.so` load errors**
  - Add MLIR build lib dir to the loader path:

    ```bash
    export LD_LIBRARY_PATH=$(pwd)/build-fly/python_packages/flydsl/_mlir/_mlir_libs:$LD_LIBRARY_PATH
    ```

## Claude Code plugin

The skills under [`.claude/skills/`](.claude/skills) for authoring, debugging, profiling and optimizing FlyDSL kernels are also published as a [Claude Code](https://claude.com/claude-code) plugin, so you can use them outside this checkout:

```
/plugin install flydsl --marketplace ROCm/FlyDSL
```

Or from the shell: `claude plugin marketplace add ROCm/FlyDSL && claude plugin install flydsl@flydsl`. Skills are invoked as `/flydsl:<skill>` (e.g. `/flydsl:debug-flydsl-kernel`); update with `claude plugin update flydsl@flydsl`.

## Documentation

**Full documentation: [rocm.github.io/FlyDSL](https://rocm.github.io/FlyDSL)**

| **Topic** | **Description** | **Guide** |
|---|---|---|
| Architecture | Compilation pipeline, project structure, environment config | [Architecture Guide](docs/architecture_guide.md) |
| Layout System | FlyDSL layout algebra — Shape, Stride, Layout, Coord, all operations | [Layout Guide](docs/layout_system_guide.md) |
| Kernel Authoring | Writing GPU kernels — `@flyc.kernel`, `@flyc.jit`, expression API, MlirModule, tiled copies, MFMA, shared memory | [Kernel Guide](docs/kernel_authoring_guide.md) |
| Kernel Tuning | Performance tuning — tiling, LDS swizzle, prefetch, MFMA scheduling, profiling | [Tuning Guide](docs/kernel_tuning_guide.md) |
| Pre-built Kernels | Available kernels — GEMM, MoE, Softmax, Norm — config and usage | [Kernels Reference](docs/prebuilt_kernels_guide.md) |
| Testing & Benchmarks | Test infrastructure, benchmarking, performance comparison | [Testing Guide](docs/testing_benchmarking_guide.md) |

- **Kernel cache issues** (stale results after code changes)
  - The JIT disk cache auto-invalidates on source/closure changes; only needed for C++ pass or non-closure helper changes
  - Clear manually: `rm -rf ~/.flydsl/cache` or `export FLYDSL_RUNTIME_ENABLE_CACHE=0`

## 📐 Layout System

FlyDSL introduces a layout system to express complex data mapping patterns on GPUs (tiling, swizzling, vectorization).

### Core Abstractions

1.  **Shape**: The extent of dimensions (e.g., `(M, N)`).
2.  **Stride**: The distance between elements in memory (e.g., `(1, M)` for column-major).
3.  **Layout**: A pair of `(Shape, Stride)` that maps a logical **Coordinate** to a physical linear **Index**.

Formula: `Index = dot(Coord, Stride) = sum(c_i * s_i)`

### Operations

*   **Construction**: `make_shape`, `make_stride`, `make_layout`, `make_coord`
*   **Mapping**:
    *   `crd2idx(coord, layout) -> index`: Convert logical coordinate to physical index.
    *   `idx2crd(index, layout) -> coord`: Convert physical index to logical coordinate.
*   **Inspection**: `size`, `cosize`, `rank`
*   **Algebra**:
    *   `composition(A, B)`: Compose layouts (A ∘ B).
    *   `product(A, B)`: Combine layouts (Logical, Tiled, Blocked, etc.).
    *   `divide(A, B)`: Partition layout A by B (Logical, Tiled, etc.).

## 🐍 Python API (`flydsl`)

### `@flyc.kernel` / `@flyc.jit` API

```python
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, gpu

@flyc.kernel
def my_kernel(arg_a: fx.Tensor, arg_b: fx.Tensor, n: fx.Constexpr[int]):
    tid = gpu.thread_idx.x
    bid = gpu.block_idx.x
    # ... kernel body using layout ops ...

@flyc.jit
def launch(arg_a: fx.Tensor, arg_b: fx.Tensor, n: fx.Constexpr[int],
           stream: fx.Stream = fx.Stream(None)):
    grid_x = (n + 255) // 256
    my_kernel(arg_a, arg_b, n).launch(
        grid=(grid_x, 1, 1),
        block=(256, 1, 1),
        stream=stream,
    )
```

### Compilation Pipeline

On first call, `@flyc.jit` traces the Python function into an MLIR module, then compiles it through `MlirCompiler`. The pass list is built by `RocmBackend._pipeline_parts()` in three stages — see [`docs/architecture_guide.md`](docs/architecture_guide.md#3-compilation-pipeline) for the per-pass table.

```text
Python Function (@flyc.kernel / @flyc.jit)
        │
        ▼  AST Rewriting + Tracing
   MLIR Module (fly, gpu, arith, scf, memref, vector dialects)
        │
        ▼  MlirCompiler.compile()
   ┌──────────────────────────────────────────────────────────┐
   │ A. pre_binary_fragments  (Fly → ROCDL)                   │
   │    fly-canonicalize → fly-rocdl-expand-ops →             │
   │    fly-layout-lowering → fly-int-swizzle-simplify →      │
   │    canonicalize → fly-convert-atom-call-to-ssa-form →    │
   │    fly-promote-regmem-to-vectorssa →                     │
   │    convert-fly-to-rocdl → canonicalize →                 │
   │    gpu.module(convert-scf-to-cf, cse,                    │
   │       convert-gpu-to-rocdl{...}, fly-rocdl-cluster-attr) │
   ├──────────────────────────────────────────────────────────┤
   │ B. binary_prep_fragments  (→ LLVM)                       │
   │    func.func(convert-scf-to-cf) →                        │
   │    convert-vector-to-llvm → gpu-to-llvm →                │
   │    reconcile-unrealized-casts                            │
   ├──────────────────────────────────────────────────────────┤
   │ C. binary_fragment                                       │
   │    fly-emit-gpu-binary                                   │
   └──────────────────────────────────────────────────────────┘
        │
        ▼
   Cached Compiled Artifact (ExecutionEngine)
```

Compiled kernels are cached to disk (`~/.flydsl/cache/`) and reused on subsequent calls with the same type signature.

## ⚙️ Hierarchical Kernel Control

FlyDSL keeps the tiling hierarchy explicit across block, warp, thread, and instruction scopes using layout algebra:

```python
import flydsl.expr as fx

# Define thread and value layouts for tiled copy
thr_layout = fx.make_layout((THR_M, THR_N), (1, THR_M))
val_layout = fx.make_layout((VAL_M, VAL_N), (1, VAL_M))

# Create tiled copy with vectorized atoms
copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
layout_thr_val = fx.raked_product(thr_layout, val_layout)
tile_mn = fx.make_tile(fx.make_layout(THR_M, 1), fx.make_layout(VAL_M, 1))
tiled_copy = fx.make_tiled_copy(copy_atom, layout_thr_val, tile_mn)

# Partition tensor across blocks and threads
thr_copy = tiled_copy.get_slice(tid)
partition_src = thr_copy.partition_S(block_tile_A)
partition_dst = thr_copy.partition_D(register_fragment)

# Execute copy
fx.copy(copy_atom, partition_src, partition_dst)
```

With per-level partitions, you can allocate register fragments, emit predicate masks, and schedule MFMA/vector instructions while retaining full knowledge of the execution hierarchy.

## 🧮 Minimal VecAdd Example

This condensed snippet mirrors `examples/01-vectorAdd.py`, showing how to define GPU kernels with layout algebra and tiled copies:

```python
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx

@flyc.kernel
def vectorAddKernel(
    A: fx.Tensor, B: fx.Tensor, C: fx.Tensor,
    block_dim: fx.Constexpr[int],
):
    bid = fx.block_idx.x
    tid = fx.thread_idx.x

    # Partition tensors by block
    tA = fx.logical_divide(A, fx.make_layout(block_dim, 1))
    tB = fx.logical_divide(B, fx.make_layout(block_dim, 1))
    tC = fx.logical_divide(C, fx.make_layout(block_dim, 1))

    tA = fx.slice(tA, (None, bid))
    tB = fx.slice(tB, (None, bid))
    tC = fx.slice(tC, (None, bid))

    tA = fx.logical_divide(tA, fx.make_layout(1, 1))
    tB = fx.logical_divide(tB, fx.make_layout(1, 1))
    tC = fx.logical_divide(tC, fx.make_layout(1, 1))

    # Load to registers, compute, store via copy atoms
    copyAtom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    rA = fx.make_rmem_tensor(1, fx.Float32)
    rB = fx.make_rmem_tensor(1, fx.Float32)
    rC = fx.make_rmem_tensor(1, fx.Float32)

    fx.copy_atom_call(copyAtom, fx.slice(tA, (None, tid)), rA)
    fx.copy_atom_call(copyAtom, fx.slice(tB, (None, tid)), rB)

    vC = fx.arith.addf(fx.memref_load_vec(rA), fx.memref_load_vec(rB))
    fx.memref_store_vec(vC, rC)
    fx.copy_atom_call(copyAtom, rC, fx.slice(tC, (None, tid)))

@flyc.jit
def vectorAdd(
    A: fx.Tensor, B: fx.Tensor, C: fx.Tensor,
    n: fx.Int32,  # dynamic int32
    const_n: fx.Constexpr[int],  # static int32, affects JIT cache-key
    stream: fx.Stream = fx.Stream(None),
):
    block_dim = 64
    grid_x = (n + block_dim - 1) // block_dim
    vectorAddKernel(A, B, C, block_dim).launch(
        grid=(grid_x, 1, 1), block=[block_dim, 1, 1], stream=stream,
    )

# Usage
n = 128
A = torch.randint(0, 10, (n,), dtype=torch.float32).cuda()
B = torch.randint(0, 10, (n,), dtype=torch.float32).cuda()
C = torch.zeros(n, dtype=torch.float32).cuda()
vectorAdd(A, B, C, n, n + 1, stream=torch.cuda.Stream())

torch.cuda.synchronize()
print("Result correct:", torch.allclose(C, A + B))
```

See `examples/` for more examples including tiled copy (`02-tiledCopy.py`), tiled MMA (`03-tiledMma.py`), and preshuffle GEMM (`04-preshuffle_gemm.py`).

## ✅ Testing Status

| Category | Test File | Description |
|----------|-----------|-------------|
| **Preshuffle GEMM** | `test_preshuffle_gemm.py` | FP8, INT8, INT4, BF16, FP4 |
| **GFX950 A16W16 GEMM** | `test_gemm_a16w16_gfx950.py` | FP16/BF16, NN/NT/TN/TT layouts, bias, FP32 output, slice-K/split-K |
| **MoE GEMM** | `test_moe_gemm.py` | MoE 2-stage (gate/up + reduce) |
| **MoE Reduce** | `test_moe_reduce.py` | MoE reduce kernel |
| **PagedAttention** | `test_pa.py` | Paged attention decode (FP8) — *WIP perf tuning* |
| **FlashAttention** | `test_flash_attn_fwd.py` | Flash attention — *WIP perf tuning* |
| **LayerNorm** | `test_layernorm.py` | LayerNorm (layout API) |
| **RMSNorm** | `test_rmsnorm.py` | RMSNorm (layout API) |
| **Softmax** | `test_softmax.py` | Softmax (layout API) |
| **Fused RoPE** | `test_fused_rope_cache.py` | Fused RoPE + KV cache |
| **AllReduce** | `test_allreduce.py` | Multi-GPU all-reduce |
| **RDNA GEMM** | `test_rdna_gemm.py` | RDNA FP16/FP8 GEMM |
| **GFX1250 GEMM** | `test_gemm_fp8fp4_gfx1250.py` | GFX1250 FP8/FP4 GEMM |
| **GFX1250 BF16 GEMM** | `test_gemm_bf16_gfx1250.py` | GFX1250 BF16/FP16 GEMM |
| **VecAdd** | `test_vec_add.py` | Basic vector addition |
| **Quantization** | `test_quant.py` | Quantization utilities |

**Targeted platforms**:

*   AMD MI300X/MI308X (gfx942), AMD MI350/MI355X (gfx950), gfx1250, Radeon AI PRO R9700 (gfx1201)
*   Linux / ROCm 6.x and 7.x. Hardware coverage varies by CI runner and revision; consult the current workflow results for validation status.

## 🙏 Acknowledgements

FlyDSL builds on and is inspired by several projects:

- [Categorical Foundations for CuTe Layouts](https://arxiv.org/abs/2601.05972) — mathematical framework for layout algebra ([companion code](https://github.com/ColfaxResearch/layout-categories))
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass) — CuTe layout algebra concepts (BSD-3-Clause parts only; no EULA-licensed code was referenced)
- [ROCm AIter](https://github.com/ROCm/aiter) — test infrastructure and performance comparison baselines (MIT)
- [ROCm MORI](https://github.com/ROCm/mori) — multi-GPU communication runtime; its SHMEM/CCO symmetric memory and device-initiated communication primitives power the `kernels/comm` dispatch/combine and MegaMoE kernels
- [Triton](https://github.com/triton-lang/triton) — Python DSL for GPU kernel authoring
- [ROCm Composable Kernel](https://github.com/ROCm/composable_kernel) — tile-based kernel design patterns for AMD GPUs
- [HipKittens](https://github.com/HazyResearch/HipKittens) — minimal, opinionated C++ embedded primitives for fast AMD AI kernels (part of the ThunderKittens family)

## 📄 License

Apache License 2.0
