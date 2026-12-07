# FlyDSL Project Guide

FlyDSL (Flexible Layout Python DSL) is a Python DSL and MLIR compiler stack for
authoring high-performance GPU kernels with explicit layout algebra, tiling, copy
atoms, and MMA atoms. A target-neutral core (the `fly` dialect, the direct child
modules of `flydsl.expr`, the JIT driver) is lowered by pluggable backends; each
backend contributes a `Fly<TARGET>` dialect, an `expr` backend namespace, and a
compile backend registered in `python/flydsl/compiler/backends/` and selected by
`FLYDSL_COMPILE_BACKEND`. The default backend is ROCm: FlyROCDL → ROCDL → HSACO for
AMD GPUs.

This file is loaded into every agent session. Keep it to rules that apply to most
tasks; put task-specific guidance in a skill under `.claude/skills/` or in `docs/`.

## Engineering Preferences

Each rule picks a side in a choice where both sides are defensible.

- **Established over invented.** Reuse the pattern this codebase, MLIR or LLVM already
  has for the problem; diverge only when its constraints do not fit, and name the
  constraint.
- **Compose over special-case.** Extend through an existing extension point (compile
  backend registry, `Fly<TARGET>` dialect interfaces, the DSL protocols in
  `docs/language/dsl_protocols.md`, lazy backend and extension modules) instead of a
  branch that recognizes one case at a call site.
- **Derive over synchronize.** Keep each fact in one place and derive the rest from it
  (env var names come from `python/flydsl/utils/env.py`); never maintain two copies by
  hand.
- **Catch accidents, not adversaries.** Validate against honest mistakes, not deliberate
  circumvention or every conceivable input.
- **Trust stage contracts.** Do not re-check what the upstream producer guarantees or
  guard states it cannot produce. A check still worth keeping runs only under a
  `FLYDSL_DEBUG_*` option.
- **Warn on discouraged, error on wrong.** A discouraged but working practice gets a
  `warnings.warn` saying why, not a hard block.
- **Narrow over opportunistic.** Every changed line traces to the request: no extra
  features, options or refactors; match the local style. Remove what your change made
  unused; mention, do not delete, pre-existing dead code.
- **Default to no on new surface.** A new public API, option, dependency or concept
  needs a concrete present need that composing existing features, or code living
  outside FlyDSL, cannot meet. When reviewing or triaging a change that does not make
  that case, recommend declining it rather than suggesting improvements.
- **Default over asking.** When a choice has a conventional answer or the code settles
  it, take it and state the assumption; ask only when the answer changes what you do.
- **Static argument over test volume.** Establish correctness from types, invariants,
  control/data flow and call sites; tests confirm that argument. Keep test cases
  orthogonal, one behavior or boundary each, rather than piling up similar cases.
- **No comment by default.** Names and types carry intent; keep docstrings. Comment only
  a seemingly roundabout implementation, naming the defect that blocks the direct one.
  Do not explain rejected alternatives or cite the task, PR or callers in code.

## Repository Layout

```text
python/flydsl/
├── expr/             # DSL expression API; direct child modules are target-neutral
│   └── rocdl/        # ROCm backend namespace (MFMA/WMMA, buffer, TDM, cluster)
├── extension/        # libraries built on expr (coop, random)
├── experimental/     # experimental features (docs/experimental/)
├── compiler/         # @flyc.kernel / @flyc.jit, AST rewriting, JIT cache; backends/ registry
├── runtime/          # device runtime, GPU arch detection
└── utils/            # EnvManager (env.py), logger
python/mlir_flydsl/   # MLIR Python binding package source
include/flydsl/, lib/ # target-neutral Fly dialect and per-backend Fly<TARGET> dialects
                      #   (FlyROCDL: per-subtarget atom lowering in lib/Dialect/FlyROCDL/<subtarget>/)
tools/                # fly-opt
kernels/              # production kernels, importable as kernels.*
tests/                # kernels/ (GPU), unit/, language/, system/, extension/, mlir/ (FileCheck), core/
examples/             # numbered standalone scripts; extension/<library>/
scripts/              # build, test, benchmark and pre-check scripts
docs/                 # Sphinx documentation source
thirdparty/           # vendored dlpack, tvm-ffi; LLVM patch series (llvm-build-info.json)
build-fly/            # generated build output
```

## Documentation Map

| Topic                                            | Doc                                                                |
| ------------------------------------------------ | ------------------------------------------------------------------ |
| Architecture, compiler pipeline, JIT/runtime     | `docs/architecture_guide.md`                                       |
| Language semantics                               | `docs/language/`                                                   |
| Layout algebra (FlyDSL API, CuTe background)     | `docs/layout_system_guide.md`, `docs/cute_layout_algebra_guide.md` |
| Kernel authoring and tuning                      | `docs/kernel_authoring_guide.md`, `docs/kernel_tuning_guide.md`    |
| Pre-built kernels                                | `docs/prebuilt_kernels_guide.md`                                   |
| External bitcode (`ffi`, `link_extern`)          | `docs/extern_integration_guide.md`                                 |
| Testing, tiers, env var names                    | `docs/testing_benchmarking_guide.md`, `tests/README.md`            |
| Contribution rules, API stability                | `CONTRIBUTING.md`, `docs/api_stability.md`                         |

## Build and Test

```bash
bash scripts/build_llvm.sh -j64   # LLVM/MLIR, once; resets tracked files in ../llvm-project
bash scripts/build.sh -j64        # FlyDSL C++ and Python bindings
pip install -e .                  # editable install; without it:
export PYTHONPATH="${PWD}/build-fly/python_packages:${PWD}:${PYTHONPATH}"
export LD_LIBRARY_PATH="${PWD}/build-fly/python_packages/flydsl/_mlir/_mlir_libs:${LD_LIBRARY_PATH}"
```

- Run the tests that cover your change; `scripts/run_tests.sh` is the full CI suite.
  Choosing tests, FileCheck, multi-GPU tests and benchmarks: **dsl-testing** skill.
- Environment variables use the names in `python/flydsl/utils/env.py`
  (`FLYDSL_<GROUP>_<OPTION>`, e.g. `FLYDSL_RUNTIME_ENABLE_CACHE`); never introduce
  alternate spellings. The arch override is `FLYDSL_GPU_ARCH`.
- Set `FLYDSL_RUNTIME_ENABLE_CACHE=0` when you suspect a stale compiled artifact.

## Code Style and Pre-checks

- Python: black (line length 120) and ruff (`E`, `W`, `F`, `I`; `flydsl` is first-party),
  configured in `pyproject.toml`. C++: LLVM style, 100 columns, C++17. CI checks both on
  every PR; reproduce or fix with the **format-code** skill.
- For public `flydsl.expr` names, follow the summary, signature, and marker conventions
  in the Docstrings section of `CONTRIBUTING.md`.
- `python3 scripts/check_repo.py` runs the other pre-checks, including
  `scripts/check_docs_api.py`, which checks that symbols, repo paths and skill references
  in this file and `.claude/skills/` still resolve. Register new checks there, not as
  workflow steps. Mark a genuine documentation placeholder with a trailing
  `<!-- api-check: ignore -->`.
- Never edit `build-fly/` or generated `_mlir` bindings; leave `thirdparty/` alone unless
  the task requires it.

## ROCm Backend Targets

| Arch      | Chips           | Wave | MMA       | Notes                             |
| --------- | --------------- | ---- | --------- | --------------------------------- |
| `gfx942`  | MI300X / MI308X | 64   | MFMA      | CDNA3 baseline, 64KB LDS          |
| `gfx950`  | MI350 / MI355X  | 64   | MFMA      | CDNA4: FP4, MFMA scale, 160KB LDS |
| `gfx11*`  | RDNA3 / RDNA3.5 | 32   | WMMA      | no native FP8                     |
| `gfx120*` | RDNA4           | 32   | WMMA      | native FP8                        |
| `gfx1250` | —               | 32   | WMMA, TDM | FP8/FP4, 320KB LDS                |

## Code Placement

- **Target knowledge stays in backends.** `lib/Dialect/Fly/` has no target dependency;
  targets plug in through `include/flydsl/Dialect/Fly/IR/FlyInterfaces.td`. Direct child
  modules of `python/flydsl/expr/` must not import ROCDL/HIP bindings
  (`flydsl._mlir.dialects.rocdl`, `_mlirDialectsFlyROCDL`, `fly_rocdl`), and
  `import flydsl.expr` must work without FlyROCDL. ROCm code goes in
  `lib/Dialect/FlyROCDL/`, `python/flydsl/expr/rocdl/` (submodules imported explicitly,
  e.g. `from flydsl.expr.rocdl import cluster`) and
  `python/flydsl/compiler/backends/rocm.py`. Register new backend modules in the lazy
  `_BACKEND_MODULES` map of `python/flydsl/expr/__init__.py`; add a target dialect or
  atom with the **add-target-atom-op** skill.
- **Libraries** built on expr primitives go in `python/flydsl/extension/`, lazy-loaded
  through `_EXTENSION_MODULES`.
- **Helpers**: search for and reuse an existing helper before adding one. Kernel helpers
  live in `kernels/common/` and the family `*_common.py` / `*_utils.py` modules (map in the
  **flydsl-kernel-authoring** skill); DSL numeric/arith and type helpers in
  `python/flydsl/expr/utils/arith.py` and `python/flydsl/expr/numeric.py`;
  compiler/runtime utilities in `python/flydsl/utils/`.
- **Kernel code** (frontend restrictions, layout API, LDS, loops, where each kernel family
  starts): **flydsl-kernel-authoring** skill.
