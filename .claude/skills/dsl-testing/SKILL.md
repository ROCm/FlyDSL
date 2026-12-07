---
name: dsl-testing
description: >
  Choose and run the FlyDSL tests and benchmarks that cover a change: which tests
  exercise a touched area, tier markers, MLIR FileCheck tests, RDNA vs CDNA
  compatibility, multi-GPU tests, and benchmark comparison against a baseline.
  Use when verifying a change, adding a test, running one test category, or
  comparing kernel performance between revisions.
---

# FlyDSL Testing

Run the tests that cover the change. The full suite (`bash scripts/run_tests.sh`; CI adds
`RUN_TESTS_FULL=1` for `large_shape` cases) is CI's job. Run pytest from the repository
root so `tests/pytest.ini` applies.

Not repeated here: `tests/README.md` (tiers, markers, env var names) and
`docs/testing_benchmarking_guide.md` (runner scripts, test patterns, performance helpers).

## Pick Tests by What Changed

| Changed                          | Run                                                                                                        |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| A module in `kernels/`           | the tests that import it: `grep -rl <module> tests/`                                                       |
| Paged attention                  | `tests/kernels/test_pa.py`; reference semantics in `reference_masked_attention()` and `torch_mha_extend()` |
| RDNA GEMM                        | `tests/kernels/test_rdna_gemm.py`, which also shows the gfx11* vs gfx120* dispatch                         |
| DSL surface or AST rewriting     | the matching files in `tests/language/` and `tests/unit/`                                                  |
| Imports in `python/flydsl/expr/` | also `tests/unit/test_expr_optional_rocdl.py`                                                              |
| `python/flydsl/extension/`       | `tests/extension/`                                                                                         |
| A C++ pass or dialect            | its FileCheck files in `tests/mlir/`, plus a kernel test that goes through the pass                        |
| Core layout algebra              | `bash scripts/run_core_tests.sh` (`tests/core/`)                                                           |

## Markers

`tests/pytest.ini` registers the tier markers (`l0_backend_agnostic`,
`l1a_compile_no_target_dialect`, `l1b_target_dialect`, `l2_device`, `rocm_lower`) plus
`large_shape`, `multi_gpu` and `benchmark`. `tests/kernels/` files are generally
`l2_device` + `rocm_lower` and need a GPU; `tests/unit/` mixes tiers per file, so check a
file's markers before relying on it. `scripts/run_tests.sh` always excludes `multi_gpu`
and `benchmark`.

`tests/arch_compat.py` is the source of truth for which tests and examples run on RDNA
and which are CDNA-only.

## MLIR FileCheck

`tests/mlir/**/*.mlir` run through `fly-opt` and FileCheck from `scripts/run_tests.sh`, not
pytest. To run one file, execute each of its `// RUN:` lines with `%fly-opt` replaced by
`build-fly/bin/fly-opt`, `FileCheck` by the LLVM build's `bin/FileCheck`, and `%s` by the
file. Without FileCheck, `run_tests.sh` reports this stage as SKIP rather than failing;
`FLYDSL_REQUIRE_FILECHECK=1` makes it an error.

## Debugging a Failing Test

```bash
FLYDSL_DUMP_IR=1 FLYDSL_RUNTIME_ENABLE_CACHE=0 python3 -m pytest tests/kernels/test_pa.py -v
```

For wrong results, NaN or crashes, use the **debug-flydsl-kernel** skill.

## Multi-GPU Tests

`tests/kernels/test_flydsl_shmem.py` and `tests/kernels/test_allreduce.py` run under
`python3 -m pytest -m multi_gpu`. The shmem test skips below 2 GPUs; allreduce has a
4-GPU accuracy case (skipped below 4) and 8-GPU accuracy and benchmark cases (skipped
below 8). CI runs them only in a label-triggered job (PR label `multi-gpu` or manual
dispatch) on the 8-GPU runners `linux-flydsl-mi325-8` and `linux-flydsl-mi355-8`.

## Benchmarks

```bash
bash scripts/run_benchmark.sh --list                     # available ops
bash scripts/run_benchmark.sh --only softmax,moe         # subset
bash scripts/run_benchmark.sh --output_csv cur.csv       # CSV for diffing
python3 scripts/compare_benchmark.py base.csv cur.csv    # ratio report vs a baseline
```

Collect the baseline CSV from the base revision on the same GPU. To find the commit behind
a regression, use the **bisect-perf-regression** skill.
