# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Pre-trace L1 dependency-manifest cache correctness and invalidation tests."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.l1a_compile_no_target_dialect


_SUBPROCESS_DRIVER = r"""
import json, sys
from pathlib import Path
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler import jit_function as jf

pkg = Path(sys.argv[1])
sys.path.insert(0, str(pkg.parent))
from sample_pkg.entry import launch

traces = []
orig_trace = jf.JitFunction._trace
def spy_trace(self, *a, **k):
    traces.append(1)
    return orig_trace(self, *a, **k)
jf.JitFunction._trace = spy_trace

compiles = []
def noop_compile(cls, module, **kw):
    compiles.append(1)
    return module
jf.MlirCompiler.compile = classmethod(noop_compile)
jf._flydsl_key = lambda: "test-pretrace-toolchain"

launch._compile_only(flyc.from_c_void_p(fx.Int32, 0))
key, artifact = launch._last_compiled
print(json.dumps({"key": key, "traces": len(traces), "compiles": len(compiles), "ir": artifact.source_ir}))
"""


def _write_sample_tree(root: Path, *, helper_const: int = 1, table_const: int = 10) -> Path:
    pkg = root / "sample_pkg"
    ext = root / "external_helpers"
    pkg.mkdir(parents=True, exist_ok=True)
    ext.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "tables.py").write_text(f"TILE_TABLE = {{'bias': {table_const}}}\n")
    (ext / "math_util.py").write_text(
        f"def add_offset(v):\n    return v + {helper_const}\n"
    )
    (pkg / "entry.py").write_text(
        textwrap.dedent(
            """
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external_helpers"))
            import flydsl.compiler as flyc
            import flydsl.expr as fx
            from math_util import add_offset
            from .tables import TILE_TABLE

            @flyc.kernel
            def kern(X: fx.Pointer):
                def inner(v):
                    return add_offset(v) + TILE_TABLE["bias"]
                if fx.thread_idx.x == 0:
                    X[0] = inner(X[0])

            @flyc.jit
            def launch(X: fx.Pointer):
                kern(X).launch(grid=(1, 1, 1), block=(64, 1, 1))
            """
        )
    )
    return pkg


def _run_probe(driver: Path, pkg: Path, cache_dir: Path, extra_env: dict | None = None) -> dict:
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "FLYDSL_GPU_ARCH": "gfx942",
        "FLYDSL_RUNTIME_ENABLE_CACHE": "1",
        "FLYDSL_RUNTIME_PRETRACE_CACHE": "1",
        "FLYDSL_RUNTIME_RUN_ONLY": "0",
        "FLYDSL_RUNTIME_CACHE_DIR": str(cache_dir),
        "FLYDSL_KTRACE_ENABLE": "0",
        "FLYDSL_DEBUG_ENABLE_DEBUG_INFO": "0",
        "FLYDSL_DUMP_IR": "0",
        "COMPILE_ONLY": "0",
        "FLYDSL_COMPILE_LLVM_DIR": "",
    }
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, str(driver), str(pkg)],
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout.splitlines()[-1])


def test_pretrace_l1_skips_trace_on_warm_process_and_invalidates_on_edits(tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text(textwrap.dedent(_SUBPROCESS_DRIVER))
    cache_dir = tmp_path / "cache"

    # 1. Cold compile: traces once, lowers once, writes .l1 + .pkl.
    pkg = _write_sample_tree(tmp_path, helper_const=1, table_const=10)
    r1 = _run_probe(driver, pkg, cache_dir)
    assert r1["traces"] == 1 and r1["compiles"] == 1

    # 2. Warm subprocess: hits .l1 directly with ZERO _trace() calls!
    r2 = _run_probe(driver, pkg, cache_dir)
    assert r2["traces"] == 0 and r2["compiles"] == 0
    assert r2["key"] == r1["key"]

    # 3. Edit transitive external helper function (outside sample_pkg): invalidates .l1!
    pkg = _write_sample_tree(tmp_path, helper_const=7, table_const=10)
    r3 = _run_probe(driver, pkg, cache_dir)
    assert r3["traces"] == 1 and r3["compiles"] == 1
    assert r3["key"] != r1["key"]

    # 4. Warm hit on the updated external helper: ZERO _trace() calls again!
    r4 = _run_probe(driver, pkg, cache_dir)
    assert r4["traces"] == 0 and r4["compiles"] == 0
    assert r4["key"] == r3["key"]

    # 5. Edit module-level data table (never called as a function during _trace()): invalidates .l1!
    pkg = _write_sample_tree(tmp_path, helper_const=7, table_const=42)
    r5 = _run_probe(driver, pkg, cache_dir)
    assert r5["traces"] == 1 and r5["compiles"] == 1
    assert r5["key"] not in {r1["key"], r3["key"]}

    # 6. Disabling FLYDSL_RUNTIME_PRETRACE_CACHE=0 restores per-call _trace() while hitting .pkl.
    r6 = _run_probe(driver, pkg, cache_dir, {"FLYDSL_RUNTIME_PRETRACE_CACHE": "0"})
    assert r6["traces"] == 1 and r6["compiles"] == 0
    assert r6["key"] == r5["key"]
