# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The region examples compile for both CDNA targets and their claims hold.

Every script under ``examples/experimental/region_modes/`` asserts what it shows in ``compile_demo()``, which
compiles on host tensors and needs no device. ``scripts/run_tests.sh`` runs the same scripts on the device; this
file keeps them honest where there is none, and for the target the machine does not have.
"""

import importlib.util
import re
from pathlib import Path

import pytest

from flydsl._mlir.dialects import rocdl as mlir_rocdl
from tests.arch_compat import EXAMPLE_ARCHITECTURES

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "examples" / "experimental" / "region_modes"
SCRIPTS = sorted(EXAMPLES.glob("[0-9][0-9]-*.py"))

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(
        not hasattr(mlir_rocdl, "fly_mir_raw"),
        reason="needs an LLVM build with the region-modes extensions",
    ),
]


def _load(path: Path, tag: str):
    """A fresh module per case: a kernel compiled for one target is not handed to the other."""
    name = "region_example_" + re.sub(r"\W", "_", path.stem) + "_" + tag
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_examples_are_found():
    assert len(SCRIPTS) >= 7, [p.name for p in SCRIPTS]
    assert SCRIPTS[0].name == "00-starter.py", "the first example a reader opens"


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_example_compiles_and_its_claims_hold(script, arch, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    # A refresh of a committed lock is a decision of the author, never a side effect of the gate.
    monkeypatch.delenv("FLYDSL_REGION_LOCK", raising=False)
    # The lock files are found beside the scripts, not in the working directory.
    monkeypatch.chdir(tmp_path)

    module = _load(script, arch)
    module.compile_demo()

    assert capsys.readouterr().out.strip(), "the example printed nothing"
    # An example that needs tools the machine lacks says why in its state and checks nothing: that is no pass.
    skipped = getattr(module, "_STATE", {}).get("skipped")
    if skipped:
        pytest.skip(skipped)


def test_examples_leave_the_checkout_as_it_was():
    """What an example writes goes to a temporary directory: only scripts, lock files and the README are here."""
    kept = set(SCRIPTS) | set(EXAMPLES.glob("*.regions.lock")) | {EXAMPLES / "README.md", EXAMPLES / "__pycache__"}
    extra = sorted(p.name for p in EXAMPLES.iterdir() if p not in kept)
    assert not extra, extra
    for lock in EXAMPLES.glob("*.regions.lock"):
        assert (EXAMPLES / lock.name[: -len(".regions.lock")]) in SCRIPTS, lock.name


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_example_is_registered_for_the_example_run(script):
    """``scripts/run_tests.sh`` looks every example it globs up in this table, by its path under ``examples/``."""
    key = script.relative_to(REPO_ROOT / "examples").as_posix()
    assert EXAMPLE_ARCHITECTURES.get(key) == ("gfx942",), key
    loop = (REPO_ROOT / "scripts" / "run_tests.sh").read_text()
    assert '"${REPO_ROOT}"/examples/experimental/region_modes/*.py' in loop
