# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The region examples compile for both CDNA targets and their claims hold.

Every script under ``examples/experimental/region_modes/`` asserts what it shows in ``compile_demo()``, which
compiles on host tensors and needs no device. ``scripts/run_tests.sh`` runs the same scripts on the device; this
file keeps them honest where there is none, and for the target the machine does not have. A reader runs them
against an installed package, so they import nothing that only a checkout provides.
"""

import ast
import importlib.util
import re
from pathlib import Path

import pytest

from tests.arch_compat import EXAMPLE_ARCHITECTURES
from tests.unit.region_support import needs_region_modes

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "examples" / "experimental" / "region_modes"
SCRIPTS = sorted(EXAMPLES.glob("[0-9][0-9]-*.py"))

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower, needs_region_modes]


def _load(path: Path, tag: str):
    """A fresh module per case: a kernel compiled for one target is not handed to the other."""
    name = "region_example_" + re.sub(r"\W", "_", path.stem) + "_" + tag
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_examples_are_found():
    names = {p.name for p in SCRIPTS}
    assert {"01-written_order.py", "02-gemm_hot_loop.py", "03-hints_to_manual.py"} <= names, names


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_example_compiles_and_its_claims_hold(script, arch, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.chdir(tmp_path)

    module = _load(script, arch)
    module.compile_demo()

    assert capsys.readouterr().out.strip(), "the example printed nothing"
    # An example that needs tools the machine lacks says why in its state and checks nothing: that is no pass.
    skipped = getattr(module, "_STATE", {}).get("skipped")
    if skipped:
        pytest.skip(skipped)


def test_examples_leave_the_checkout_as_it_was():
    """What an example writes goes to a temporary directory: only the scripts and the README are here."""
    kept = set(SCRIPTS) | {EXAMPLES / "README.md", EXAMPLES / "__pycache__"}
    extra = sorted(p.name for p in EXAMPLES.iterdir() if p not in kept)
    assert not extra, extra


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_example_is_registered_for_the_example_run(script):
    """``scripts/run_tests.sh`` looks every example it globs up in this table, by its path under ``examples/``."""
    key = script.relative_to(REPO_ROOT / "examples").as_posix()
    assert EXAMPLE_ARCHITECTURES.get(key) == ("gfx942",), key
    loop = (REPO_ROOT / "scripts" / "run_tests.sh").read_text()
    assert '"${REPO_ROOT}"/examples/experimental/region_modes/*.py' in loop


# Top-level names of the repository that an installed package does not provide.
REPOSITORY_ONLY = {p.name.removesuffix(".py") for p in REPO_ROOT.iterdir() if p.name != "python"}


def repository_imports(source: str, own_folder: set):
    """Top-level names ``source`` imports that only a checkout provides; the example's own folder is allowed."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        found.update(n.split(".")[0] for n in names)
    return sorted(n for n in found & REPOSITORY_ONLY if n not in own_folder)


def test_the_scan_sees_an_import_of_the_tests_of_the_repository():
    assert "tests" in REPOSITORY_ONLY
    assert repository_imports("from tests.utils import shuffle_weight\n", set()) == ["tests"]
    assert repository_imports("import tests.utils\n", set()) == ["tests"]
    assert repository_imports("import os\nimport flydsl.expr as fx\nfrom . import sibling\n", set()) == []


@pytest.mark.parametrize("script", sorted(EXAMPLES.glob("*.py")), ids=lambda p: p.stem)
def test_an_example_imports_nothing_that_only_a_checkout_provides(script):
    own = {p.stem for p in EXAMPLES.glob("*.py")}
    assert repository_imports(script.read_text(), own) == [], (
        f"{script.name} imports a module of the repository: it fails against an installed package. "
        "fix: copy the few lines it needs into the example"
    )
