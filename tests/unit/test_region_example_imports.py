# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The region examples run with the installed package and their own folder, from any directory.

An example that imports a module of the repository (``tests``, ``kernels``, ...) fails with
``ModuleNotFoundError`` against an installed wheel, which is how the examples are run by a reader. The scan
reads the source and needs neither a build nor a device.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.l0_backend_agnostic

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "examples" / "experimental" / "region_modes"
SCRIPTS = sorted(EXAMPLES.glob("*.py"))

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


def test_the_examples_are_found():
    names = {p.name for p in SCRIPTS}
    assert {"02-gemm_hot_loop.py", "03-hints_to_manual.py"} <= names


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.stem)
def test_an_example_imports_nothing_that_only_a_checkout_provides(script):
    own = {p.stem for p in EXAMPLES.glob("*.py")}
    assert repository_imports(script.read_text(), own) == [], (
        f"{script.name} imports a module of the repository: it fails against an installed package. "
        "fix: copy the few lines it needs into the example"
    )
