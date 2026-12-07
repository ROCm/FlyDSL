# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A compile-hint key the compiler does not read is an error, not a silent no-op."""

import ast
import pathlib

import pytest

from flydsl.compiler.kernel_function import (
    KNOWN_COMPILE_HINTS,
    CompilationContext,
    check_compile_hint_keys,
    merge_compile_hints,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_unknown_key_raises_with_the_known_keys_and_a_cure():
    with pytest.raises(ValueError) as err:
        merge_compile_hints({"waves_per_eu": 2}, {"wave_per_eu": 2})
    text = str(err.value)
    assert "'wave_per_eu'" in text
    assert "did you mean 'waves_per_eu'" in text
    assert "llvm_options" in text and "check_resource_limits" in text
    assert "fix:" in text


def test_every_unknown_key_is_named():
    with pytest.raises(ValueError, match=r"unknown compile hints: 'a', 'b'"):
        check_compile_hint_keys({"a": 1, "b": 2, "waves_per_eu": 1})


def test_a_key_with_no_value_is_still_unknown():
    with pytest.raises(ValueError, match="'nothing'"):
        merge_compile_hints({"nothing": None})


def test_the_context_manager_refuses_an_unknown_key_when_entered():
    with pytest.raises(ValueError, match="'bogus'"):
        with CompilationContext.compile_hints({"bogus": 1}):
            pass
    assert CompilationContext.get_compile_hints() == {}


def test_a_function_whose_hint_dict_holds_an_unknown_key_refuses_to_compile():
    import flydsl.compiler as flyc

    @flyc.jit
    def launch():
        pass

    launch.compile_hints["bogus"] = 1
    with pytest.raises(ValueError, match="'bogus'"):
        launch._effective_compile_hints()


def test_every_known_key_and_the_internal_ones_are_accepted():
    merged = merge_compile_hints({key: 1 for key in KNOWN_COMPILE_HINTS})
    assert set(merged) == set(KNOWN_COMPILE_HINTS)
    assert {"ktrace", "ktrace_blocks"} <= set(merged)


def test_autotune_options_are_known_keys():
    from flydsl.autotune import Config

    merge_compile_hints(Config(waves_per_eu=2).compiler_opts())


# The list of known keys must follow the code that reads them: a key read as a literal from a hint dict
# that is missing from the list would be refused although it works.


def _literal_reads(source: str) -> set:
    found = set()
    for node in ast.walk(ast.parse(source)):
        base = key = None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
        ):
            base, key = node.func.value, node.args[0]
        elif isinstance(node, ast.Subscript):
            base, key = node.value, node.slice
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.In):
            base, key = node.comparators[0], node.left
        if base is not None and "hints" in ast.dump(base).lower() and isinstance(key, ast.Constant):
            if isinstance(key.value, str):
                found.add(key.value)
    return found


def test_the_scan_finds_a_key_read_from_a_hint_dict():
    assert _literal_reads('compile_hints.get("x")\nhints["y"]\n"z" in hints\nother.get("w")\n') == {"x", "y", "z"}


def test_keys_the_compiler_reads_as_literals_are_all_known():
    reads = set()
    for path in (ROOT / "python" / "flydsl").rglob("*.py"):
        reads |= _literal_reads(path.read_text(encoding="utf-8"))
    reads.discard("*")  # the kernel-wide entry of a region-mode switch, read from a table built out of a hint
    assert reads <= set(KNOWN_COMPILE_HINTS), sorted(reads - set(KNOWN_COMPILE_HINTS))


def _passed_keys(source: str) -> set:
    """Keys of dict literals handed to ``compile_hints(...)``, ``flyc.compile[...]`` or ``.compile_hints[...] =``."""
    tree = ast.parse(source)
    named = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            for target in node.targets:
                name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", None)
                if name:
                    named.setdefault(name, []).append(node.value)

    def keys_of(expr):
        if isinstance(expr, ast.Name):
            return {k.value for d in named.get(expr.id, []) for k in d.keys if isinstance(k, ast.Constant)}
        if isinstance(expr, ast.Dict):
            return {k.value for k in expr.keys if isinstance(k, ast.Constant)}
        return set()

    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "compile_hints" and node.args:
            found |= keys_of(node.args[0])
        if isinstance(node, ast.Subscript) and getattr(node.value, "attr", None) == "compile_hints":
            if isinstance(node.slice, ast.Constant):
                found.add(node.slice.value)
    return found


def test_the_pass_scan_finds_a_bad_key():
    source = 'H = {"bad": 1}\nwith CompilationContext.compile_hints(H):\n    pass\nf.compile_hints["worse"] = 2\n'
    assert _passed_keys(source) == {"bad", "worse"}


def test_every_key_the_repository_passes_is_known():
    passed = {}
    for top in ("kernels", "examples", "python"):
        for path in (ROOT / top).rglob("*.py"):
            for key in _passed_keys(path.read_text(encoding="utf-8")):
                passed.setdefault(key, path.relative_to(ROOT).as_posix())
    unknown = {key: where for key, where in passed.items() if key not in KNOWN_COMPILE_HINTS}
    assert not unknown, unknown
