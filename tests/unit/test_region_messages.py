# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Every user-visible region message ends with what the user does about it.

The sources of the region modes are parsed with ``ast`` (nothing is imported), and every site that builds an
error or a warning (a ``raise``, an exception or warning constructor, ``warnings.warn`` and the region's own
``_warn``, an append to a ``findings`` list) must carry a sentence that starts ``fix:`` (what to write, move or
drop) or ``accept:`` (the switch that turns the check off). A site without one is listed in ``ALLOWLIST``; the
list only shrinks: a site that gets its cure has to leave it, and an entry that matches no site is stale. The
table of the cures of the report's kinds is checked the same way. What the test cannot check: that the cure is
the right one or that what it says compiles, that it fits the user's case, the texts LLVM writes, a message
that is joined from pieces elsewhere (only its constant parts are seen), and modules that are not listed.
"""

import ast
import re
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

REGION = "python/flydsl/expr/region.py"
REPORT = "python/flydsl/compiler/region_report.py"
REGISTER = "python/flydsl/experimental/register_allocation/register.py"
ROCM = "python/flydsl/compiler/backends/rocm.py"
JIT = "python/flydsl/compiler/jit_function.py"
REWRITER = "python/flydsl/compiler/ast_rewriter.py"
TYPING = "python/flydsl/expr/typing.py"

# file -> the functions whose sites are checked; None is every function of the file. The files that mix region
# code with other code name the functions: a site elsewhere in them is not about regions.
SCOPE = {
    REGION: None,
    REPORT: None,
    REGISTER: None,
    ROCM: {"lower_compile_hints"},
    JIT: {"_pipeline_fragments_for_mode", "_enforce_region_reports"},
    REWRITER: {"bad"},
    TYPING: {"address_space_from_attr"},
}

KINDS = (
    "moved out",
    "reordered",
    "duplicated",
    "removed",
    "shape",
    "one-block",
)

_WARN_CALLS = {"warn", "_warn"}
_FINDINGS = {"findings"}
# Where the lines of a message are collected in a list before they are joined into one: (file, function) -> the
# names of the lists. The pieces are sites of their own, as the joined text has no constant part to read.
APPENDS = {
    (REPORT, "_violation_lines"): {"out"},
    (REPORT, "_region_problems"): {"out"},
    (REPORT, "check_written"): {"lines"},
}

# A sentence that starts with the cure: at the start, after a full stop, or on a new line.
CURE = re.compile(r"(?:^|(?<=[.!?])[ \t]+|(?<=\n)[ \t]*)(?:fix|accept):")
CURE_START = re.compile(r"(?:fix|accept):")
KEY_LENGTH = 40

# (file, function, first 40 constant characters of the message), sorted by file and function. A ``{}`` stands
# for a value that is not a constant. A site is listed once for each time it needs the entry.
ALLOWLIST = [
    ("python/flydsl/compiler/backends/rocm.py", "lower_compile_hints", "maxnreg is not supported. It only ever r"),
    ("python/flydsl/compiler/jit_function.py", "_enforce_region_reports", "no region report for kernel {}: the code"),
    ("python/flydsl/compiler/region_report.py", "_region_problems", "order: {}"),
    ("python/flydsl/compiler/region_report.py", "_region_problems", "order: {}: {}"),
    ("python/flydsl/compiler/region_report.py", "_violation_lines", "{}"),
    ("python/flydsl/compiler/region_report.py", "_violation_lines", "{}: {}: {}\n"),
    ("python/flydsl/compiler/region_report.py", "_warn", "{}"),
    ("python/flydsl/compiler/region_report.py", "check_atom_calls", "{}"),
    ("python/flydsl/compiler/region_report.py", "check_report", "{}"),
    ("python/flydsl/compiler/region_report.py", "check_written", "region check failed: {}\n{}"),
    ("python/flydsl/compiler/region_report.py", "enforce", "{}"),
    ("python/flydsl/compiler/region_report.py", "warnings_last", "{}"),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "__init__",
        "register_class must be a RegisterClass d",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "__init__",
        "start_idx must be a nonnegative signed r",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "__post_init__",
        "register class target and name must be n",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "allocate",
        "Storable size must be a nonnegative inte",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "allocate",
        "alignment must be a positive power of tw",
    ),
    ("python/flydsl/experimental/register_allocation/register.py", "allocate", "allocation size must be positive"),
    ("python/flydsl/experimental/register_allocation/register.py", "allocate", "allocation size must not be bool"),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "register_place",
        "register_class must be a RegisterClass d",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "register_place",
        "start_idx must be a nonnegative int32 re",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "register_value",
        "register_value requires an SSA value or ",
    ),
    (
        "python/flydsl/experimental/register_allocation/register.py",
        "register_value",
        "start_idx must be a nonnegative int32 re",
    ),
    ("python/flydsl/expr/region.py", "__enter__", 'region "{}" is "auto" inside the "manual'),
    ("python/flydsl/expr/region.py", "__init__", 'region "{}": mode=None is not a mode: le'),
    ("python/flydsl/expr/region.py", "__init__", "region mode must be one of {}, got {}"),
    ("python/flydsl/expr/region.py", "__init__", "region name must match {}, got {}"),
    ("python/flydsl/expr/region.py", "_enclosing_kernel", "fx.region must be used inside a @flyc.ke"),
    ("python/flydsl/expr/region.py", "_parse_modes", '{}: a kernel\'s mode must be "auto" or "m'),
    ("python/flydsl/expr/region.py", "_parse_modes", '{}: expected a string such as "manual" o'),
    ("python/flydsl/expr/region.py", "_parse_modes", "{}: expected name=mode, got {}"),
    ("python/flydsl/expr/region.py", "_parse_modes", '{}: the mode of region {} must be "auto"'),
]


class Site:
    """One place a message is built: where, what builds it, and the constant text it is built from."""

    def __init__(self, file, line, func, what, text):
        self.file = file
        self.line = line
        self.func = func
        self.what = what
        self.text = text
        match = CURE.search(text)
        self.cured = match is not None
        # The key is taken in front of the cure, so that a site that gets its cure is still the entry's.
        self.key = (file, func, (text[: match.start()] if match else text)[:KEY_LENGTH])

    def where(self):
        return f"{self.file}:{self.line}"


def _call_name(node):
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_exception_call(node):
    name = _call_name(node)
    return name is not None and name.endswith(("Error", "Warning", "Exception"))


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


class _Parser(ast.NodeVisitor):
    def __init__(self, file, tree, scope):
        self.file = file
        self.scope = scope
        self.sites = []
        self.stack = []
        self.visit(tree)

    # -- the constant text of an expression --------------------------------------------------------------

    def text(self, node, depth=0):
        """The constant text of a message expression, a ``{}`` for each part that is not constant."""
        if depth > 6:
            return "{}"
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else "{}"
        if isinstance(node, ast.JoinedStr):
            return "".join(self._piece(part, depth) for part in node.values)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                return self.text(node.left, depth + 1) + self.text(node.right, depth + 1)
            if isinstance(node.op, ast.Mod):
                return self.text(node.left, depth + 1)
        if isinstance(node, ast.IfExp):
            return self.text(node.body, depth + 1) + "\n" + self.text(node.orelse, depth + 1)
        if isinstance(node, ast.Tuple) and node.elts:
            # ``(message, places)`` or ``(flag, False, message)``: the message is the part that has text.
            parts = [self.text(elt, depth + 1) for elt in node.elts]
            return "".join(part for part in parts if part != "{}") or "{}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            if node.func.attr == "format" and isinstance(owner, ast.Constant) and isinstance(owner.value, str):
                return owner.value
            if node.func.attr == "join" and isinstance(owner, ast.Constant) and node.args:
                items = node.args[0]
                if isinstance(items, (ast.List, ast.Tuple)):
                    return owner.value.join(
                        "{}" if isinstance(item, ast.Starred) else self.text(item, depth + 1) for item in items.elts
                    )
        if isinstance(node, ast.Name):
            values = self._assigned(node.id)
            if values:
                return "\n".join(self.text(value, depth + 1) for value in values)
        return "{}"

    def _piece(self, part, depth):
        """One part of an f-string: a constant, or a plain value that is a text written in the function."""
        if isinstance(part, ast.Constant):
            return part.value
        if isinstance(part, ast.FormattedValue) and part.conversion == -1 and part.format_spec is None:
            return self.text(part.value, depth + 1)
        return "{}"

    def _assigned(self, name):
        """The values a local variable is given in its function, when it is only ever given values by ``=``.

        More than one value is the branches of an ``if``: the text is the texts of all of them.
        """
        if not self.stack:
            return None
        values = []
        for node in ast.walk(self.stack[-1]):
            if isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                    values.append(node.value)
                elif any(name in _names(t) for t in node.targets):
                    values.append(None)
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign, ast.For, ast.NamedExpr)):
                if name in _names(node.target):
                    values.append(None)
        return values if None not in values else None

    def call_text(self, call):
        """The text of an error or warning call: its positional arguments."""
        return "".join(self.text(arg) for arg in call.args if not isinstance(arg, ast.Starred))

    # -- the sites ---------------------------------------------------------------------------------------

    @property
    def func(self):
        return self.stack[-1].name if self.stack else "<module>"

    def _add(self, node, what, text):
        if self.scope is None or self.func in self.scope:
            self.sites.append(Site(self.file, node.lineno, self.func, what, text))

    def visit_FunctionDef(self, node):
        self.stack.append(node)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Raise(self, node):
        if isinstance(node.exc, ast.Call):
            self._call_site(node.exc, node)
        else:
            self.generic_visit(node)

    def visit_Call(self, node):
        name = _call_name(node)
        if name in _WARN_CALLS:
            first = node.args[0] if node.args else None
            if isinstance(first, ast.Call) and _is_exception_call(first):
                text = self.call_text(first)
            else:
                text = self.text(first) if first is not None else "{}"
            self._add(node, "warnings.warn" if name == "warn" else name, text)
        elif _is_exception_call(node):
            self._call_site(node, node)
        elif name == "append" and isinstance(node.func, ast.Attribute) and node.args:
            owner = node.func.value
            lists = _FINDINGS | APPENDS.get((self.file, self.func), set())
            if isinstance(owner, ast.Name) and owner.id in lists:
                self._add(node, f"{owner.id}.append", self.text(node.args[0]))
            else:
                self.generic_visit(node)
        else:
            self.generic_visit(node)

    def visit_AugAssign(self, node):
        target, value = node.target, node.value
        if isinstance(target, ast.Name) and target.id in _FINDINGS and isinstance(node.op, ast.Add):
            if isinstance(value, ast.ListComp):
                self._add(node, f"{target.id} +=", self.text(value.elt))
                return
            if isinstance(value, ast.List) and value.elts:
                self._add(node, f"{target.id} +=", self.text(value.elts[0]))
                return
        self.generic_visit(node)

    def _call_site(self, call, node):
        name = _call_name(call)
        if isinstance(call.func, ast.Call):
            self._add(node, "_refused()", self.call_text(call))
        else:
            self._add(node, name or "call", self.call_text(call))


def collect_sites(root=ROOT):
    """Every message site of the listed modules, parsed from the sources under ``root``, in file order."""
    sites = []
    for file, scope in SCOPE.items():
        tree = ast.parse((Path(root) / file).read_text(), filename=file)
        sites.extend(sorted(_Parser(file, tree, scope).sites, key=lambda site: site.line))
    return sites


def missing_functions(root=ROOT):
    """``(file, name)`` of each function the scope names that its file does not define."""
    out = []
    for file, scope in SCOPE.items():
        if scope is None:
            continue
        tree = ast.parse((Path(root) / file).read_text(), filename=file)
        defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        out.extend((file, name) for name in sorted(scope - defined))
    return out


def judge(sites, allowlist):
    """``(uncured, cured_but_listed, stale)``: the three ways the sites and the allowlist can disagree."""
    listed = defaultdict(int)
    for entry in allowlist:
        listed[tuple(entry)] += 1
    open_sites, done_sites = defaultdict(list), defaultdict(list)
    for site in sites:
        (done_sites if site.cured else open_sites)[site.key].append(site)
    uncured, cured_listed, stale = [], [], []
    for key in sorted(set(listed) | set(open_sites)):
        wanted, found = listed.get(key, 0), open_sites.get(key, [])
        if len(found) > wanted:
            uncured.extend(found)
        elif len(found) < wanted:
            if done_sites.get(key):
                cured_listed.extend(done_sites[key])
            else:
                stale.append(key)
    return uncured, cured_listed, stale


@pytest.fixture(scope="module")
def sites():
    return collect_sites()


def test_parser_finds_every_module(sites):
    # A parser that stopped seeing a module would let every rule below pass.
    found = {site.file for site in sites}
    assert found == set(SCOPE), f"no message site found in {sorted(set(SCOPE) - found)}"
    assert not missing_functions(), f"the scope names functions that are gone: {missing_functions()}"


def test_every_message_has_a_cure(sites):
    uncured, _, _ = judge(sites, ALLOWLIST)
    lines = [
        f"{site.where()}: {site.func}: {site.what} has no sentence that starts 'fix:' or 'accept:': "
        f"{site.text[:70]!r}. End the message with one, or list {site.key!r} in ALLOWLIST"
        for site in uncured
    ]
    assert not lines, "\n" + "\n".join(lines)


def test_allowlist_holds_no_cured_site(sites):
    _, cured_listed, _ = judge(sites, ALLOWLIST)
    lines = [
        f"{site.where()}: {site.func}: has its cure now, and its entry {site.key!r} is still in ALLOWLIST: "
        f"remove the entry"
        for site in cured_listed
    ]
    assert not lines, "\n" + "\n".join(lines)


def test_allowlist_has_no_stale_entry(sites):
    _, _, stale = judge(sites, ALLOWLIST)
    lines = [
        f"ALLOWLIST entry {key!r} matches no site: remove it, or follow the site's new name or text" for key in stale
    ]
    assert not lines, "\n" + "\n".join(lines)


def test_allowlist_is_sorted():
    keys = [(file, func) for file, func, _ in ALLOWLIST]
    assert keys == sorted(keys), "ALLOWLIST is kept sorted by file, then function"


def _kind_cures(root=ROOT):
    """The ``_KIND_CURES`` table of the report as ``{kind: text}``, or ``None`` when the module has none."""
    tree = ast.parse((Path(root) / REPORT).read_text(), filename=REPORT)
    parser = _Parser(REPORT, tree, None)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "_KIND_CURES" for t in targets) and isinstance(node.value, ast.Dict):
            return {
                (key.value if isinstance(key, ast.Constant) else None): parser.text(value)
                for key, value in zip(node.value.keys, node.value.values)
            }
    return None


def test_every_kind_has_a_cure():
    table = _kind_cures()
    assert table is not None, f"{REPORT} defines no module-level dict _KIND_CURES"
    missing = [kind for kind in KINDS if kind not in table]
    assert not missing, f"_KIND_CURES has no entry for the kinds {missing}"
    extra = sorted(str(kind) for kind in table if kind not in KINDS)
    assert not extra, f"_KIND_CURES has entries for no kind: {extra}"
    bad = [kind for kind in KINDS if not CURE_START.match(table[kind])]
    assert not bad, f"the cure of {bad} in _KIND_CURES does not start with 'fix:' or 'accept:'"


# ---------------------------------------------------------------------------------------------------------------
# The cures of single messages, each applied once: the message names it, and the kernel written that way compiles.


def _compiler():
    """``(flydsl, flyc, fx, reg, torch)``, or a skip where the build cannot compile a region."""
    torch = pytest.importorskip("torch")
    import flydsl
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir._mlir_libs import _mlirDialectsFly
    from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH
    from flydsl.experimental import register_allocation as reg

    try:
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)
    except RuntimeError:
        pytest.skip("LLVM built without the fly-region-modes extension")
    return flydsl, flyc, fx, reg, torch


def _compile(kernel):
    """Compiles ``kernel(A, C)`` on one block of 64 threads, without a device."""
    _, flyc, fx, _, torch = _compiler()

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(256, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


def _carry(fx, flyc, traced):
    """A loop whose carried dict gains a key: only a loop run while the kernel is traced can do that."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        view = {"a": C[tid]}
        if fx.const_expr(traced):
            for m in fx.range_constexpr(4):
                view = {"a": view["a"], "b": C[tid + m]}
        else:
            for m in range(4):
                view = {"a": view["a"], "b": C[tid + m]}
        C[tid] = view["a"]

    return kernel


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_a_traced_loop_that_changes_a_carried_value_names_range_constexpr():
    _, flyc, fx, _, _ = _compiler()
    cure = r"\. fix: to run the loop while the kernel is traced, write `for i in fx\.range_constexpr\(n\):`"
    with pytest.raises(TypeError, match=cure):
        _compile(_carry(fx, flyc, False))
    _compile(_carry(fx, flyc, True))


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_placing_a_raw_buffer_resource_names_the_pointer_to_place():
    _, flyc, fx, reg, _ = _compiler()
    from flydsl.expr.typing import T

    def kernel(place_pointer):
        @flyc.kernel
        def k(A: fx.Pointer, C: fx.Pointer):
            tid = fx.thread_idx.x
            address = tid * 4
            if fx.const_expr(place_pointer):
                rsrc = fx.rocdl.get_buffer_rsrc(reg.rocdl.SGPR32[8:12](fx.rocdl.make_buffer_ptr(A)))
            else:
                rsrc = reg.rocdl.SGPR32[8:12](fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(A)))
            with fx.region("loads", mode="manual"):
                x = fx.Int32(fx.rocdl.raw_ptr_buffer_load(T.i32, rsrc, address, 0, 0))
            C[tid] = x

        return k

    with pytest.raises(ValueError, match=r"integer 8; .*\. fix: place the pointer before taking the resource: "):
        _compile(kernel(False))
    _compile(kernel(True))


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_a_compiled_kernel_prints_its_region_report():
    from flydsl.compiler import region_report as rr

    _, flyc, fx, _, _ = _compiler()

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        a = A[tid]
        with fx.region("hot", mode="manual"):
            b = a + a
        C[tid] = b

    compiled = _compile(kernel)
    (report,) = compiled.region_reports().values()
    assert compiled.region_report_text() == rr.format_report(report)
    text = compiled.region_report_text(listing=True)
    assert text == rr.format_report(report, listing=True) and re.search(
        r'region "hot" \(test_region_messages\.py:\d+\): listing', text
    )
