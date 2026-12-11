# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

import ast
import contextlib
import copy
import difflib
import functools
import inspect
import os
import types
import warnings
import weakref
from textwrap import dedent
from typing import List

from .._mlir import ir
from .._mlir.dialects import arith, scf
from ..expr import const_expr
from ..expr.meta import capture_user_location, file_location, thunk_runner
from ..expr.numeric import Boolean, Numeric
from ..expr.typing import as_dsl_value, as_ir_value
from ..utils import env, log
from .protocol import construct_from_ir_values, extract_to_ir_values, get_ir_types


def _set_lineno(node, n=1):
    for child in ast.walk(node):
        child.lineno = n
        child.end_lineno = n
    return node


def _locate_block_args(block, loc):
    """Give a region block's arguments (e.g. scf.for iv / iter_args) *loc*."""
    for arg in block.arguments:
        ir.BlockArgument(arg).set_location(loc)


def _find_func_in_code_object(co, func_name):
    for c in co.co_consts:
        if type(c) is types.CodeType:
            if c.co_name == func_name:
                return c
            else:
                f = _find_func_in_code_object(c, func_name)
                if f is not None:
                    return f


def _is_constexpr(node):
    if not isinstance(node, ast.Call):
        return False
    target = node.func
    target_name = getattr(target, "id", None) or getattr(target, "attr", None)
    return target_name == "const_expr"


def _unwrap_constexpr(node):
    if _is_constexpr(node):
        return node.args[0] if node.args else node
    return node


# ---------------------------------------------------------------------------
# Unpack / pack carried state for control flow.
#
# scf.if/for/while only carry a flat list of ir.Value, but a carried variable may
# be a container (list/tuple/dict/SimpleNamespace, nested). We treat the whole
# tuple of pre-region values as one pytree: unpack to a flat ir.Value list before
# building the op, pack it back afterwards (the values are their own template).
# Delegates to the DSL<->ir protocol; shared by all four dispatchers.
# ---------------------------------------------------------------------------


def _promote(v):
    """Wrap a bare python scalar (``0``, ``0.0``) or a raw ``ir.Value`` (e.g. an
    ``ArithValue`` a kernel carries directly) into a DSL numeric, at any depth. A
    DSL value -- not a raw ir.Value -- keeps the exemplar reconstructable by
    :func:`_pack_states` (a raw ir.Value has no __construct_from_ir_values__).
    Containers are rebuilt with promoted leaves; DSL values pass through.
    """
    if isinstance(v, (bool, int, float)):
        return as_dsl_value(as_ir_value(v))
    if isinstance(v, ir.Value):
        return as_dsl_value(v)
    if isinstance(v, dict):
        return {k: _promote(x) for k, x in v.items()}
    if isinstance(v, types.SimpleNamespace):
        return types.SimpleNamespace(**{k: _promote(x) for k, x in vars(v).items()})
    if isinstance(v, (list, tuple)):
        return type(v)(_promote(x) for x in v)
    return v


def _flatten_like(entry, out, path, ctx_label):
    """Flatten a branch output ``out`` into ir.Values ordered to match the entry
    template ``entry``: dict/namespace are aligned by key (order-insensitive, since
    a mapping's key order is not semantic), list/tuple by position. Raises a clear
    error if ``out`` does not match the entry (different keys, length, or dtype).
    Reordering to the entry's order is what keeps yielded values in the same slots
    on every branch, so the scf results pack back correctly.
    """

    def bad(detail):
        # A Python ``for`` over ``range`` is a device loop here, so a value whose
        # structure changes per iteration cannot be carried; the usual intent is a
        # loop unrolled while the kernel is traced.
        problem = f"{ctx_label}: carried variable '{path}' does not match the region entry: {detail}"
        if ctx_label == "for-body":
            return TypeError(
                f"{problem}. fix: to run the loop while the kernel is traced, write "
                "`for i in fx.range_constexpr(n):`; for a device loop, give the variable the same structure on "
                "every iteration."
            )
        return TypeError(
            f"{problem}. fix: give '{path}' the same keys, length and types on every path, or decide the "
            "condition while the kernel is traced with `fx.const_expr(...)`."
        )

    if isinstance(entry, dict):
        if not isinstance(out, dict) or set(out) != set(entry):
            got = sorted(out) if isinstance(out, dict) else type(out).__name__
            raise bad(f"expected dict with keys {sorted(entry)}, got {got}")
        return [v for k in entry for v in _flatten_like(entry[k], out[k], f"{path}[{k!r}]", ctx_label)]
    if isinstance(entry, types.SimpleNamespace):
        if not isinstance(out, types.SimpleNamespace) or set(vars(out)) != set(vars(entry)):
            got = sorted(vars(out)) if isinstance(out, types.SimpleNamespace) else type(out).__name__
            raise bad(f"expected SimpleNamespace with attrs {sorted(vars(entry))}, got {got}")
        return [
            v for k in vars(entry) for v in _flatten_like(getattr(entry, k), getattr(out, k), f"{path}.{k}", ctx_label)
        ]
    if isinstance(entry, (list, tuple)):
        if not isinstance(out, (list, tuple)) or len(out) != len(entry):
            got = f"{type(out).__name__} of length {len(out)}" if isinstance(out, (list, tuple)) else type(out).__name__
            raise bad(f"expected {type(entry).__name__} of length {len(entry)}, got {got}")
        return [v for i, (e, o) in enumerate(zip(entry, out)) for v in _flatten_like(e, o, f"{path}[{i}]", ctx_label)]
    # leaf: promote a bare scalar, then require the same ir.Type(s) as on entry
    out = as_dsl_value(as_ir_value(out)) if isinstance(out, (bool, int, float)) else out
    in_types, out_types = get_ir_types(entry), get_ir_types(out)
    if in_types != out_types:
        raise bad(f"expected dtype {in_types}, produced {out_types}")
    return extract_to_ir_values(out)


def _unpack_states(values):
    """Promote bare scalars, then flatten the carried-state pytree ``values`` to a
    flat ir.Value list + its ir.Types. Returns ``(exemplar, state_raw, result_types)``;
    ``exemplar`` (scalars promoted) is the template :func:`_pack_states` rebuilds from.
    """
    exemplar = [_promote(v) for v in values]
    return exemplar, extract_to_ir_values(exemplar), get_ir_types(exemplar)


def _unpack_branch_outputs(names, values, exemplar, ctx_label):
    """Flatten a branch/body output for scf.yield, aligning each carried variable to
    its entry structure (``names``/``exemplar`` are the entry side) so reordered
    dict/namespace keys still land in the right slots, and mismatches error.
    """
    out_raw = []
    for name, entry_v, out_v in zip(names, exemplar, values):
        out_raw.extend(_flatten_like(entry_v, out_v, name, ctx_label))
    return out_raw


def _pack_states(slots, exemplar):
    """Rebuild the carried-state pytree from flat ``slots`` using ``exemplar`` as
    the template (inverse of :func:`_unpack_states`)."""
    return construct_from_ir_values(type(exemplar), exemplar, list(slots))


def _collect_assigned_vars(body_stmts, active_symbols, orelse_stmts=None, test_expr=None):
    write_args = []
    invoked_args = []

    def add_unique(items, name):
        if isinstance(name, str) and name not in items:
            items.append(name)

    def in_active_symbols(name):
        return any(name in symbol_scope for symbol_scope in active_symbols)

    class RegionAnalyzer(ast.NodeVisitor):
        force_store = False

        @staticmethod
        def _get_call_base(func_node):
            if isinstance(func_node, ast.Attribute):
                if isinstance(func_node.value, ast.Attribute):
                    return RegionAnalyzer._get_call_base(func_node.value)
                if isinstance(func_node.value, ast.Name):
                    return func_node.value.id
            return None

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Store) or self.force_store:
                add_unique(write_args, node.id)

        def visit_Subscript(self, node):
            if isinstance(node.ctx, ast.Store):
                self.force_store = True
                self.visit(node.value)
                self.force_store = False
                self.visit(node.slice)
            else:
                self.generic_visit(node)

        def visit_Assign(self, node):
            self.force_store = True
            for target in node.targets:
                self.visit(target)
            self.force_store = False
            self.visit(node.value)

        def visit_AugAssign(self, node):
            self.force_store = True
            self.visit(node.target)
            self.force_store = False
            self.visit(node.value)

        def visit_Call(self, node):
            base_name = RegionAnalyzer._get_call_base(node.func)
            if base_name is not None and base_name != "self":
                add_unique(invoked_args, base_name)

            self.generic_visit(node)

    analyzer = RegionAnalyzer()
    analyzer.visit(ast.Module(body=body_stmts, type_ignores=[]))
    if orelse_stmts:
        analyzer.visit(ast.Module(body=orelse_stmts, type_ignores=[]))
    if test_expr is not None:
        analyzer.visit(ast.Module(body=[ast.Expr(value=test_expr)], type_ignores=[]))

    invoked_args = [name for name in invoked_args if name not in write_args]
    write_args = [name for name in write_args if in_active_symbols(name)]
    invoked_args = [name for name in invoked_args if in_active_symbols(name)]
    return write_args + invoked_args


def _names_bound_by_walrus(expr):
    """The names an assignment expression (``:=``) in *expr* binds in the function that evaluates *expr*."""
    names = []
    todo = [expr]
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Lambda):
            continue  # a ``:=`` in a lambda binds in the lambda
        if isinstance(node, ast.NamedExpr) and node.target.id not in names:
            names.append(node.target.id)
        todo.extend(ast.iter_child_nodes(node))
    return names


def _check_local_var(name, local_vars):
    if name not in local_vars:
        warnings.warn(
            f"Variable '{name}' is assigned inside a control flow body (while/if/for) "
            f"but is not a local variable in the current scope. "
            f"It may be a closure variable captured from an outer function. "
            f"Fix: pass it as a function parameter or assign it to a local variable "
            f"before the control flow statement.",
            stacklevel=2,
        )
        return None
    return local_vars[name]


def _state_value_expr(name):
    return ast.Call(
        func=ast.Name(id="__check_local_var", ctx=ast.Load()),
        args=[
            ast.Constant(value=name),
            ast.Call(func=ast.Name(id="locals", ctx=ast.Load()), args=[], keywords=[]),
        ],
        keywords=[],
    )


class _RegionReturn:
    """A ``return`` executed inside a rewritten region: an ``if`` branch or a dynamic loop body.

    The rewriter moves each region into a nested function, where a plain ``return`` would only leave that
    function. Such a ``return`` gives this marker instead, with the region's carried variables in ``state``.
    ``scf_if_dispatch`` hands it back when the branch was picked at trace time, and the code after the
    dispatch assigns ``state`` and returns ``value`` from the enclosing function. A region traced into
    ``scf.if``, ``scf.for`` or ``scf.while`` cannot return, so its dispatcher raises.
    """

    __slots__ = ("value", "where", "state")

    def __init__(self, value, where, state):
        self.value = value
        self.where = where
        self.state = state


def _reject_region_return(result, region, fix):
    if isinstance(result, _RegionReturn):
        raise NotImplementedError(
            f"{result.where}: `return` inside {region} is not supported: the region is traced into MLIR "
            f"control flow and cannot return from the enclosing function. {fix}"
        )


# Marks on generated ``return`` nodes: one that passes a nested region's marker on, and one already redirected.
_REGION_RETURN_ATTR = "_flydsl_region_return"
_PROPAGATE = "propagate"
_REDIRECTED = "redirected"


def _own_returns(stmts):
    """The ``return`` statements in *stmts* that return from the function holding *stmts*."""
    found = []
    todo = list(stmts)
    while todo:
        node = todo.pop()
        if isinstance(node, ast.Return):
            found.append(node)
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            todo.extend(
                c for c in ast.iter_child_nodes(node) if isinstance(c, (ast.stmt, ast.excepthandler, ast.match_case))
            )
    return found


def _redirect_region_returns(stmts, filename, first_lineno):
    """Make every ``return`` in the region *stmts* return a ``_RegionReturn``; True if the region has one.

    A ``return`` that passes on a nested region's marker (``return __if_result_N.value``) keeps that marker's
    location, so an error names the innermost ``return``.
    """
    returns = _own_returns(stmts)
    for node in returns:
        mark = getattr(node, _REGION_RETURN_ATTR, None)
        if mark == _REDIRECTED:
            continue
        if mark == _PROPAGATE:
            value = node.value
            where = ast.Attribute(value=ast.Name(node.value.value.id, ctx=ast.Load()), attr="where", ctx=ast.Load())
        else:
            value = node.value if node.value is not None else ast.Constant(value=None)
            where = ast.Constant(value=f"{filename}:{first_lineno + node.lineno}")
        state = ast.Call(
            func=ast.Name("scf_if_collect_results", ctx=ast.Load()),
            args=[
                ast.Name("__ret_names", ctx=ast.Load()),
                ast.Call(func=ast.Name("locals", ctx=ast.Load()), args=[], keywords=[]),
            ],
            keywords=[],
        )
        node.value = ast.Call(
            func=ast.Name("scf_region_return", ctx=ast.Load()), args=[value, where, state], keywords=[]
        )
        ast.fix_missing_locations(ast.copy_location(node.value, node))
        setattr(node, _REGION_RETURN_ATTR, _REDIRECTED)
    return bool(returns)


def _rewrite_cache_key(f, code):
    """The key *f*'s rewrite is cached under, or None when the rewrite depends on more than *f*'s code."""

    # The rewrite parses the wrapped function's source; every wrapper from one decorator shares its code.
    if inspect.unwrap(f) is not f:
        return None

    # The rewrite picks the function out by name, which a renamed function no longer shares with its code.
    if f.__name__ != code.co_name:
        return None

    # The AST diff is logged during the rewrite.
    if env.debug.ast_diff:
        return None

    # The rewrite and the JIT cache key read the source file, not the loaded code. Reusing a rewrite after the
    # file changed would store the old kernel under the new source's key.
    try:
        stat = os.stat(code.co_filename)
    except OSError:
        return None

    # By id: code objects from different files can compare equal.
    return (
        id(code),
        stat.st_size,
        stat.st_mtime_ns,
        env.debug.enable_debug_info,
    )


class ASTRewriter:
    transformers: List = []
    rewrite_globals: dict = {}
    # A kernel factory creates the same nested functions again on every call, so their rewritten code is reused.
    # An entry is dropped when its code object is freed, before the code's id can be reused.
    _rewrite_cache: dict = {}

    @classmethod
    def register(cls, transformer):
        cls.transformers.append(transformer)
        cls._rewrite_cache.clear()
        if hasattr(transformer, "rewrite_globals"):
            cls.rewrite_globals.update(transformer.rewrite_globals())
        return transformer

    @classmethod
    def transform(cls, f):
        if not cls.transformers:
            return f

        # The key and the entry stored at the end must hold the same code object, and another transform of f can
        # replace f.__code__ in place meanwhile, so read it once.
        code = f.__code__
        key = _rewrite_cache_key(f, code)
        cached = cls._rewrite_cache.get(key)
        if cached is not None:
            return cls._install_code(f, cached)

        f_src = dedent(inspect.getsource(f))
        module = ast.parse(f_src)
        assert isinstance(module.body[0], ast.FunctionDef), f"unexpected ast node {module.body[0]}"

        context = types.SimpleNamespace(python_globals=f.__globals__)
        context.filename = f.__code__.co_filename
        for transformer_ctor in cls.transformers:
            orig_code = ast.unparse(module) if env.debug.ast_diff else None
            func_node = module.body[0]
            rewriter = transformer_ctor(context=context, first_lineno=f.__code__.co_firstlineno - 1)
            func_node = rewriter.visit(func_node)
            if env.debug.ast_diff:
                new_code = ast.unparse(func_node)
                diff = list(
                    difflib.unified_diff(
                        orig_code.splitlines(),
                        new_code.splitlines(),
                        lineterm="",
                    )
                )
                log().info("[%s diff]\n%s", rewriter.__class__.__name__, "\n".join(diff))
            module.body[0] = func_node

        log().info("[final transformed code]\n\n%s", ast.unparse(module))

        if f.__closure__:
            enclosing_mod = ast.FunctionDef(
                name="enclosing_mod",
                args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
                body=[],
                decorator_list=[],
                type_params=[],
            )
            for var in f.__code__.co_freevars:
                enclosing_mod.body.append(
                    ast.Assign(
                        targets=[ast.Name(var, ctx=ast.Store())],
                        value=ast.Constant(None, kind="None"),
                    )
                )
            enclosing_mod = _set_lineno(enclosing_mod, module.body[0].lineno)
            enclosing_mod = ast.fix_missing_locations(enclosing_mod)
            enclosing_mod.body.extend(module.body)
            module.body = [enclosing_mod]

        module = ast.fix_missing_locations(module)
        module = ast.increment_lineno(module, f.__code__.co_firstlineno - 1)
        module_code_o = compile(module, f.__code__.co_filename, "exec")
        new_f_code_o = _find_func_in_code_object(module_code_o, f.__name__)
        if new_f_code_o is None:
            log().warning("could not find rewritten function %s in code object", f.__name__)
            return f

        if key is not None:
            cls._rewrite_cache[key] = new_f_code_o
            weakref.finalize(code, cls._rewrite_cache.pop, key, None)
        return cls._install_code(f, new_f_code_o)

    @classmethod
    def _install_code(cls, f, new_f_code_o):
        """Give *f* the rewritten code, rebuilding it when the rewrite dropped free variables."""
        for name, val in cls.rewrite_globals.items():
            f.__globals__[name] = val

        # AST transforms may remove free-variable references, e.g.
        # const_expr(True) is unpacked to True, dropping const_expr
        # from co_freevars.  This makes co_freevars shorter than
        # __closure__, so direct f.__code__ assignment raises ValueError.
        # Rebuild the function with a matching (smaller) closure.
        if f.__closure__ and new_f_code_o.co_freevars != f.__code__.co_freevars:
            old_cells = {name: cell for name, cell in zip(f.__code__.co_freevars, f.__closure__)}
            new_closure = []
            for var in new_f_code_o.co_freevars:
                if var in old_cells:
                    new_closure.append(old_cells[var])
                else:
                    raise RuntimeError(
                        f"AST rewriter produced free variable {var!r} that " f"is not in the original closure"
                    )
            new_f = types.FunctionType(
                new_f_code_o,
                f.__globals__,
                f.__name__,
                f.__defaults__,
                tuple(new_closure),
            )
            new_f.__kwdefaults__ = f.__kwdefaults__
            functools.update_wrapper(new_f, f)
            return new_f

        f.__code__ = new_f_code_o
        return f


_ASTREWRITE_MARKER = "_flydsl_ast_rewriter_generated_"


class SymbolScopeTracker:
    def __init__(self):
        self.scopes = []
        self.callables = []

    def record_symbol(self, name: str):
        if not self.scopes:
            return
        if name == "_":
            return
        self.scopes[-1].add(name)

    def record_callable(self, name: str):
        if not self.callables:
            return
        self.callables[-1].add(name)

    def snapshot_symbol_scopes(self):
        return self.scopes.copy()

    def snapshot_callable_scopes(self):
        return self.callables.copy()

    @contextlib.contextmanager
    def function_scope(self):
        self.scopes.append(set())
        self.callables.append(set())
        try:
            yield
        finally:
            self.scopes.pop()
            self.callables.pop()

    @contextlib.contextmanager
    def control_flow_scope(self):
        self.scopes.append(set())
        try:
            yield
        finally:
            self.scopes.pop()


class Transformer(ast.NodeTransformer):
    def __init__(self, context, first_lineno):
        super().__init__()
        self.context = context
        self.first_lineno = first_lineno
        self.symbol_scopes = SymbolScopeTracker()

    def _record_target_symbols(self, target):
        if isinstance(target, ast.Name):
            self.symbol_scopes.record_symbol(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for t in target.elts:
                self._record_target_symbols(t)
        elif isinstance(target, ast.Starred):
            self._record_target_symbols(target.value)

    def _visit_stmt_block(self, stmts):
        new_stmts = []
        for stmt in stmts:
            transformed = self.visit(stmt)
            if isinstance(transformed, list):
                new_stmts.extend(transformed)
            else:
                new_stmts.append(transformed)
        return new_stmts

    def visit_FunctionDef(self, node: ast.FunctionDef):
        if getattr(node, _ASTREWRITE_MARKER, None) == type(self).__name__:
            return node

        with self.symbol_scopes.function_scope():
            for arg in node.args.posonlyargs:
                self.symbol_scopes.record_symbol(arg.arg)
            for arg in node.args.args:
                self.symbol_scopes.record_symbol(arg.arg)
            for arg in node.args.kwonlyargs:
                self.symbol_scopes.record_symbol(arg.arg)
            node = self.generic_visit(node)

        return node

    def visit_Assign(self, node: ast.Assign):
        for target in node.targets:
            self._record_target_symbols(target)
        return self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign):
        self._record_target_symbols(node.target)
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        self._record_target_symbols(node.target)
        return self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr):
        self._record_target_symbols(node.target)
        return self.generic_visit(node)

    def visit_For(self, node: ast.For):
        with self.symbol_scopes.control_flow_scope():
            self._record_target_symbols(node.target)
            node.iter = self.visit(node.iter)
            with self.symbol_scopes.control_flow_scope():
                node.body = self._visit_stmt_block(node.body)
            if node.orelse:
                with self.symbol_scopes.control_flow_scope():
                    node.orelse = self._visit_stmt_block(node.orelse)
        return node

    def visit_If(self, node: ast.If):
        with self.symbol_scopes.control_flow_scope():
            node.test = self.visit(node.test)
            with self.symbol_scopes.control_flow_scope():
                node.body = self._visit_stmt_block(node.body)
            if node.orelse:
                with self.symbol_scopes.control_flow_scope():
                    node.orelse = self._visit_stmt_block(node.orelse)
        return node

    def visit_While(self, node: ast.While):
        with self.symbol_scopes.control_flow_scope():
            node.test = self.visit(node.test)
            with self.symbol_scopes.control_flow_scope():
                node.body = self._visit_stmt_block(node.body)
            if node.orelse:
                with self.symbol_scopes.control_flow_scope():
                    node.orelse = self._visit_stmt_block(node.orelse)
        return node

    def visit_With(self, node: ast.With):
        for item in node.items:
            if item.optional_vars is not None:
                self._record_target_symbols(item.optional_vars)
        return self.generic_visit(node)


def _operand_generator(expr: ast.expr) -> ast.GeneratorExp:
    """Wrap *expr* as ``(expr for _ in (0,))``: evaluated only when the fold asks for it."""
    return ast.GeneratorExp(
        elt=expr,
        generators=[
            ast.comprehension(
                target=ast.Name(id="__fly_once", ctx=ast.Store()),
                iter=ast.Tuple(elts=[ast.Constant(0)], ctx=ast.Load()),
                ifs=[],
                is_async=0,
            )
        ],
    )


@ASTRewriter.register
class RewriteBoolOps(Transformer):
    @staticmethod
    def dsl_and_(lhs, rhs):
        if hasattr(lhs, "__dsl_and__"):
            return lhs.__dsl_and__(rhs)
        if hasattr(rhs, "__dsl_and__"):
            return rhs.__dsl_and__(lhs)
        return lhs and rhs

    @staticmethod
    def dsl_or_(lhs, rhs):
        if hasattr(lhs, "__dsl_or__"):
            return lhs.__dsl_or__(rhs)
        if hasattr(rhs, "__dsl_or__"):
            return rhs.__dsl_or__(lhs)
        return lhs or rhs

    @staticmethod
    @thunk_runner
    def dsl_bool_op_(is_or, *operands):
        # Fold left like Python and return an operand, not a truth. Every operand arrives as a
        # one-shot generator, so each is evaluated at most once and only if the fold reaches it.
        # An operand whose truth is known at trace time either decides the chain, and is its
        # value, or leaves it alone and needs no op.
        combine = RewriteBoolOps.dsl_or_ if is_or else RewriteBoolOps.dsl_and_
        identity = not is_or
        result = None
        final = len(operands) - 1
        for index, operand in enumerate(operands):
            value = next(operand)
            if isinstance(value, Numeric):
                static = value.is_static()
            elif isinstance(value, ir.Value):
                static = False
            elif isinstance(value, (bool, int, float)):
                static = True
            else:
                warnings.warn(
                    f"`and` / `or` folds a {type(value).__name__} operand by its Python truth, "
                    "which a kernel cannot lower if the chain reaches the device. fix: decide on such a value at "
                    "trace time, outside the chain, such as `x = table.get(key)` and then "
                    "`if fx.const_expr(x is None): x = default`",
                    stacklevel=2,
                )
                static = True
            if static:
                if result is None:
                    # Nothing to fold it into: the chain is decided, or this is its value.
                    if bool(value) is not identity or index == final:
                        return value
                elif bool(value) is not identity:
                    # The chain is decided whatever came before, so it needs no op.
                    return Boolean(value) if isinstance(value, (bool, int, float, Numeric)) else value
                elif index == final:
                    # The chain is what came before, as a predicate.
                    return (
                        result.__dsl_bool__()
                        if isinstance(result, Numeric) and not isinstance(result, Boolean)
                        else result
                    )
                continue
            result = value if result is None else combine(result, value)
        return result

    @staticmethod
    def dsl_not_(x):
        if hasattr(x, "__dsl_not__"):
            return x.__dsl_not__()
        return not x

    @classmethod
    def rewrite_globals(cls):
        return {
            "dsl_and_": cls.dsl_and_,
            "dsl_or_": cls.dsl_or_,
            "dsl_bool_op_": cls.dsl_bool_op_,
            "dsl_not_": cls.dsl_not_,
        }

    def visit_Compare(self, node: ast.Compare):
        node = self.generic_visit(node)
        if len(node.ops) == 1:
            return node
        # Chained comparison `a < b < c` -> `(a < b) and (b < c)`, then reuse the
        # `and` lowering. Middle operands are evaluated by both comparisons.
        operands = [node.left] + node.comparators
        comparisons = []
        for i, op in enumerate(node.ops):
            comparison = ast.Compare(
                left=copy.deepcopy(operands[i]),
                ops=[copy.deepcopy(op)],
                comparators=[copy.deepcopy(operands[i + 1])],
            )
            comparisons.append(ast.copy_location(comparison, node))
        chained = ast.copy_location(ast.BoolOp(op=ast.And(), values=comparisons), node)
        chained = ast.fix_missing_locations(chained)
        return self.visit_BoolOp(chained)

    def visit_BoolOp(self, node: ast.BoolOp):
        node = self.generic_visit(node)

        if not isinstance(node.op, (ast.And, ast.Or)):
            return node

        # One call per chain, every operand a one-shot generator: keeps short-circuiting,
        # evaluates each operand once, and stays linear in the operand count. A generator is
        # what makes the rewrite transparent to a walrus, which binds in the enclosing function
        # rather than in the generator (PEP 572), unlike the lambda a thunk would otherwise need.
        result = ast.Call(
            func=ast.Name("dsl_bool_op_", ctx=ast.Load()),
            args=[ast.Constant(isinstance(node.op, ast.Or))] + [_operand_generator(rhs) for rhs in node.values],
            keywords=[],
        )

        return ast.copy_location(ast.fix_missing_locations(result), node)

    def visit_UnaryOp(self, node: ast.UnaryOp):
        node = self.generic_visit(node)
        if not isinstance(node.op, ast.Not):
            return node
        replacement = ast.Call(
            func=ast.Name("dsl_not_", ctx=ast.Load()),
            args=[node.operand],
            keywords=[],
        )
        return ast.copy_location(ast.fix_missing_locations(replacement), node)


@ASTRewriter.register
class ReplaceIfWithDispatch(Transformer):
    _counter = 0
    _DYNAMIC_IF_RETURN = (
        "an `if` whose condition is a dynamic value (scf.if)",
        "Assign the value in each branch and return it after the `if`; for an early exit, put the code that "
        "follows under the opposite condition.",
    )

    @staticmethod
    def _is_dynamic(cond):
        if isinstance(cond, ir.Value):
            return True
        if hasattr(cond, "value") and isinstance(cond.value, ir.Value):
            return True
        return False

    @staticmethod
    def _to_i1(cond):
        return as_ir_value(cond)

    @staticmethod
    def _normalize_named_values(names, values, names_label="names", values_label="values"):
        names = tuple(names or ())
        values = tuple(values or ())
        if len(names) != len(values):
            raise ValueError(
                f"{names_label} and {values_label} must have the same length, " f"got {len(names)} and {len(values)}"
            )
        return names, values

    @staticmethod
    def _normalize_branch_result(branch_result, state_names, state_map, branch_label):
        if not state_names:
            return []

        if isinstance(branch_result, dict):
            result_map = dict(branch_result)
        elif branch_result is None:
            result_map = {}
        elif len(state_names) == 1 and not isinstance(branch_result, (list, tuple)):
            result_map = {state_names[0]: branch_result}
        elif isinstance(branch_result, (list, tuple)) and len(branch_result) == len(state_names):
            result_map = dict(zip(state_names, branch_result))
        else:
            raise TypeError(
                f"{branch_label} must return dict/tuple/list for stateful dispatch; got {type(branch_result).__name__}"
            )

        values = []
        for name in state_names:
            if name in result_map:
                values.append(result_map[name])
            elif name in state_map:
                values.append(state_map[name])
            else:
                raise NameError(
                    f"variable '{name}' is not available before if/else and is not assigned in {branch_label}"
                )
        return values

    @staticmethod
    def _collect_result_dict(result_names, local_vars):
        return {name: local_vars[name] for name in result_names}

    @staticmethod
    def _pack_named_values(names, values):
        if not names:
            return None
        if len(names) == 1:
            return values[0]
        return tuple(values)

    @staticmethod
    def _call_branch(fn, result_names, state_values):
        # Read the arity off the code object: inspect.signature costs more than most branches it
        # dispatches. A bound method counts `self` in co_argcount but does not take it in the
        # call, and a partial has no code object at all, so both fall back to signature.
        code = getattr(fn, "__code__", None)
        if code is None:
            params = list(inspect.signature(fn).parameters.values())
            varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            argcount = sum(
                p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) for p in params
            )
        else:
            varargs = bool(code.co_flags & inspect.CO_VARARGS)
            argcount = code.co_argcount - inspect.ismethod(fn)
        if varargs or argcount >= len(state_values) + 1:
            return fn(result_names, *state_values)
        return fn(*state_values)

    @staticmethod
    def scf_if_dispatch(
        cond,
        then_fn,
        else_fn=None,
        *,
        result_names=(),
        result_values=(),
        state_names=(),
        state_values=(),
        auto_else=False,
    ):
        # Backward compatibility: old call-sites pass state_* only.
        if not result_names and state_names:
            result_names = state_names
        if not result_values and state_values:
            result_values = state_values
        result_names, result_values = ReplaceIfWithDispatch._normalize_named_values(
            result_names, result_values, "result_names", "result_values"
        )
        result_map = {name: value for name, value in zip(result_names, result_values)}

        if not ReplaceIfWithDispatch._is_dynamic(cond):
            taken = then_fn if cond else else_fn
            if taken is None:
                return ReplaceIfWithDispatch._pack_named_values(result_names, result_values)
            result = ReplaceIfWithDispatch._call_branch(taken, result_names, result_values)
            if isinstance(result, _RegionReturn):
                if result_names:
                    state = ReplaceIfWithDispatch._normalize_branch_result(
                        result.state, result_names, result_map, "selected branch"
                    )
                    result.state = ReplaceIfWithDispatch._pack_named_values(result_names, state)
                return result
            if not result_names:
                return ReplaceIfWithDispatch._pack_named_values(result_names, result_values)
            partial_values = ReplaceIfWithDispatch._normalize_branch_result(
                result, result_names, result_map, "selected branch"
            )
            return ReplaceIfWithDispatch._pack_named_values(result_names, partial_values)

        cond_i1 = ReplaceIfWithDispatch._to_i1(cond)
        if not isinstance(cond_i1, ir.Value):
            raise TypeError(f"dynamic if condition must lower to ir.Value, got {type(cond_i1).__name__}")

        none_vars = [name for name, value in zip(result_names, result_values) if as_ir_value(value) is None]
        if none_vars:
            raise TypeError(
                f"Variable(s) {none_vars} initialized as None before a dynamic "
                f"if/else (scf.if). Branches assign to these variables, but "
                f"None cannot be yielded as an scf.if result. Initialize them "
                f"with a value whose type matches the branch assignment (e.g. "
                f"fx.Int32(0), fx.Float32(0.0)), or wrap the condition with "
                f"const_expr() if it is a compile-time constant."
            )

        if not result_names:
            has_else = else_fn is not None
            if_op = scf.IfOp(cond_i1, [], has_else=has_else, loc=capture_user_location())
            with ir.InsertionPoint(if_op.regions[0].blocks[0]):
                result = ReplaceIfWithDispatch._call_branch(then_fn, result_names, result_values)
                _reject_region_return(result, *ReplaceIfWithDispatch._DYNAMIC_IF_RETURN)
                scf.YieldOp([], loc=capture_user_location())
            if has_else:
                if len(if_op.regions[1].blocks) == 0:
                    if_op.regions[1].blocks.append(*[])
                with ir.InsertionPoint(if_op.regions[1].blocks[0]):
                    result = ReplaceIfWithDispatch._call_branch(else_fn, result_names, result_values)
                    _reject_region_return(result, *ReplaceIfWithDispatch._DYNAMIC_IF_RETURN)
                    scf.YieldOp([], loc=capture_user_location())
            return ReplaceIfWithDispatch._pack_named_values(result_names, result_values)

        if else_fn is None:
            else_fn = lambda *args: {}

        # Unpack carried states to flat scf.if results; `exemplar` re-packs on exit.
        exemplar, state_raw, result_types = _unpack_states(result_values)
        if_op = scf.IfOp(cond_i1, result_types, has_else=True, loc=capture_user_location())

        def _emit_branch(fn, block, label):
            with ir.InsertionPoint(block):
                branch_inputs = _pack_states(state_raw, exemplar)
                branch_result = ReplaceIfWithDispatch._call_branch(fn, result_names, branch_inputs)
                _reject_region_return(branch_result, *ReplaceIfWithDispatch._DYNAMIC_IF_RETURN)
                branch_map = dict(zip(result_names, branch_inputs))
                branch_values = ReplaceIfWithDispatch._normalize_branch_result(
                    branch_result, result_names, branch_map, label
                )
                scf.YieldOp(
                    _unpack_branch_outputs(result_names, branch_values, exemplar, label),
                    loc=capture_user_location(),
                )

        _emit_branch(then_fn, if_op.regions[0].blocks[0], "then-branch")
        if len(if_op.regions[1].blocks) == 0:
            if_op.regions[1].blocks.append(*[])
        _emit_branch(else_fn, if_op.regions[1].blocks[0], "else-branch")

        final_values = _pack_states(if_op.results, exemplar)
        return ReplaceIfWithDispatch._pack_named_values(result_names, final_values)

    @classmethod
    def rewrite_globals(cls):
        return {
            "const_expr": const_expr,
            "__check_local_var": _check_local_var,
            "scf_if_dispatch": cls.scf_if_dispatch,
            "scf_ifexp_dispatch": cls.scf_ifexp_dispatch,
            "scf_if_collect_results": cls._collect_result_dict,
            "scf_region_return": _RegionReturn,
        }

    def visit_If(self, node: ast.If) -> List[ast.AST]:
        active_symbols_before_if = self.symbol_scopes.snapshot_symbol_scopes()
        if _is_constexpr(node.test):
            node.test = _unwrap_constexpr(node.test)
            node.body = self._visit_stmt_block(node.body)
            if node.orelse:
                node.orelse = self._visit_stmt_block(node.orelse)
            return node
        with self.symbol_scopes.control_flow_scope():
            node.test = self.visit(node.test)
            with self.symbol_scopes.control_flow_scope():
                node.body = self._visit_stmt_block(node.body)
            if node.orelse:
                with self.symbol_scopes.control_flow_scope():
                    node.orelse = self._visit_stmt_block(node.orelse)
            uid = ReplaceIfWithDispatch._counter
            ReplaceIfWithDispatch._counter += 1

            then_name = f"__then_{uid}"
            result_names = _collect_assigned_vars(node.body, active_symbols_before_if, node.orelse)
            has_return = _redirect_region_returns(node.body + node.orelse, self.context.filename, self.first_lineno)

            fn_args = [ast.arg(arg="__ret_names", annotation=None)] + [
                ast.arg(arg=v, annotation=None) for v in result_names
            ]

            def _state_return_node():
                return ast.Return(
                    value=ast.Call(
                        func=ast.Name(id="scf_if_collect_results", ctx=ast.Load()),
                        args=[
                            ast.Name(id="__ret_names", ctx=ast.Load()),
                            ast.Call(func=ast.Name(id="locals", ctx=ast.Load()), args=[], keywords=[]),
                        ],
                        keywords=[],
                    )
                )

            then_func = ast.FunctionDef(
                name=then_name,
                args=ast.arguments(posonlyargs=[], args=fn_args, kwonlyargs=[], kw_defaults=[], defaults=[]),
                body=list(node.body) + ([_state_return_node()] if result_names else []),
                decorator_list=[],
                type_params=[],
            )
            setattr(then_func, _ASTREWRITE_MARKER, type(self).__name__)
            then_func = ast.copy_location(then_func, node)
            then_func = ast.fix_missing_locations(then_func)

            dispatch_args = [node.test, ast.Name(then_name, ctx=ast.Load())]
            dispatch_keywords = []
            if result_names:
                dispatch_keywords.extend(
                    [
                        ast.keyword(
                            arg="result_names",
                            value=ast.Tuple(elts=[ast.Constant(value=v) for v in result_names], ctx=ast.Load()),
                        ),
                        ast.keyword(
                            arg="result_values",
                            value=ast.Tuple(
                                elts=[_state_value_expr(v) for v in result_names],
                                ctx=ast.Load(),
                            ),
                        ),
                    ]
                )
            result = [then_func]

            else_name = None
            synthesized_else = False
            if node.orelse:
                else_name = f"__else_{uid}"
                else_func = ast.FunctionDef(
                    name=else_name,
                    args=ast.arguments(
                        posonlyargs=[],
                        args=[ast.arg(arg="__ret_names", annotation=None)]
                        + [ast.arg(arg=v, annotation=None) for v in result_names],
                        kwonlyargs=[],
                        kw_defaults=[],
                        defaults=[],
                    ),
                    body=list(node.orelse) + ([_state_return_node()] if result_names else []),
                    decorator_list=[],
                    type_params=[],
                )
                setattr(else_func, _ASTREWRITE_MARKER, type(self).__name__)
                else_func = ast.copy_location(else_func, node)
                else_func = ast.fix_missing_locations(else_func)
                dispatch_args.append(ast.Name(else_name, ctx=ast.Load()))
                result.append(else_func)
            elif result_names:
                else_name = f"__else_{uid}"
                synthesized_else = True
                else_func = ast.FunctionDef(
                    name=else_name,
                    args=ast.arguments(
                        posonlyargs=[],
                        args=[ast.arg(arg="__ret_names", annotation=None)]
                        + [ast.arg(arg=v, annotation=None) for v in result_names],
                        kwonlyargs=[],
                        kw_defaults=[],
                        defaults=[],
                    ),
                    body=[_state_return_node()],
                    decorator_list=[],
                    type_params=[],
                )
                setattr(else_func, _ASTREWRITE_MARKER, type(self).__name__)
                else_func = ast.copy_location(else_func, node)
                else_func = ast.fix_missing_locations(else_func)
                dispatch_args.append(ast.Name(else_name, ctx=ast.Load()))
                result.append(else_func)

            if synthesized_else:
                dispatch_keywords.append(ast.keyword(arg="auto_else", value=ast.Constant(value=True)))

            dispatch_value = ast.Call(
                func=ast.Name("scf_if_dispatch", ctx=ast.Load()),
                args=dispatch_args,
                keywords=dispatch_keywords,
            )
            target = None
            if result_names and else_name is not None:
                if len(result_names) == 1:
                    target = ast.Name(id=result_names[0], ctx=ast.Store())
                else:
                    target = ast.Tuple(elts=[ast.Name(id=v, ctx=ast.Store()) for v in result_names], ctx=ast.Store())
            if has_return:
                # A branch picked at trace time may return a _RegionReturn: assign its carried variables, then
                # return its value from this function.
                result_var = f"__if_result_{uid}"
                propagate = ast.Return(
                    value=ast.Attribute(value=ast.Name(result_var, ctx=ast.Load()), attr="value", ctx=ast.Load())
                )
                setattr(propagate, _REGION_RETURN_ATTR, _PROPAGATE)
                on_return = [propagate]
                if target is not None:
                    state = ast.Attribute(value=ast.Name(result_var, ctx=ast.Load()), attr="state", ctx=ast.Load())
                    on_return.insert(0, ast.Assign(targets=[copy.deepcopy(target)], value=state))
                is_return = ast.Call(
                    func=ast.Name("isinstance", ctx=ast.Load()),
                    args=[ast.Name(result_var, ctx=ast.Load()), ast.Name("scf_region_return", ctx=ast.Load())],
                    keywords=[],
                )
                dispatch_stmts = [
                    ast.Assign(targets=[ast.Name(result_var, ctx=ast.Store())], value=dispatch_value),
                    ast.If(test=is_return, body=on_return, orelse=[]),
                ]
                if target is not None:
                    dispatch_stmts.append(ast.Assign(targets=[target], value=ast.Name(result_var, ctx=ast.Load())))
            elif target is not None:
                dispatch_stmts = [ast.Assign(targets=[target], value=dispatch_value)]
            else:
                dispatch_stmts = [ast.Expr(value=dispatch_value)]
            for dispatch_stmt in dispatch_stmts:
                dispatch_stmt = ast.copy_location(dispatch_stmt, node)
                dispatch_stmt = ast.fix_missing_locations(dispatch_stmt)
                result.append(dispatch_stmt)

            return result

    def visit_IfExp(self, node: ast.IfExp):
        node = self.generic_visit(node)
        empty_args = ast.arguments(
            posonlyargs=[],
            args=[],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        )
        return ast.copy_location(
            ast.Call(
                func=ast.Name("scf_ifexp_dispatch", ctx=ast.Load()),
                args=[
                    node.test,
                    ast.Lambda(args=empty_args, body=node.body),
                    ast.Lambda(args=empty_args, body=node.orelse),
                ],
                keywords=[],
            ),
            node,
        )

    @staticmethod
    def scf_ifexp_dispatch(cond, then_fn, else_fn):
        if not ReplaceIfWithDispatch._is_dynamic(cond):
            return then_fn() if cond else else_fn()

        cond_i1 = ReplaceIfWithDispatch._to_i1(cond)
        if not isinstance(cond_i1, ir.Value):
            raise TypeError(f"dynamic ifexp condition must lower to ir.Value, got {type(cond_i1).__name__}")

        # A ternary may evaluate to a container; treat its value as a single-entry
        # carried-state pytree. Probe both branches in a throwaway region to learn
        # the flat types and the template before building the real op.
        NAME = ("ternary result",)
        sandbox = scf.ExecuteRegionOp(result=[])
        sandbox.region.blocks.append()
        with ir.InsertionPoint(sandbox.region.blocks[0]):
            exemplar, _then_raw, yield_types = _unpack_states((then_fn(),))
            _unpack_branch_outputs(NAME, (else_fn(),), exemplar, "dynamic ifexp else-branch")
        sandbox.operation.erase()

        op = scf.IfOp(cond_i1, yield_types, has_else=True, loc=capture_user_location())
        with ir.InsertionPoint(op.regions[0].blocks[0]):
            then_raw = _unpack_branch_outputs(NAME, (then_fn(),), exemplar, "dynamic ifexp then-branch")
            scf.YieldOp(then_raw, loc=capture_user_location())
        if len(op.regions[1].blocks) == 0:
            op.regions[1].blocks.append()
        with ir.InsertionPoint(op.regions[1].blocks[0]):
            else_raw = _unpack_branch_outputs(NAME, (else_fn(),), exemplar, "dynamic ifexp else-branch")
            scf.YieldOp(else_raw, loc=capture_user_location())

        return _pack_states(op.results, exemplar)[0]


@ASTRewriter.register
class InsertEmptyYieldForSCFFor(Transformer):
    _counter = 0
    _DYNAMIC_FOR_RETURN = (
        "a dynamic `for` loop body (scf.for)",
        "Carry the value out of the loop and return it after the loop, or use range_constexpr(...) for a loop "
        "unrolled at trace time.",
    )

    # Loop directive keywords accepted on ``range(...)`` and forwarded verbatim
    # to the loop builders (``scf_for_dispatch`` / ``scf_range``). These tune how
    # a loop is emitted; they are NOT loop-carried state (``init``) nor the
    # positional start/stop/step. To add a new directive, add its name here and a
    # matching keyword-only parameter on the builders -- no other change needed.
    _LOOP_DIRECTIVE_KWARGS = ("unroll", "unroll_full")

    @staticmethod
    def _to_index(val):
        loc = capture_user_location()
        if isinstance(val, ir.Value):
            if val.type == ir.IndexType.get():
                return val
            return arith.IndexCastOp(ir.IndexType.get(), val, loc=loc).result
        if hasattr(val, "ir_value"):
            raw = val.ir_value()
            if isinstance(raw, ir.Value) and raw.type != ir.IndexType.get():
                return arith.IndexCastOp(ir.IndexType.get(), raw, loc=loc).result
            return raw
        if isinstance(val, int) and not isinstance(val, bool):
            return arith.ConstantOp(ir.IndexType.get(), val, loc=loc).result
        raise TypeError(f"_to_index expected ir.Value, object with ir_value(), or int; got {type(val).__name__}")

    @staticmethod
    def _apply_loop_unroll(for_op, unroll, unroll_full):
        """Attach an LLVM ``loop_annotation`` unroll hint to an ``scf.for``.

        ``unroll``/``unroll_full`` are unrolling directives only and are kept
        separate from the ``init`` loop-carried arguments. They must be pure
        Python constants (evaluated at trace time), not traced IR values:

        - ``unroll_full=True``     -> ``<full = true>``
        - ``unroll=N`` (N >= 2)    -> ``<count = N : i32>``
        - ``unroll=1``             -> ``<count = 1 : i32, disable = true>`` (no unrolling)
        - default (``unroll=-1``)  -> no annotation attached

        The attribute rides ``scf.for`` -> ``cf`` -> ``llvm.br`` and becomes
        ``!llvm.loop`` metadata; the LLVM backend performs the actual unrolling.
        """
        if isinstance(unroll, bool) or not isinstance(unroll, int):
            raise TypeError(f"for-loop `unroll` must be a Python int constant, got {type(unroll).__name__}")
        if not isinstance(unroll_full, bool):
            raise TypeError(f"for-loop `unroll_full` must be a Python bool constant, got {type(unroll_full).__name__}")
        if unroll_full:
            if unroll != -1:
                raise ValueError("for-loop `unroll` and `unroll_full=True` are mutually exclusive")
            body = "<full = true>"
        elif unroll != -1:
            if unroll < 1:
                raise ValueError(f"for-loop `unroll` count must be >= 1, got {unroll}")
            body = "<count = 1 : i32, disable = true>" if unroll == 1 else f"<count = {unroll} : i32>"
        else:
            return
        for_op.attributes["loop_annotation"] = ir.Attribute.parse(f"#llvm.loop_annotation<unroll = {body}>")
        if unroll_full or unroll >= 2:
            InsertEmptyYieldForSCFFor._warn_unroll_in_manual("unroll_full=True" if unroll_full else f"unroll={unroll}")

    _UNROLL_IN_MANUAL = (
        'fx.range({given}) is written in "manual" code (the kernel\'s region_mode, or the enclosing fx.region), '
        "where loops are emitted as written: the loop is not unrolled and {given} has no effect. fix: drop {given}, "
        "or write the copies of the body yourself, for example with range_constexpr"
    )

    @staticmethod
    def _warn_unroll_in_manual(given):
        """A ``RegionWarning`` at the loop's line where an unroll request is traced in manual code.

        The compiler keeps a loop of manual code as written, so the request is
        dropped there without a sign. A count of 1 asks for no unrolling, which
        is what the loop gets, so it is not warned about.
        """
        from ..expr.region import current_mode
        from .diagnostics import location_chain
        from .region_report import RegionWarning

        if current_mode() != "manual":
            return
        frames = location_chain(capture_user_location())
        file, line = (frames[0].filename, frames[0].line) if frames else ("<unknown>", 0)
        warnings.warn_explicit(
            RegionWarning(InsertEmptyYieldForSCFFor._UNROLL_IN_MANUAL.format(given=given)), RegionWarning, file, line
        )

    @staticmethod
    def scf_range(start, stop=None, step=None, *, init=None, unroll=-1, unroll_full=False):
        if stop is None:
            stop = start
            start = 0
        if step is None:
            step = 1
        start_val = InsertEmptyYieldForSCFFor._to_index(start)
        stop_val = InsertEmptyYieldForSCFFor._to_index(stop)
        step_val = InsertEmptyYieldForSCFFor._to_index(step)
        if init is not None:
            init = [as_ir_value(v) for v in init]
            loc = capture_user_location()
            for_op = scf.ForOp(start_val, stop_val, step_val, init, loc=loc)
            InsertEmptyYieldForSCFFor._apply_loop_unroll(for_op, unroll, unroll_full)
            _locate_block_args(for_op.body, loc)
            with ir.InsertionPoint(for_op.body):
                yield for_op.induction_variable, list(for_op.inner_iter_args)
        else:
            loc = capture_user_location()
            for_op = scf.ForOp(start_val, stop_val, step_val, loc=loc)
            InsertEmptyYieldForSCFFor._apply_loop_unroll(for_op, unroll, unroll_full)
            _locate_block_args(for_op.body, loc)
            with ir.InsertionPoint(for_op.body):
                yield for_op.induction_variable

    @staticmethod
    def scf_for_dispatch(
        start, stop, step, body_fn, *, result_names=(), result_values=(), unroll=-1, unroll_full=False
    ):
        # as_ir_value drops the DSL type, so record which bounds are unsigned first.
        unsigned = [isinstance(x, Numeric) and x.signed is False for x in (start, stop, step)]
        start_val = as_ir_value(start)
        stop_val = as_ir_value(stop)
        step_val = as_ir_value(step)

        i32_ty = ir.IntegerType.get_signless(32)
        i64_ty = ir.IntegerType.get_signless(64)
        idx_ty = ir.IndexType.get()
        names = ("start", "stop", "step")
        bounds = []
        for name, val in zip(names, (start_val, stop_val, step_val)):
            if not isinstance(val, ir.Value):
                raise TypeError(f"for-loop {name} must be i32 or i64, got {type(val).__name__}")
            if val.type not in (i32_ty, i64_ty, idx_ty):
                raise TypeError(f"for-loop {name} must be i32 or i64, got {val.type}")
            bounds.append(val)
        # An i64 bound makes the whole loop i64; narrower bounds are extended to match by their signedness.
        loop_ty = i64_ty if any(val.type == i64_ty for val in bounds) else i32_ty
        for i, (name, val) in enumerate(zip(names, bounds)):
            if val.type == idx_ty:
                log().warning("for-loop %s is index type, consider using fx.Int32 or fx.Int64 instead", name)
                bounds[i] = arith.IndexCastOp(loop_ty, val, loc=capture_user_location()).result
            elif val.type != loop_ty:
                extend = arith.ExtUIOp if unsigned[i] else arith.ExtSIOp
                bounds[i] = extend(loop_ty, val, loc=capture_user_location()).result
        start_val, stop_val, step_val = bounds

        result_names = tuple(result_names)
        result_values = tuple(result_values)
        result_map = {name: value for name, value in zip(result_names, result_values)}

        none_vars = [name for name, value in zip(result_names, result_values) if as_ir_value(value) is None]
        if none_vars:
            raise TypeError(
                f"Variable(s) {none_vars} initialized as None before a dynamic "
                f"for loop (scf.for). The loop body assigns to these variables, "
                f"but None cannot be yielded as an scf.for iter_arg. Initialize "
                f"them with a value whose type matches the loop body assignment "
                f"(e.g. fx.Int32(0), fx.Float32(0.0))."
            )

        if not result_names:
            loc = capture_user_location()
            for_op = scf.ForOp(start_val, stop_val, step_val, loc=loc)
            InsertEmptyYieldForSCFFor._apply_loop_unroll(for_op, unroll, unroll_full)
            _locate_block_args(for_op.body, loc)
            with ir.InsertionPoint(for_op.body):
                iv = for_op.induction_variable
                _reject_region_return(body_fn(iv, result_names), *InsertEmptyYieldForSCFFor._DYNAMIC_FOR_RETURN)
                scf.YieldOp([], loc=capture_user_location())
            return ReplaceIfWithDispatch._pack_named_values(result_names, result_values)

        # Unpack carried states to flat iter_args; `exemplar` re-packs body +
        # results. scf.for infers its result types from iter_args, so the flat
        # types are unused here.
        exemplar, state_raw, _ = _unpack_states(result_values)

        loc = capture_user_location()
        for_op = scf.ForOp(start_val, stop_val, step_val, state_raw, loc=loc)
        InsertEmptyYieldForSCFFor._apply_loop_unroll(for_op, unroll, unroll_full)
        _locate_block_args(for_op.body, loc)

        with ir.InsertionPoint(for_op.body):
            iv = for_op.induction_variable
            # pack the flat inner_iter_args back into each name's container shape
            inner_args = _pack_states(for_op.inner_iter_args, exemplar)

            body_result = body_fn(iv, result_names, *inner_args)
            _reject_region_return(body_result, *InsertEmptyYieldForSCFFor._DYNAMIC_FOR_RETURN)

            body_values = ReplaceIfWithDispatch._normalize_branch_result(
                body_result, result_names, result_map, "for-body"
            )
            scf.YieldOp(
                _unpack_branch_outputs(result_names, body_values, exemplar, "for-body"),
                loc=capture_user_location(),
            )

        final_values = _pack_states(for_op.results, exemplar)
        return ReplaceIfWithDispatch._pack_named_values(result_names, final_values)

    @classmethod
    def rewrite_globals(cls):
        return {
            "scf_range": cls.scf_range,
            "scf_for_dispatch": cls.scf_for_dispatch,
            "scf_for_collect_results": ReplaceIfWithDispatch._collect_result_dict,
        }

    @staticmethod
    def _is_yield(stmt):
        return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Yield)) or (
            isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Yield)
        )

    @staticmethod
    def _iter_call_name(iter_node):
        if not isinstance(iter_node, ast.Call):
            return None
        target = iter_node.func
        return getattr(target, "id", None) or getattr(target, "attr", None)

    @classmethod
    def _is_range_constexpr(cls, iter_node):
        return cls._iter_call_name(iter_node) == "range_constexpr"

    @classmethod
    def _is_range(cls, iter_node):
        return cls._iter_call_name(iter_node) == "range"

    @staticmethod
    def _has_init_kwarg(iter_node):
        if not isinstance(iter_node, ast.Call):
            return False
        return any(kw.arg == "init" for kw in iter_node.keywords)

    @classmethod
    def _extract_loop_directive_kwargs(cls, iter_node):
        """Pull the loop directive keywords (see ``_LOOP_DIRECTIVE_KWARGS``) off a
        ``range(...)`` call and forward them untouched to the loop builder.

        Only allow-listed directives are forwarded; ``init`` (loop-carried args)
        and the positional start/stop/step are left alone, so adding a directive
        never disturbs loop-state routing.
        """
        if not isinstance(iter_node, ast.Call):
            return []
        return [
            ast.keyword(arg=kw.arg, value=kw.value) for kw in iter_node.keywords if kw.arg in cls._LOOP_DIRECTIVE_KWARGS
        ]

    @staticmethod
    def _extract_range_args(iter_node):
        args = iter_node.args
        if len(args) == 1:
            return ast.Constant(value=0), args[0], ast.Constant(value=1)
        elif len(args) == 2:
            return args[0], args[1], ast.Constant(value=1)
        else:
            return args[0], args[1], args[2]

    def _transform_for_auto(self, node):
        start, stop, step = self._extract_range_args(node.iter)

        if isinstance(node.target, ast.Name):
            iv_name = node.target.id
        else:
            raise TypeError(
                "auto for-loop iter_args inference only supports a single loop variable; "
                f"got {ast.dump(node.target)}. Use range(..., init=[...]) for tuple unpacking."
            )

        active_symbols_before_for = self.symbol_scopes.snapshot_symbol_scopes()

        iv_active_before = any(iv_name in scope for scope in active_symbols_before_for)

        uid = InsertEmptyYieldForSCFFor._counter
        InsertEmptyYieldForSCFFor._counter += 1

        loop_carried_var_name = None
        if iv_active_before:
            loop_carried_var_name = f"__loop_carried_{uid}"

        with self.symbol_scopes.control_flow_scope():
            self.symbol_scopes.record_symbol(iv_name)
            node.body = self._visit_stmt_block(node.body)
        _redirect_region_returns(node.body, self.context.filename, self.first_lineno)

        if loop_carried_var_name:
            node.body.append(
                ast.copy_location(
                    ast.Assign(
                        targets=[ast.Name(id=loop_carried_var_name, ctx=ast.Store())],
                        value=ast.Name(id=iv_name, ctx=ast.Load()),
                    ),
                    node,
                )
            )
            active_symbols_before_for = list(active_symbols_before_for) + [{loop_carried_var_name}]

        result_names = _collect_assigned_vars(node.body, active_symbols_before_for)
        result_names = [n for n in result_names if n != iv_name]

        body_name = f"__for_body_{uid}"
        fn_args = (
            [ast.arg(arg=iv_name, annotation=None)]
            + [ast.arg(arg="__ret_names", annotation=None)]
            + [ast.arg(arg=v, annotation=None) for v in result_names]
        )

        if result_names:
            body_return = ast.Return(
                value=ast.Call(
                    func=ast.Name(id="scf_for_collect_results", ctx=ast.Load()),
                    args=[
                        ast.Name(id="__ret_names", ctx=ast.Load()),
                        ast.Call(func=ast.Name(id="locals", ctx=ast.Load()), args=[], keywords=[]),
                    ],
                    keywords=[],
                )
            )
            body_stmts = list(node.body) + [body_return]
        else:
            body_stmts = list(node.body)

        body_func = ast.FunctionDef(
            name=body_name,
            args=ast.arguments(
                posonlyargs=[],
                args=fn_args,
                kwonlyargs=[],
                kw_defaults=[],
                defaults=[],
            ),
            body=body_stmts,
            decorator_list=[],
            type_params=[],
        )
        body_func = ast.copy_location(body_func, node)
        body_func = ast.fix_missing_locations(body_func)

        dispatch_args = [start, stop, step, ast.Name(body_name, ctx=ast.Load())]
        dispatch_keywords = self._extract_loop_directive_kwargs(node.iter)
        if result_names:
            dispatch_keywords.extend(
                [
                    ast.keyword(
                        arg="result_names",
                        value=ast.Tuple(
                            elts=[ast.Constant(value=v) for v in result_names],
                            ctx=ast.Load(),
                        ),
                    ),
                    ast.keyword(
                        arg="result_values",
                        value=ast.Tuple(
                            elts=[_state_value_expr(v) for v in result_names],
                            ctx=ast.Load(),
                        ),
                    ),
                ]
            )

        dispatch_value = ast.Call(
            func=ast.Name("scf_for_dispatch", ctx=ast.Load()),
            args=dispatch_args,
            keywords=dispatch_keywords,
        )

        if result_names:
            if len(result_names) == 1:
                target = ast.Name(id=result_names[0], ctx=ast.Store())
            else:
                target = ast.Tuple(
                    elts=[ast.Name(id=v, ctx=ast.Store()) for v in result_names],
                    ctx=ast.Store(),
                )
            dispatch_stmt = ast.Assign(targets=[target], value=dispatch_value)
        else:
            dispatch_stmt = ast.Expr(value=dispatch_value)

        dispatch_stmt = ast.copy_location(dispatch_stmt, node)
        dispatch_stmt = ast.fix_missing_locations(dispatch_stmt)

        pre_stmts = []
        post_stmts = []
        if loop_carried_var_name:
            pre_stmt = ast.copy_location(
                ast.Assign(
                    targets=[ast.Name(id=loop_carried_var_name, ctx=ast.Store())],
                    value=ast.Name(id=iv_name, ctx=ast.Load()),
                ),
                node,
            )
            ast.fix_missing_locations(pre_stmt)
            pre_stmts.append(pre_stmt)

            post_stmt = ast.copy_location(
                ast.Assign(
                    targets=[ast.Name(id=iv_name, ctx=ast.Store())],
                    value=ast.Name(id=loop_carried_var_name, ctx=ast.Load()),
                ),
                node,
            )
            ast.fix_missing_locations(post_stmt)
            post_stmts.append(post_stmt)

        return pre_stmts + [body_func, dispatch_stmt] + post_stmts

    def visit_For(self, node: ast.For) -> ast.For:
        if self._is_range_constexpr(node.iter):
            # Keep the call: a bare `range` here would resolve to fx.range in a module that imports it.
            node = self.generic_visit(node)
            node = ast.fix_missing_locations(node)
            return node

        if self._is_range(node.iter) and not self._has_init_kwarg(node.iter):
            return self._transform_for_auto(node)

        if self._is_range(node.iter):
            node.iter.func = ast.Name(id="scf_range", ctx=ast.Load())
        line = ast.dump(node.iter)
        if "for_" in line or "scf.for_" in line or "scf_range" in line:
            with self.symbol_scopes.control_flow_scope():
                node.iter = self.visit(node.iter)
                with self.symbol_scopes.control_flow_scope():
                    if isinstance(node.target, ast.Name):
                        self.symbol_scopes.record_symbol(node.target.id)
                    node.body = self._visit_stmt_block(node.body)
                if node.orelse:
                    with self.symbol_scopes.control_flow_scope():
                        node.orelse = self._visit_stmt_block(node.orelse)
                new_yield = ast.Expr(ast.Yield(value=None))
                if node.body and not self._is_yield(node.body[-1]):
                    last_statement = node.body[-1]
                    assert (
                        last_statement.end_lineno is not None
                    ), f"last_statement {ast.unparse(last_statement)} must have end_lineno"
                    new_yield = ast.fix_missing_locations(_set_lineno(new_yield, last_statement.end_lineno))
                    node.body.append(new_yield)
                node = ast.fix_missing_locations(node)
        return node


@ASTRewriter.register
class ReplaceYieldWithSCFYield(Transformer):
    @staticmethod
    def scf_yield_(*args):
        if len(args) == 1 and isinstance(args[0], (list, ir.OpResultList)):
            args = list(args[0])
        processed = []
        for a in args:
            if isinstance(a, ir.Value):
                processed.append(a)
            elif hasattr(a, "ir_value"):
                processed.append(a.ir_value())
            else:
                processed.append(a)
        scf.YieldOp(processed, loc=capture_user_location())
        parent_op = ir.InsertionPoint.current.block.owner
        if hasattr(parent_op, "results") and len(parent_op.results):
            results = list(parent_op.results)
            if len(results) > 1:
                return results
            return results[0]

    @classmethod
    def rewrite_globals(cls):
        return {
            "scf_yield_": cls.scf_yield_,
        }

    def visit_Yield(self, node: ast.Yield) -> ast.Expr:
        if isinstance(node.value, ast.Tuple):
            args = node.value.elts
        else:
            args = [node.value] if node.value else []
        call = ast.copy_location(ast.Call(func=ast.Name("scf_yield_", ctx=ast.Load()), args=args, keywords=[]), node)
        call = ast.fix_missing_locations(call)
        return call


@ASTRewriter.register
class CanonicalizeWhile(Transformer):
    _counter = 0
    _DYNAMIC_WHILE_RETURN = (
        "a dynamic `while` loop body (scf.while)",
        "Carry the value out of the loop and return it after the loop.",
    )

    @staticmethod
    def scf_while_dispatch(before_fn, after_fn, *, result_names=(), result_values=(), condition_state=False):
        """Build an ``scf.while``.

        ``before_fn`` evaluates the condition. With ``condition_state`` it returns ``(condition, {name: value})``:
        the condition assigned these carried variables (``while (x := f(x)) < n``), and the loop body and the
        code after the loop see the assigned values, as in Python.
        """
        result_names, result_values = ReplaceIfWithDispatch._normalize_named_values(
            result_names, result_values, "result_names", "result_values"
        )
        result_map = {name: value for name, value in zip(result_names, result_values)}

        none_vars = [name for name, value in zip(result_names, result_values) if as_ir_value(value) is None]
        if none_vars:
            raise TypeError(
                f"Variable(s) {none_vars} initialized as None before a dynamic "
                f"while loop (scf.while). Branches assign to these variables, but "
                f"None cannot be yielded as an scf.while result. Initialize them "
                f"with a value whose type matches the loop body assignment (e.g. "
                f"fx.Int32(0), fx.Float32(0.0)), or wrap the condition with "
                f"const_expr() if it is a compile-time constant."
            )

        # Unpack carried states to the flat state before/after blocks carry;
        # `exemplar` re-packs per block.
        exemplar, state_raw, result_types = _unpack_states(result_values)
        loc = capture_user_location()
        while_op = scf.WhileOp(result_types, state_raw, loc=loc)
        # Give the loop-carried block arguments the user location.
        arg_locs = [loc] * len(result_types)
        while_op.regions[0].blocks.append(*result_types, arg_locs=arg_locs)
        while_op.regions[1].blocks.append(*result_types, arg_locs=arg_locs)

        with ir.InsertionPoint(while_op.regions[0].blocks[0]):
            before_args = list(while_op.regions[0].blocks[0].arguments)
            wrapped_before = _pack_states(before_args, exemplar) if result_names else []
            before_cond = ReplaceIfWithDispatch._call_branch(before_fn, result_names, wrapped_before)
            forwarded = before_args
            if condition_state:
                before_cond, assigned = before_cond
                cond_values = ReplaceIfWithDispatch._normalize_branch_result(
                    assigned, result_names, dict(zip(result_names, wrapped_before)), "while-condition"
                )
                forwarded = _unpack_branch_outputs(result_names, cond_values, exemplar, "while-condition")
            cond_i1 = ReplaceIfWithDispatch._to_i1(before_cond)
            if not isinstance(cond_i1, ir.Value):
                raise TypeError(f"dynamic while condition must lower to ir.Value, got {type(cond_i1).__name__}")
            scf.ConditionOp(cond_i1, forwarded, loc=capture_user_location())

        with ir.InsertionPoint(while_op.regions[1].blocks[0]):
            after_args = list(while_op.regions[1].blocks[0].arguments)
            wrapped_after = _pack_states(after_args, exemplar) if result_names else []
            body_result = ReplaceIfWithDispatch._call_branch(after_fn, result_names, wrapped_after)
            _reject_region_return(body_result, *CanonicalizeWhile._DYNAMIC_WHILE_RETURN)
            if result_names:
                body_values = ReplaceIfWithDispatch._normalize_branch_result(
                    body_result, result_names, result_map, "while-body"
                )
                scf.YieldOp(
                    _unpack_branch_outputs(result_names, body_values, exemplar, "while-body"),
                    loc=capture_user_location(),
                )
            else:
                scf.YieldOp([], loc=capture_user_location())

        if not result_names:
            return ReplaceIfWithDispatch._pack_named_values(result_names, result_values)

        final_values = _pack_states(while_op.results, exemplar)
        return ReplaceIfWithDispatch._pack_named_values(result_names, final_values)

    @classmethod
    def rewrite_globals(cls):
        return {
            "scf_while_dispatch": cls.scf_while_dispatch,
            "scf_while_collect_results": ReplaceIfWithDispatch._collect_result_dict,
        }

    def visit_While(self, node: ast.While) -> List[ast.AST]:
        if _is_constexpr(node.test):
            node.test = _unwrap_constexpr(node.test)
            node = super().visit_While(node)
            return node

        if node.orelse:
            raise NotImplementedError("while...else is not supported in dynamic while loops (scf.while)")

        active_symbols_before_while = self.symbol_scopes.snapshot_symbol_scopes()

        with self.symbol_scopes.control_flow_scope():
            node.test = self.visit(node.test)
            with self.symbol_scopes.control_flow_scope():
                node.body = self._visit_stmt_block(node.body)
            _redirect_region_returns(node.body, self.context.filename, self.first_lineno)

            uid = CanonicalizeWhile._counter
            CanonicalizeWhile._counter += 1

            result_names = _collect_assigned_vars(node.body, active_symbols_before_while, test_expr=node.test)
            # A name the condition binds with ``:=`` is carried: the body and the code after the loop read it.
            bound_in_condition = _names_bound_by_walrus(node.test)
            condition_state = bool(bound_in_condition)
            unbound = [name for name in bound_in_condition if name not in result_names]
            if unbound:
                raise NotImplementedError(
                    f"{self.context.filename}:{self.first_lineno + node.lineno}: `{unbound[0]}` is assigned with "
                    "`:=` in the condition of a dynamic `while` loop (scf.while) but has no value before the loop. "
                    "The loop carries what its condition assigns, and a carried variable needs a value of its type "
                    f"on entry: assign `{unbound[0]}` before the loop, or wrap the condition in const_expr() for a "
                    "loop run at trace time."
                )

            fn_args = [ast.arg(arg="__ret_names", annotation=None)] + [
                ast.arg(arg=v, annotation=None) for v in result_names
            ]

            def _state_return_node():
                return ast.Return(
                    value=ast.Call(
                        func=ast.Name(id="scf_while_collect_results", ctx=ast.Load()),
                        args=[
                            ast.Name(id="__ret_names", ctx=ast.Load()),
                            ast.Call(func=ast.Name(id="locals", ctx=ast.Load()), args=[], keywords=[]),
                        ],
                        keywords=[],
                    )
                )

            before_name = f"__while_before_{uid}"
            before_value = node.test
            if condition_state:
                # The condition first, then the variables as it left them.
                before_value = ast.Tuple(elts=[node.test, _state_return_node().value], ctx=ast.Load())
            before_func = ast.FunctionDef(
                name=before_name,
                args=ast.arguments(posonlyargs=[], args=fn_args, kwonlyargs=[], kw_defaults=[], defaults=[]),
                body=[ast.Return(value=before_value)],
                decorator_list=[],
                type_params=[],
            )
            setattr(before_func, _ASTREWRITE_MARKER, type(self).__name__)
            before_func = ast.copy_location(before_func, node)
            before_func = ast.fix_missing_locations(before_func)

            after_name = f"__while_after_{uid}"
            after_stmts = list(node.body) + ([_state_return_node()] if result_names else [])
            after_func = ast.FunctionDef(
                name=after_name,
                args=ast.arguments(posonlyargs=[], args=fn_args, kwonlyargs=[], kw_defaults=[], defaults=[]),
                body=after_stmts,
                decorator_list=[],
                type_params=[],
            )
            setattr(after_func, _ASTREWRITE_MARKER, type(self).__name__)
            after_func = ast.copy_location(after_func, node)
            after_func = ast.fix_missing_locations(after_func)

            dispatch_args = [ast.Name(before_name, ctx=ast.Load()), ast.Name(after_name, ctx=ast.Load())]
            dispatch_keywords = []
            if result_names:
                dispatch_keywords.extend(
                    [
                        ast.keyword(
                            arg="result_names",
                            value=ast.Tuple(
                                elts=[ast.Constant(value=v) for v in result_names],
                                ctx=ast.Load(),
                            ),
                        ),
                        ast.keyword(
                            arg="result_values",
                            value=ast.Tuple(
                                elts=[_state_value_expr(v) for v in result_names],
                                ctx=ast.Load(),
                            ),
                        ),
                    ]
                )
            if condition_state:
                dispatch_keywords.append(ast.keyword(arg="condition_state", value=ast.Constant(value=True)))

            dispatch_value = ast.Call(
                func=ast.Name("scf_while_dispatch", ctx=ast.Load()),
                args=dispatch_args,
                keywords=dispatch_keywords,
            )

            if result_names:
                if len(result_names) == 1:
                    target = ast.Name(id=result_names[0], ctx=ast.Store())
                else:
                    target = ast.Tuple(
                        elts=[ast.Name(id=v, ctx=ast.Store()) for v in result_names],
                        ctx=ast.Store(),
                    )
                dispatch_stmt = ast.Assign(targets=[target], value=dispatch_value)
            else:
                dispatch_stmt = ast.Expr(value=dispatch_value)
            dispatch_stmt = ast.copy_location(dispatch_stmt, node)
            dispatch_stmt = ast.fix_missing_locations(dispatch_stmt)

            return [before_func, after_func, dispatch_stmt]


@ASTRewriter.register
class FallbackLocations(Transformer):
    """Source-location fallback for bare MLIR ops.

    Wraps every user statement with ``with _flydsl_loc(__file__, line, col):``
    so bare MLIR ops emitted during tracing inherit the correct source line.

    Without this pass, ops that don't pass an explicit ``loc=`` kwarg and aren't
    built by an ``@dsl_loc_tracing`` primitive fall back to ``Location.current``,
    which during tracing is the kernel ``def`` line. That aggregates every bare
    op to the ``@flyc.kernel`` decorator line in ATT trace output (the Pattern-5
    hotspot-mapping artifact).

    This is a *floor*: decorated primitives re-capture a precise line+column
    call-site chain inside their own ``with`` scope, and ops with an explicit
    ``loc=`` are unaffected (explicit ``loc=`` beats ``Location.current``).

    Recurses into bodies of compound statements (``for``, ``while``, ``if``,
    ``with``, ``try``) so each inner statement gets its own location. Skips
    nested ``FunctionDef`` / ``AsyncFunctionDef`` / ``ClassDef`` and rewriter-
    generated nodes (``_ASTREWRITE_MARKER``).

    Gated by ``FLYDSL_DEBUG_ENABLE_DEBUG_INFO`` (the same env var that turns on
    DWARF emission downstream); a no-op otherwise so production pays nothing.

    Registered last so it only wraps user statements left after the other
    rewriters have run.
    """

    def __init__(self, context, first_lineno):
        super().__init__(context, first_lineno)
        self._enabled = env.debug.enable_debug_info

    @staticmethod
    @contextlib.contextmanager
    def _flydsl_loc(filename, line, col=0):
        # Floor location for un-decorated (bare) MLIR ops written directly in a
        # kernel/jit body. Decorated primitives override this via their own
        # capture_user_location() scope; ops with an explicit loc= are unaffected.
        with file_location(filename, line, col):
            yield

    @classmethod
    def rewrite_globals(cls):
        return {"_flydsl_loc": cls._flydsl_loc}

    def _abs_line(self, node):
        return self.first_lineno + node.lineno

    @staticmethod
    def _is_loc_with(stmt):
        if not isinstance(stmt, ast.With):
            return False
        for item in stmt.items:
            ce = item.context_expr
            if isinstance(ce, ast.Call) and isinstance(ce.func, ast.Name) and ce.func.id == "_flydsl_loc":
                return True
        return False

    def _wrap(self, stmt):
        if not self._enabled:
            return stmt
        if not hasattr(stmt, "lineno") or stmt.lineno is None:
            return stmt
        # Nested def/class are traced separately or run as plain Python.
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return stmt
        # Don't double-wrap an existing _flydsl_loc with.
        if self._is_loc_with(stmt):
            return stmt
        with_stmt = ast.With(
            items=[
                ast.withitem(
                    context_expr=ast.Call(
                        func=ast.Name("_flydsl_loc", ctx=ast.Load()),
                        args=[
                            ast.Constant(self.context.filename),
                            ast.Constant(self._abs_line(stmt)),
                            ast.Constant(getattr(stmt, "col_offset", 0)),
                        ],
                        keywords=[],
                    ),
                    optional_vars=None,
                )
            ],
            body=[stmt],
            type_comment=None,
        )
        return ast.copy_location(with_stmt, stmt)

    def _wrap_block(self, stmts):
        out = []
        for s in stmts:
            visited = self.visit(s)
            if isinstance(visited, list):
                out.extend(self._wrap(x) for x in visited)
            elif visited is not None:
                out.append(self._wrap(visited))
        return out

    def visit_FunctionDef(self, node: ast.FunctionDef):
        if not self._enabled:
            return node
        if getattr(node, _ASTREWRITE_MARKER, None) is not None:
            return node
        node.body = self._wrap_block(node.body)
        return node

    def visit_AsyncFunctionDef(self, node):
        return self.visit_FunctionDef(node)

    def visit_For(self, node: ast.For):
        node.body = self._wrap_block(node.body)
        if node.orelse:
            node.orelse = self._wrap_block(node.orelse)
        return node

    def visit_AsyncFor(self, node):
        return self.visit_For(node)

    def visit_While(self, node: ast.While):
        node.body = self._wrap_block(node.body)
        if node.orelse:
            node.orelse = self._wrap_block(node.orelse)
        return node

    def visit_If(self, node: ast.If):
        node.body = self._wrap_block(node.body)
        if node.orelse:
            node.orelse = self._wrap_block(node.orelse)
        return node

    def visit_With(self, node: ast.With):
        # Already-wrapped _flydsl_loc blocks are idempotent: don't recurse and
        # re-wrap their single inner statement.
        if self._is_loc_with(node):
            return node
        node.body = self._wrap_block(node.body)
        return node

    def visit_AsyncWith(self, node):
        return self.visit_With(node)

    def visit_Try(self, node: ast.Try):
        node.body = self._wrap_block(node.body)
        for handler in node.handlers:
            handler.body = self._wrap_block(handler.body)
        if node.orelse:
            node.orelse = self._wrap_block(node.orelse)
        if node.finalbody:
            node.finalbody = self._wrap_block(node.finalbody)
        return node
