# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Pre-trace L1 dependency-manifest cache in front of the IR-addressed disk cache."""

import builtins
import hashlib
import inspect
import json
import os
import sys
import types
from array import array
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from ..utils.file import atomic_write
from .protocol import cache_signature

_BUILTIN_NAMES = frozenset(dir(builtins))

_STDLIB_PREFIXES = tuple(
    {
        os.path.realpath(sys.prefix)
        + f"/lib/python{sys.version_info.major}.{sys.version_info.minor}",
        os.path.realpath(sys.base_prefix)
        + f"/lib/python{sys.version_info.major}.{sys.version_info.minor}",
    }
)

_SKIP_FRAMEWORK_SUBDIRS = (
    "/dist-packages/torch/",
    "/site-packages/torch/",
    "/dist-packages/triton/",
    "/site-packages/triton/",
    "/dist-packages/numpy/",
    "/site-packages/numpy/",
    "/dist-packages/scipy/",
    "/site-packages/scipy/",
    "/dist-packages/pytest/",
    "/site-packages/pytest/",
    "/dist-packages/_pytest/",
    "/site-packages/_pytest/",
    "/flydsl/",
)

_MAX_PACKAGE_PY_FILES = 1000


@lru_cache(maxsize=8192)
def _cached_file_sha256(path: str, mtime_ns: int, size: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def file_sha256_fast(path: str, *, direct_small: bool = False) -> str | None:
    try:
        st = os.stat(path)
        if direct_small and st.st_size <= 262144:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                h.update(f.read())
            return h.hexdigest()
        return _cached_file_sha256(path, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _is_trackable_py(path: str) -> bool:
    if not path or not path.endswith(".py") or path.startswith("<"):
        return False
    norm = path.replace("\\", "/")
    for s in _SKIP_FRAMEWORK_SUBDIRS:
        if s in norm:
            return False
    for pfx in _STDLIB_PREFIXES:
        if (
            path.startswith(pfx)
            and "dist-packages" not in norm
            and "site-packages" not in norm
        ):
            return False
    return True


@lru_cache(maxsize=128)
def _dir_py_count_capped(root_dir: str, cap: int = _MAX_PACKAGE_PY_FILES + 1) -> int:
    count = 0
    root = Path(root_dir)
    if not root.is_dir():
        return 0
    for _ in root.rglob("*.py"):
        count += 1
        if count >= cap:
            break
    return count


def _resolve_package_root(fn: types.FunctionType) -> str | None:
    """Resolve the package directory whose module-level data/helper `.py` files scope `fn`."""
    co_file = getattr(fn.__code__, "co_filename", "")
    if not co_file or co_file.startswith("<"):
        return None
    real_co = os.path.realpath(co_file)
    mod_name = getattr(fn, "__module__", "") or ""
    parts = [p for p in mod_name.split(".") if p and p != "__main__"]
    for depth in (1, 2, 3):
        if len(parts) < depth:
            break
        pkg_name = ".".join(parts[:depth])
        mod = sys.modules.get(pkg_name)
        mod_file = getattr(mod, "__file__", None) if mod is not None else None
        if not mod_file:
            continue
        cand_dir = os.path.realpath(os.path.dirname(mod_file))
        if not os.path.basename(mod_file).startswith("__init__."):
            return cand_dir
        if _dir_py_count_capped(cand_dir) <= _MAX_PACKAGE_PY_FILES:
            return cand_dir
    return os.path.dirname(real_co)


@lru_cache(maxsize=128)
def _cached_dir_tree_digest(root_dir: str) -> str:
    h = hashlib.sha256()
    root = Path(root_dir)
    if not root.is_dir():
        return ""
    for py_file in sorted(root.rglob("*.py")):
        digest = file_sha256_fast(str(py_file))
        if digest is not None:
            rel = py_file.relative_to(root).as_posix()
            h.update(f"{rel}:{digest}\n".encode())
    return h.hexdigest()


def package_tree_digest(
    fn: types.FunctionType, *, force_stat: bool = False
) -> tuple[str | None, str]:
    root_dir = _resolve_package_root(fn)
    if not root_dir:
        return None, ""
    if force_stat:
        _cached_dir_tree_digest.cache_clear()
        _cached_file_sha256.cache_clear()
    return root_dir, _cached_dir_tree_digest(root_dir)


class TraceDepRecorder:
    """Lightweight `sys.setprofile` recorder capturing all `.py` files called during `_trace()`."""

    def __init__(self, covered_root: str | None = None):
        self.covered_root = (
            (covered_root.rstrip("/\\") + os.sep) if covered_root else None
        )
        self._seen_codes: set[types.CodeType] = set()
        self._prev_profile = None

    def _hook(self, frame, event, arg):
        if event == "call":
            self._seen_codes.add(frame.f_code)
        if self._prev_profile is not None:
            self._prev_profile(frame, event, arg)

    def __enter__(self):
        self._prev_profile = sys.getprofile()
        sys.setprofile(self._hook)
        return self

    def __exit__(self, *exc):
        sys.setprofile(self._prev_profile)

    def collect_deps(self, link_libs: Iterable[str] = ()) -> list[list[str]]:
        paths: set[str] = set()
        for co in self._seen_codes:
            fn = co.co_filename
            if not _is_trackable_py(fn):
                continue
            rfn = os.path.realpath(fn)
            if self.covered_root and rfn.startswith(self.covered_root):
                continue
            paths.add(rfn)
        for lib in link_libs or ():
            if lib:
                paths.add(os.path.realpath(str(lib)))
        deps: list[list[str]] = []
        for p in sorted(paths):
            d = file_sha256_fast(p, direct_small=True)
            if d is not None:
                deps.append([p, d])
        return deps


class _Unfingerprintable(Exception):
    pass


def _canon_type(t: type) -> str:
    return f"{t.__module__}:{t.__qualname__}"


def _canon_value(val, visited: set[int], depth: int = 0):
    if depth > 24:
        raise _Unfingerprintable("max depth exceeded")
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, bytes):
        return ("bytes", val.hex())
    if isinstance(val, array):
        return ("array", val.typecode, hashlib.sha256(val.tobytes()).hexdigest())
    t = type(val)
    tname = _canon_type(t)
    if tname == "torch:dtype":
        return ("dtype", str(val))
    if isinstance(val, type):
        if hasattr(val, "__cache_signature__"):
            try:
                return (
                    "type_sig",
                    _canon_type(val),
                    _canon_value(val.__cache_signature__(), visited, depth + 1),
                )
            except Exception:
                pass
        return ("type", _canon_type(val))
    if isinstance(val, (tuple, list)):
        return (t.__name__, [_canon_value(x, visited, depth + 1) for x in val])
    if isinstance(val, (set, frozenset)):
        items = [_canon_value(x, visited, depth + 1) for x in val]
        return (t.__name__, sorted(items, key=repr))
    if isinstance(val, dict):
        return (
            "dict",
            [
                (str(k), _canon_value(v, visited, depth + 1))
                for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
            ],
        )
    if isinstance(val, types.ModuleType):
        return ("mod", val.__name__)
    if isinstance(val, types.BuiltinFunctionType):
        return ("builtin", f"{val.__module__}:{val.__qualname__}")

    vid = id(val)
    if vid in visited:
        return ("cycle", tname)

    if tname == "flydsl.compiler.kernel_function:KernelFunction":
        visited.add(vid)
        try:
            return (
                "KernelFunction",
                val._name,
                val._known_block_size,
                _canon_func(val._func, visited, depth + 1),
            )
        finally:
            visited.remove(vid)
    if tname == "flydsl.compiler.jit_function:JitFunction":
        visited.add(vid)
        try:
            return (
                "JitFunction",
                _canon_value(val.compile_hints, visited, depth + 1),
                _canon_func(val.func, visited, depth + 1),
            )
        finally:
            visited.remove(vid)
    if isinstance(val, types.FunctionType):
        if (getattr(val, "__module__", "") or "").startswith("flydsl."):
            return ("flydsl_fn", f"{val.__module__}:{val.__qualname__}")
        visited.add(vid)
        try:
            return _canon_func(val, visited, depth + 1)
        finally:
            visited.remove(vid)
    if isinstance(val, types.MethodType):
        visited.add(vid)
        try:
            return (
                "method",
                _canon_value(val.__self__, visited, depth + 1),
                _canon_func(val.__func__, visited, depth + 1),
            )
        finally:
            visited.remove(vid)

    if hasattr(val, "__cache_signature__"):
        return (
            "csig",
            tname,
            _canon_value(val.__cache_signature__(), visited, depth + 1),
        )

    if hasattr(val, "__dict__"):
        visited.add(vid)
        try:
            return ("obj", tname, _canon_value(vars(val), visited, depth + 1))
        finally:
            visited.remove(vid)
    if hasattr(t, "__slots__"):
        visited.add(vid)
        try:
            slots = {}
            for cls in t.__mro__:
                s = getattr(cls, "__slots__", ())
                if isinstance(s, str):
                    s = (s,)
                for name in s:
                    if hasattr(val, name):
                        slots[name] = getattr(val, name)
            return ("slots", tname, _canon_value(slots, visited, depth + 1))
        finally:
            visited.remove(vid)

    raise _Unfingerprintable(f"opaque value of type {tname}")


@lru_cache(maxsize=4096)
def _cached_code_id(co: types.CodeType):
    return (
        co.co_filename,
        co.co_qualname,
        co.co_firstlineno,
        co.co_argcount,
        co.co_kwonlyargcount,
        co.co_flags,
        hashlib.sha256(co.co_code).hexdigest()[:24],
        [_canon_code_const(c) for c in co.co_consts],
    )


def _canon_code_const(c):
    if c is None or isinstance(c, (bool, int, float, str)):
        return c
    if isinstance(c, bytes):
        return c.hex()
    if isinstance(c, tuple):
        return [_canon_code_const(x) for x in c]
    if isinstance(c, frozenset):
        return sorted((_canon_code_const(x) for x in c), key=repr)
    if isinstance(c, types.CodeType):
        return (
            "code",
            c.co_qualname,
            c.co_firstlineno,
            hashlib.sha256(c.co_code).hexdigest()[:24],
            [_canon_code_const(x) for x in c.co_consts],
        )
    return repr(c)


@lru_cache(maxsize=4096)
def _all_code_names(co: types.CodeType) -> tuple[str, ...]:
    names: set[str] = set(co.co_names)
    for c in co.co_consts:
        if isinstance(c, types.CodeType):
            names.update(_all_code_names(c))
    return tuple(sorted(names))


def _canon_func(fn: types.FunctionType, visited: set[int], depth: int):
    co = fn.__code__
    code_id = _cached_code_id(co)
    cells = []
    if fn.__closure__:
        for name, cell in zip(co.co_freevars, fn.__closure__):
            try:
                cval = cell.cell_contents
            except ValueError:
                cells.append((name, "<empty>"))
            else:
                cells.append((name, _canon_value(cval, visited, depth + 1)))

    globs = []
    f_globals = fn.__globals__
    for gname in _all_code_names(co):
        if gname in _BUILTIN_NAMES or gname not in f_globals:
            continue
        gval = f_globals[gname]
        if isinstance(gval, types.ModuleType):
            continue
        gmod = getattr(gval, "__module__", "") or ""
        if gmod.startswith("flydsl.") and isinstance(
            gval, (type, types.FunctionType, types.BuiltinFunctionType)
        ):
            globs.append((gname, ("flydsl_sym", f"{gmod}:{getattr(gval, '__qualname__', gname)}")))
            continue
        globs.append((gname, _canon_value(gval, visited, depth + 1)))

    defaults = (
        _canon_value(fn.__defaults__, visited, depth + 1)
        if fn.__defaults__
        else None
    )
    kwdefaults = (
        _canon_value(fn.__kwdefaults__, visited, depth + 1)
        if fn.__kwdefaults__
        else None
    )
    return ("fn", code_id, cells, globs, defaults, kwdefaults)


def compute_pretrace_l1_key(
    jf,
    bound_self,
    bound,
    effective_hints: dict,
    backend,
    pipeline_cfg,
    flydsl_key_str: str,
    env_vals: tuple,
    enable_debug_info: bool,
    tracing: bool,
    force_stat: bool = False,
) -> tuple[str | None, str | None]:
    """Return `(l1_key, covered_pkg_root)` or `(None, None)` if any input is opaque."""
    try:
        visited: set[int] = set()
        fn_fp = _canon_func(jf.func, visited, 0)
        self_fp = (
            _canon_value(bound_self, visited, 0)
            if bound_self is not None
            else None
        )
        pkg_root, pkg_digest = package_tree_digest(jf.func, force_stat=force_stat)

        sig = jf._sig
        from ..expr.typing import Constexpr
        from .jit_argument import is_type_param_annotation

        arg_fps = []
        for pname, aval in bound.arguments.items():
            ann = sig.parameters[pname].annotation
            if ann is not inspect.Parameter.empty and (
                Constexpr.is_constexpr_annotation(ann)
                or is_type_param_annotation(ann)
            ):
                arg_fps.append((pname, "c", _canon_value(aval, visited, 0)))
            else:
                arg_fps.append(
                    (pname, "r", _canon_value(cache_signature(aval), visited, 0))
                )

        payload = {
            "v": 1,
            "flydsl": hashlib.sha256(flydsl_key_str.encode()).hexdigest(),
            "pkg_py": pkg_digest,
            "sys_path": list(sys.path),
            "target": [
                backend.target.backend,
                backend.target.arch,
                backend.target.warp_size,
            ],
            "backend": backend.hash(),
            "pipeline": pipeline_cfg.fragments,
            "llvm_options": pipeline_cfg.llvm_opts,
            "env": env_vals,
            "dbg": bool(enable_debug_info),
            "ktrace": bool(tracing),
            "hints": _canon_value(effective_hints, visited, 0),
            "self": self_fp,
            "fn": fn_fp,
            "args": arg_fps,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(raw).hexdigest(), pkg_root
    except Exception:
        return None, None


def read_l1_index(
    cache_dir: Path, l1_key: str, *, force_stat: bool = False
) -> tuple[str, str] | None:
    idx_file = cache_dir / f"{l1_key}.l1"
    if not idx_file.is_file():
        return None
    try:
        if force_stat:
            _cached_file_sha256.cache_clear()
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        ck = data.get("cache_key")
        dk = data.get("disk_key")
        if not ck or not dk:
            return None
        for dep_path, dep_sha in data.get("deps", ()):
            cur_sha = file_sha256_fast(dep_path, direct_small=True)
            if cur_sha != dep_sha:
                return None
        return ck, dk
    except Exception:
        return None


def write_l1_index(
    cache_dir: Path,
    l1_key: str,
    cache_key: str,
    disk_key: str,
    deps: list[list[str]],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_file = cache_dir / f"{l1_key}.l1"
    try:
        payload = json.dumps(
            {"cache_key": cache_key, "disk_key": disk_key, "deps": deps},
            separators=(",", ":"),
        )
        with atomic_write(idx_file, mode="w") as f:
            f.write(payload)
    except Exception:
        pass
