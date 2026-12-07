# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

import ctypes
import hashlib
import importlib
import inspect
import os
import pickle
import threading
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .._mlir import ir
from .._mlir.execution_engine import ExecutionEngine

_GPU_MODULE_INIT = "flydsl_gpu_module_init"
_GPU_MODULE_LOAD_TO_DEVICE = "flydsl_gpu_module_load_to_device"
_EMPTY = inspect.Parameter.empty


def _qualname(fn: Callable) -> Optional[str]:
    """Serialise a callable as ``module:qualname``; return None if not possible.

    Rejects anything that can't round-trip through ``_resolve_qualname``:

    - Missing ``__module__`` / ``__qualname__``.
    - ``__qualname__`` containing ``<`` (lambdas → ``<lambda>``,
      nested / closure functions → ``<locals>``, comprehensions, etc.).
    - Bound methods: ``__qualname__`` looks fine (``Class.method``) but
      resolving it yields the *unbound* function, silently dropping ``self``.

    As a final safety net we verify the generated ref actually resolves
    back to *fn* in the current process — if not, we refuse.
    """
    mod = getattr(fn, "__module__", None)
    qn = getattr(fn, "__qualname__", None)
    if not mod or not qn:
        return None
    if "<" in qn:
        return None
    if getattr(fn, "__self__", None) is not None:
        return None
    ref = f"{mod}:{qn}"
    # Round-trip check: guarantees the symbol is actually reachable
    # under the name we plan to write into the pickle stream.
    if _resolve_qualname(ref) is not fn:
        return None
    return ref


def _resolve_qualname(ref: str) -> Optional[Callable]:
    """Inverse of _qualname; silently returns None on failure."""
    try:
        mod_name, qn = ref.split(":", 1)
        obj = importlib.import_module(mod_name)
        for part in qn.split("."):
            obj = getattr(obj, part)
        return obj
    except Exception:
        return None


@lru_cache(maxsize=4)
def _resolve_runtime_libs(backend: Optional[str] = None) -> List[str]:
    """Runtime libraries of *backend* (default: the compile backend)."""
    from .backends import _runtime_lib_basenames

    mlir_libs_dir = Path(__file__).parent.parent / "_mlir" / "_mlir_libs"
    libs = [mlir_libs_dir / name for name in _runtime_lib_basenames(backend)]
    for lib in libs:
        if not lib.exists():
            raise FileNotFoundError(f"Required JIT runtime library not found: {lib}\nPlease rebuild the project.")
    if os.name == "nt":
        from ..runtime.device_runtime.rocm import _preload_runtime_libs

        _preload_runtime_libs(libs)
    return [str(p) for p in libs]


def _pack_ciface_args(*args) -> ctypes.c_void_p:
    """Pack args for MLIR's packed-args wrapper (one holder cell per arg)."""
    holders = [ctypes.c_void_p(ctypes.addressof(a)) for a in args]
    packed = (ctypes.c_void_p * len(args))()
    for i, h in enumerate(holders):
        packed[i] = ctypes.addressof(h)
    result = ctypes.c_void_p(ctypes.addressof(packed))
    result._keepalive = (packed, holders, args)  # keep intermediates alive  # type: ignore[attr-defined]
    return result


class GpuJitModule:
    """Owns GPU modules loaded for one ExecutionEngine."""

    def __init__(self, engine: ExecutionEngine, modules: List[int]):
        self.engine = engine
        self.modules = list(modules)
        self._runtime_lib = ctypes.CDLL(str(_resolve_runtime_libs()[0]))
        self._runtime_lib.mgpuModuleUnload.argtypes = [ctypes.c_void_p]
        self._runtime_lib.mgpuModuleUnload.restype = None
        self._unloaded = False

    def unload(self) -> None:
        if self._unloaded:
            return
        try:
            for module in self.modules:
                if module:
                    self._runtime_lib.mgpuModuleUnload(ctypes.c_void_p(module))
            self.modules.clear()
        finally:
            self._unloaded = True

    def __del__(self):
        self.unload()


def _load_gpu_modules(engine: ExecutionEngine) -> List[int]:
    """Load embedded GPU modules through explicit symbols emitted by FlyDSL."""
    init_ptr = engine.raw_lookup(_GPU_MODULE_INIT)
    load_ptr = engine.raw_lookup(_GPU_MODULE_LOAD_TO_DEVICE)
    if not init_ptr or not load_ptr:
        raise RuntimeError(
            "compiled module does not expose FlyDSL ROCm module loader symbols; "
            "make sure the FlyDSL ROCm explicit-module offloading handler is registered"
        )

    init = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(init_ptr)
    load = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(load_ptr)

    module = ctypes.c_void_p()
    err = ctypes.c_int32(0)
    packed_ciface_arg = _pack_ciface_args(module, err)
    init(packed_ciface_arg)
    if err.value != 0:
        raise RuntimeError(f"{_GPU_MODULE_INIT} failed with error code {err.value}")
    load(packed_ciface_arg)
    if err.value != 0 or not module.value:
        raise RuntimeError(f"{_GPU_MODULE_LOAD_TO_DEVICE} failed with error code {err.value}")
    return [module.value]


def build_abi_storage(ctypes_seq, presets=None):
    """One zeroed ctypes storage per slot ctype, plus a packed pointer array of their addresses."""
    packed = (ctypes.c_void_p * len(ctypes_seq))()
    storages = []
    for i, ct in enumerate(ctypes_seq):
        try:
            s = ct(0)
        except TypeError:
            s = ct()
        if presets and i in presets:
            s.value = presets[i]
        storages.append(s)
        packed[i] = ctypes.addressof(s)
    return storages, packed


def _dispatch_source(lines):
    return "def dispatch(a):\n" + "".join(f"    {line}\n" for line in lines)


def _build_dispatch_factory(slot_specs, params=()):
    """Generate a straight-line dispatch factory for ``slot_specs``.

    Returns ``factory(packed, storages, func_exe) -> dispatch(args_tuple)``. The
    generated ``dispatch`` unrolls every slot -- no per-slot Python loop or
    tuple-unpack. Per-slot storages and fill fns are globals of a per-dispatch
    namespace rather than closure cells, which CPython copies into the frame on
    every call.

    ``params`` holds ``(name, default)`` for each launcher parameter in
    ``arg_idx`` order. If a runtime parameter has a default, ``dispatch`` checks
    the argument count once and, like a direct call, fills omitted trailing
    parameters from their defaults; otherwise it is the plain slot sequence.
    """
    # Null slots (auto-stream) have no fill: packed[i] stays NULL after alloc.
    filled = [(i, arg_idx, fill) for i, (arg_idx, _, fill) in enumerate(slot_specs) if fill is not None]
    params = tuple(params)
    has_defaults = bool(params) and any(params[arg_idx][1] is not _EMPTY for _, arg_idx, _ in filled)
    fills = {f"f{i}": fill for i, _, fill in filled}
    calls = [f"f{i}(a[{arg_idx}], s{i})" for i, arg_idx, _ in filled]
    # Constexpr / type parameters own no slot: their values are baked into the artifact.
    slotted = {arg_idx for _, arg_idx, _ in filled}

    if has_defaults:
        # Extra arguments stay ignored, as on the plain path.
        lines = [f"if len(a) > {max(slotted)}:", *(f"    {c}" for c in calls), "    return func_exe(packed)"]
        lines.append("return short(a)")
    else:
        lines = [*calls, "return func_exe(packed)"]
    code = compile(_dispatch_source(lines), "<flydsl-dispatch>", "exec")
    short_codes = {}

    def short_code(given):
        """Dispatch code for a call passing only the first ``given`` arguments."""
        cached = short_codes.get(given)
        if cached is None:
            for k, (name, default) in enumerate(params[given:], given):
                if k in slotted and default is _EMPTY:
                    raise TypeError(f"missing a required argument: {name!r}")
            lines = [
                f"f{i}(a[{arg_idx}], s{i})" if arg_idx < given else f"f{i}(d{arg_idx}, s{i})"
                for i, arg_idx, _ in filled
            ]
            lines.append("return func_exe(packed)")
            cached = short_codes[given] = compile(_dispatch_source(lines), "<flydsl-dispatch>", "exec")
        return cached

    def factory(packed, storages, func_exe):
        env = {"packed": packed, "func_exe": func_exe, **fills}
        env.update((f"s{i}", storages[i]) for i, _, _ in filled)
        ns = env
        if has_defaults:
            env.update((f"d{k}", default) for k, (_, default) in enumerate(params) if default is not _EMPTY)
            by_given = {}

            def short(a):
                fn = by_given.get(len(a))
                if fn is None:
                    # A namespace per arity that does not hold ``short`` keeps the
                    # dispatch graph acyclic, so it is freed by reference counting.
                    ns_given = dict(env)
                    exec(short_code(len(a)), ns_given)
                    fn = by_given[len(a)] = ns_given.pop("dispatch")
                return fn(a)

            ns = {**env, "short": short}
        exec(code, ns)
        return ns.pop("dispatch")

    return factory


class CallState:
    """Pre-allocated state for fast kernel dispatch -- the single storage + fill
    dispatch implementation.

    each call then runs only the unrolled per-slot fills and invokes the JIT'd function
    -- no per-slot loop, no ctypes allocation. Thread-local for thread safety.
    """

    __slots__ = ("_func_exe", "_spec", "_tls", "_factory", "_presets", "_predispatch")

    def __init__(self, slot_specs, func_exe, presets=None, predispatch=None, params=()):
        self._func_exe = func_exe
        self._spec = slot_specs  # list of (arg_idx, ctype, fill)
        self._presets = presets or {}
        self._tls = threading.local()
        # params: (name, default) per launcher parameter; lets calls omit defaulted trailing ones.
        self._factory = _build_dispatch_factory(slot_specs, params)
        self._predispatch = predispatch

    def _make_dispatch(self):
        # Allocate one typed storage per slot + the packed pointer array; the null
        # auto-stream slot uses c_void_p -> NULL (its fill is None, never written).
        storages, packed = build_abi_storage([ctype for _arg_idx, ctype, _fill in self._spec], self._presets)
        # The dispatch namespace keeps packed + storages alive
        self._tls.packed = packed
        self._tls.storages = storages
        return self._factory(packed, storages, self._func_exe)

    def __call__(self, args_tuple):
        dispatch = getattr(self._tls, "dispatch", None)
        if dispatch is None:
            dispatch = self._tls.dispatch = self._make_dispatch()
        if self._predispatch is None:
            return dispatch(args_tuple)

        from ..expr import ktrace as _ktrace

        with _ktrace.collection_lock():
            _ktrace.invalidate_records()
            self._predispatch()
            return dispatch(args_tuple)


def _loaded_objects(module: ir.Module, read: Callable) -> dict:
    """``read`` of the object the JIT loads for each ``gpu.binary`` of ``module``, by symbol name."""
    from .._mlir.dialects import gpu

    found = {}

    def visit(op):
        if op.name == "gpu.binary":
            # The JIT loads object 0 (selectObject in FlyLLVMTranslation.cpp).
            objects = ir.ArrayAttr(op.attributes["objects"])
            found[ir.StringAttr(op.attributes["sym_name"]).value] = read(gpu.ObjectAttr(objects[0]))
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    return found


def _kept_assembly(loaded) -> Optional[str]:
    """The assembly text ``fly-emit-gpu-binary`` keeps with an object it assembled, else None.

    The text counts only for the object it was kept with: the pass records the
    object's SHA-256 next to it, and an object replaced since (a patched cache
    entry) no longer matches, so its text is not handed out as the code that runs.
    """
    properties = loaded.properties
    if properties is None or "isa" not in properties or "isa_object_sha256" not in properties:
        return None
    if ir.StringAttr(properties["isa_object_sha256"]).value != hashlib.sha256(loaded.object).hexdigest():
        return None
    return ir.StringAttr(properties["isa"]).value


class CompiledArtifact:
    def __init__(
        self,
        compiled_module: ir.Module,
        func_name: str,
        source_ir: Optional[str] = None,
        post_load_processors: Optional[List[Callable]] = None,
        link_libs: Optional[List[str]] = None,
        uses_explicit_module: bool = False,
    ):
        self._ir_text = str(compiled_module)
        self._entry = func_name
        self._source_ir = source_ir
        self._post_load_processors = post_load_processors or []
        self._link_libs = link_libs or []
        self._uses_explicit_module = uses_explicit_module
        self._module = None
        self._engine = None
        self._jit_module = None
        self._func_exe = None
        self._lock = threading.Lock()
        self._ktrace_names: dict = {}
        self._ktrace_traced: bool = False
        self._ktrace_buffer_config = None
        #: The checked region report of each kernel that has one, by symbol. It
        #: is stored with the artifact: a cache hit checks it, since it compiles nothing.
        self.region_reports = None

    def __getstate__(self):
        # Keep pre-lowering source IR process-local. The compiled MLIR is needed
        # to recreate the ExecutionEngine and compresses well because its GPU
        # binary is represented as escaped text.
        #
        # Serialise post-load processors by fully-qualified name so the pickle
        # stream carries no concrete callables.
        #
        # If any processor cannot be represented as module:qualname
        # (e.g. lambdas, functools.partial, bound methods) we *refuse*
        # to pickle instead of silently dropping it.  Silently dropping
        # would let the disk cache round-trip a kernel that later
        # launches without running its required initialiser, and the
        # first kernel launch on the next process would GPU-fault on
        # uninitialised device-side globals — with a stack that gives
        # no hint about the missing processor.  Raising here means:
        # (a) the failure is visible during cache-write, before any
        # user sees a mysterious fault, and (b) the caller (typically
        # the on-disk cache layer) can fall back to "memory cache
        # only" for this artifact without crashing the run.
        refs: List[str] = []
        unpicklable: List[str] = []
        for p in self._post_load_processors:
            ref = _qualname(p)
            if ref is None:
                unpicklable.append(repr(p))
            else:
                refs.append(ref)
        if unpicklable:
            raise pickle.PicklingError(
                "CompiledArtifact has post-load processors that are not "
                "representable as module:qualname: "
                f"{unpicklable}.  Wrap them in a top-level function in a "
                "regular Python module so the on-disk cache can re-import "
                "them after pickle round-trip (lambdas, partial, and bound "
                "methods are not supported).  If this artifact genuinely "
                "must not be cached to disk, suppress the disk-cache write "
                "path for it."
            )
        return {
            "ir_zlib": zlib.compress(self._ir_text.encode("utf-8")),
            "entry": self._entry,
            "processor_refs": refs,
            "link_libs": self._link_libs,
            "uses_explicit_module": self._uses_explicit_module,
            "ktrace_names": self._ktrace_names,
            "ktrace_traced": self._ktrace_traced,
            "ktrace_buffer_config": self._ktrace_buffer_config,
            "region_reports": self.region_reports,
        }

    def __setstate__(self, state):
        # Accept the uncompressed format written by older FlyDSL versions.
        if "ir_zlib" in state:
            self._ir_text = zlib.decompress(state["ir_zlib"]).decode("utf-8")
        else:
            self._ir_text = state["ir_text"]
        self._entry = state["entry"]
        self._source_ir = state.get("source_ir")
        self._link_libs = state.get("link_libs", [])
        self._uses_explicit_module = state.get("uses_explicit_module", False)
        self._ktrace_names = state.get("ktrace_names", {})
        self._ktrace_traced = state.get("ktrace_traced", False)
        self._ktrace_buffer_config = state.get("ktrace_buffer_config")
        self.region_reports = state.get("region_reports")
        self._post_load_processors = []
        missing: List[str] = []
        for ref in state.get("processor_refs", []):
            fn = _resolve_qualname(ref)
            if fn is None:
                missing.append(ref)
            else:
                self._post_load_processors.append(fn)
        if missing:
            raise pickle.UnpicklingError(
                "CompiledArtifact could not resolve required post-load " f"processors: {missing}"
            )
        self._module = None
        self._engine = None
        self._jit_module = None
        self._func_exe = None
        self._lock = threading.Lock()

    def _ensure_engine(self):
        with self._lock:
            if self._engine is not None:
                return

            # Keep the Context alive on self._ctx: destroying it
            # while ExecutionEngine still holds HSA code objects
            # causes GPU memory access faults.
            from .jit_function import _create_mlir_context

            ctx = _create_mlir_context()
            with ctx:
                module = ir.Module.parse(self._ir_text)
                engine = ExecutionEngine(
                    module,
                    opt_level=3,
                    shared_libs=_resolve_runtime_libs(),
                )
                engine.initialize()

            if self._uses_explicit_module:
                loaded_modules = _load_gpu_modules(engine)

                # Post-condition: if callers registered post-load
                # processors, at least one module load MUST have been
                # observed.  Zero observations means the explicit module
                # loader did not run; fail loud here rather than let
                # kernel launch segfault on uninitialised device globals.
                if self._post_load_processors and not loaded_modules:
                    raise RuntimeError(
                        "post_load_processors registered but no hipModuleLoad "
                        "was observed during ExecutionEngine.initialize(). "
                        "Device-side globals (e.g. mori shmem's "
                        "globalGpuStates) will be uninitialised at kernel "
                        "launch.  Check that the compiled module contains a GPU "
                        "binary and that mgpuModuleLoad is still the ROCm runtime "
                        "loader symbol used by MLIR."
                    )

                jit_module = GpuJitModule(engine, loaded_modules)
                for proc in self._post_load_processors:
                    for mod_handle in loaded_modules:
                        proc(mod_handle)
            else:
                jit_module = None

            self._module = module
            self._engine = engine
            self._jit_module = jit_module
            self._ctx = ctx

    def _get_func_exe(self):
        if self._func_exe is None:
            if self._engine is None:
                self._ensure_engine()
            func_ptr = self._engine.raw_lookup(self._entry)
            self._func_exe = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(func_ptr)
        return self._func_exe

    def dump(self, compiled: bool = True):
        if compiled:
            print("=" * 60)
            print("Compiled MLIR IR:")
            print("=" * 60)
            print(self._ir_text)
        else:
            if self._source_ir is None:
                print("Original IR not available")
            else:
                print("=" * 60)
                print("Original MLIR IR:")
                print("=" * 60)
                print(self._source_ir)

    def binaries(self) -> Dict[str, bytes]:
        """GPU code objects of this artifact, keyed by ``gpu.binary`` symbol name.

        Each value is the raw object the JIT loads for that binary, independent
        of how its format is printed in :attr:`ir`.
        """
        from .jit_function import _create_mlir_context

        with _create_mlir_context():
            return _loaded_objects(ir.Module.parse(self._ir_text), lambda loaded: loaded.object)

    def assembly(self) -> Dict[str, str]:
        """Assembly text of the GPU code objects of this artifact, keyed like :meth:`binaries`.

        Each value is the text the object of that binary was assembled from, kept
        by the compile that produced the object, so it is the code that runs.
        """
        from .jit_function import _create_mlir_context

        with _create_mlir_context():
            texts = _loaded_objects(ir.Module.parse(self._ir_text), _kept_assembly)
        missing = sorted(name for name, text in texts.items() if text is None)
        if missing:
            raise RuntimeError(
                f"no assembly text is kept for gpu.binary {', '.join('@' + name for name in missing)}: "
                "its object was not assembled and linked in process, or was replaced after. "
                "fix: use a FlyDSL build that links the LLD libraries, or disassemble binaries()."
            )
        return texts

    def max_blocks_per_cu(self) -> int:
        from .jit_function import _create_mlir_context

        def constant(value):
            if value is None:
                return 0
            if getattr(value.owner, "name", None) != "llvm.mlir.constant":
                raise ValueError("max_blocks_per_cu() needs constant block and smem sizes")
            return ir.IntegerAttr(value.owner.attributes["value"]).value

        launches = set()

        def visit(op):
            if op.name == "gpu.launch_func":
                launch = op.opview
                block = constant(launch.blockSizeX) * constant(launch.blockSizeY) * constant(launch.blockSizeZ)
                launches.add((*ir.SymbolRefAttr(launch.kernel).value, block, constant(launch.dynamicSharedMemorySize)))
            return ir.WalkResult.ADVANCE

        with _create_mlir_context():
            ir.Module.parse(self._ir_text).operation.walk(visit)
        if len(launches) != 1:
            raise ValueError(f"max_blocks_per_cu() needs exactly one kernel launch, found {len(launches)}")
        module_name, kernel_name, block, smem = launches.pop()
        lib = ctypes.CDLL(_resolve_runtime_libs()[0])
        blocks = lib.mgpuModuleOccupancyMaxActiveBlocks(self.binaries()[module_name], kernel_name.encode(), block, smem)
        if blocks <= 0:
            raise RuntimeError("max_blocks_per_cu(): HIP occupancy query failed")
        return blocks

    @property
    def ir(self) -> str:
        return self._ir_text

    @property
    def source_ir(self) -> Optional[str]:
        return self._source_ir
