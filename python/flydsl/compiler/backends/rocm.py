# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

import hashlib
import os
import re
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import List, Sequence, Tuple

from ...runtime.device import get_rocm_arch, get_warp_size
from ...utils import env
from .base import AOTRuntimeConfig, BaseBackend, GPUTarget

#: FlyDSL wrapper around ``gpu-module-to-binary`` that links the HSA code object
#: with the in-process LLD library instead of spawning ``ld.lld`` from the ROCm
#: toolkit path.  See ``lib/Conversion/FlyToROCDL/FlyEmitGPUBinary.cpp``.
FLY_GPU_BINARY_PASS = "fly-emit-gpu-binary"

#: ROCm toolkit root bundled with the package; holds ``amdgcn/bitcode/*.bc``
#: copied in at build time.  Lives under ``_mlir`` because that subtree is the
#: packaged build output.  Absent when CMake could not locate a ROCm install.
#: Never contains ``llvm/bin/ld.lld``, so it is only safe for in-process linking.
BUNDLED_ROCM_PATH = Path(__file__).parents[2] / "_mlir" / "_rocm"

#: Device libraries ``appendStandardLibs()`` can pull out of a toolkit path.
_DEVICE_BITCODE_FILES = ("ocml.bc", "ockl.bc", "hip.bc", "opencl.bc")

#: Function attribute carrying a kernel's default region mode, and the LLVM
#: switch without which LLVM ignores it.  Both come from the LLVM extension
#: ``thirdparty/llvm-extensions/fly-region-modes.patch``.
REGION_MODE_ATTR = "amdgpu-fly-region-mode"
REGION_MODES_LLVM_SWITCH = "amdgpu-fly-region-modes"
#: Function attribute of a kernel that has region markers: "manual" when one of
#: its regions is manual-mode code, else "auto".
REGIONS_ATTR = "amdgpu-fly-regions"
#: The switches of the LLVM extensions that a compile sets from what the kernel holds, and the way a kernel asks
#: for each; ``RocmBackend.check_llvm_options`` refuses them, and every other ``amdgpu-fly-`` name, in the
#: compile hint ``llvm_options``.
FLY_LLVM_PREFIX = "amdgpu-fly-"
_CHECKED = 'FlyDSL sets it for a kernel with a region or the compile hint region_mode="manual"'
_FLY_SWITCH_CURES = dict.fromkeys(
    (REGION_MODES_LLVM_SWITCH, "amdgpu-fly-region-report"),
    _CHECKED,
)
_FLY_SWITCH_OTHER = "no compile hint sets it; it is a switch for testing the compiler"


def _mlir_capi_lib_name() -> str:
    return "FlyPythonCAPI.dll" if os.name == "nt" else "libFlyPythonCAPI.so"


@lru_cache(maxsize=1)
def load_capi_library():
    """ctypes handle to the FlyPythonCAPI library the Python bindings link against.

    Wheels ship only the versioned ``libFlyPythonCAPI.so.<ver>`` (setup.py drops
    the unversioned copy), so either spelling is accepted.
    """
    import ctypes

    libs_dir = BUNDLED_ROCM_PATH.parent / "_mlir_libs"
    name = _mlir_capi_lib_name()
    for path in (libs_dir / name, *sorted(libs_dir.glob(f"{name}.*"))):
        if path.is_file():
            return ctypes.CDLL(str(path))
    raise OSError(f"{name} not found in {libs_dir}")


@lru_cache(maxsize=1)
def _has_inprocess_lld() -> bool:
    """Query the C library for in-process LLD support (``FLYDSL_HAS_LLD_LIBRARY``)."""
    try:
        import ctypes

        lib = load_capi_library()
        lib.flydsl_has_inprocess_lld.restype = ctypes.c_bool
        return lib.flydsl_has_inprocess_lld()
    except Exception as exc:
        # Not silent: falling back means every link spawns the toolkit ld.lld.
        warnings.warn(f"cannot query in-process LLD support ({exc}); GPU binaries link with the ROCm ld.lld")
        return False


#: ``True`` when FlyDSL was built with in-process LLD (``FLYDSL_HAS_LLD_LIBRARY``).
#: When False, ``toolkit=`` must not point at the bundled directory (which has
#: no ``llvm/bin/ld.lld``), because upstream would use it for the lld lookup.
HAS_INPROCESS_LLD = _has_inprocess_lld()


def _lld_basename() -> str:
    return "ld.lld.exe" if os.name == "nt" else "ld.lld"


def _has_device_bitcode(root: Path) -> bool:
    return (root / "amdgcn" / "bitcode" / "ocml.bc").is_file()


def _has_toolkit_lld(root: Path) -> bool:
    """True when *root* has the ``ld.lld`` layout upstream ``gpu-module-to-binary`` expects."""
    return (root / "llvm" / "bin" / _lld_basename()).is_file()


def _validate_toolkit_option_path(path: str) -> str:
    """Reject characters that cannot appear inside a quoted MLIR pass option value."""
    # Quoted ``toolkit="..."`` tolerates whitespace; commas/braces/quotes still break
    # the pipeline parser, and we refuse embedded quotes that would end the value.
    bad = sorted({ch for ch in path if ch in ",{}\"'"})
    if bad:
        raise ValueError(
            f"ROCm toolkit path {path!r} contains unsupported character(s) {bad!r} and cannot be "
            "passed to an MLIR pass option. Point FLYDSL_COMPILE_ROCM_PATH at a path without "
            "commas, braces, or quotes."
        )
    return path


def _stage_lib_llvm_as_canonical(llvm: Path) -> Path:
    """Stage TheRock ``lib/llvm`` into the ``llvm/bin`` + ``amdgcn/bitcode`` layout ROCDL expects.

    Raises ``OSError`` (including ``PermissionError``) when ``~/.flydsl`` is not writable.
    """
    import shutil

    key = hashlib.sha256(os.path.normcase(os.path.abspath(llvm)).encode()).hexdigest()[:16]
    dest = Path.home() / ".flydsl" / "rocm-toolkit" / key
    lld = _lld_basename()
    pairs = [(llvm / "bin" / lld, dest / "llvm" / "bin" / lld)]
    bitcode_dir = llvm / "amdgcn" / "bitcode"
    if bitcode_dir.is_dir():
        pairs.extend((src, dest / "amdgcn" / "bitcode" / src.name) for src in sorted(bitcode_dir.glob("*.bc")))
    for src, dst in pairs:
        if not src.is_file():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            st = src.stat()
            have = dst.stat()
            if (have.st_size, have.st_mtime_ns) == (st.st_size, st.st_mtime_ns):
                continue
        except FileNotFoundError:
            pass
        tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
        try:
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
    return dest


def _normalize_toolkit_root(root: Path, *, require_lld: bool) -> Path | None:
    """Map an install prefix to a toolkit root ROCDL can consume, or None.

    Accepts the canonical ``<root>/{amdgcn/bitcode, llvm/bin/ld.lld}`` layout and
    TheRock's ``<root>/lib/llvm/{amdgcn/bitcode, bin/ld.lld}`` layout.  When
    in-process LLD is used only bitcode matters, so ``lib/llvm`` can be returned
    directly; when upstream must spawn ``ld.lld``, TheRock trees are staged into
    the canonical layout under ``~/.flydsl/rocm-toolkit/``.  A read-only home
    directory skips staging and returns None so later candidates can still win.
    """
    root = root.expanduser()
    if _has_device_bitcode(root) and (not require_lld or _has_toolkit_lld(root)):
        return root

    for llvm in (root / "lib" / "llvm", root):
        if not _has_device_bitcode(llvm):
            continue
        if not require_lld:
            # appendStandardLibs only reads <toolkit>/amdgcn/bitcode.
            return llvm
        if _has_toolkit_lld(llvm):
            return llvm
        if (llvm / "bin" / _lld_basename()).is_file():
            try:
                return _stage_lib_llvm_as_canonical(llvm)
            except OSError:
                continue
    return None


def _mlir_baked_rocm_path() -> Path | None:
    """ROCm root baked into the MLIR/ROCDL build, if the bindings expose one."""
    try:
        from ..._mlir._mlir_libs import _mlirDialectsFlyROCDL

        path = _mlirDialectsFlyROCDL.rocm_path()
    except Exception:
        return None
    return Path(path) if path else None


def _windows_therock_toolkit_root() -> Path | None:
    """TheRock / HIP SDK root staged into the layout ROCDL expects, or None."""
    if os.name != "nt":
        return None
    try:
        from ...runtime.device_runtime.rocm import _rocm_toolkit_root

        return _rocm_toolkit_root()
    except Exception:
        return None


@lru_cache(maxsize=2)
def rocm_toolkit_path(*, for_external: bool = False) -> str:
    """Resolve the ROCm root that supplies AMDGCN device bitcode (and maybe ``ld.lld``).

    With in-process LLD, both the embedded ``fly-emit-gpu-binary`` path and the
    external ``FLYDSL_COMPILE_LLVM_DIR`` path only need bitcode: external stops
    at ``format=isa`` and FlyDSL finishes the link in process. The bundled tree
    is preferred so a container that installs ROCm somewhere unexpected still
    compiles kernels that call ``__ocml_*``.

    Without in-process LLD, both paths fall back to upstream
    ``gpu-module-to-binary{format=fatbin}`` and therefore need ``llvm/bin/ld.lld``;
    the bitcode-only bundle is skipped.

    ``for_external`` is retained for call-site clarity; with the current link
    split it does not change toolkit requirements.

    Install prefixes may use either the canonical ROCDL layout or TheRock's
    ``lib/llvm`` layout; both are accepted.  On Windows, a TheRock / HIP SDK
    install is also staged through ``_rocm_toolkit_root()``.  When no env or
    bundled root works, fall back to MLIR's baked-in ROCm path and ``/opt/rocm``
    so the JIT cache fingerprint is not stuck at ``none``.

    Returns an empty string when nothing is found, which leaves the upstream
    ``ROCM_PATH`` lookup in place rather than forcing a bad path on it.
    """
    _ = for_external  # public keyword; requirements no longer diverge (see docstring).
    require_lld = not HAS_INPROCESS_LLD

    candidates: List[Tuple[str, Path]] = []
    override = env.compile.rocm_path
    if override:
        candidates.append(("FLYDSL_COMPILE_ROCM_PATH", Path(override)))

    if not require_lld:
        candidates.append(("bundled with flydsl", BUNDLED_ROCM_PATH))

    for var in ("ROCM_PATH", "ROCM_ROOT", "ROCM_HOME"):
        value = os.environ.get(var)
        if value:
            candidates.append((var, Path(value)))

    therock = _windows_therock_toolkit_root()
    if therock is not None:
        candidates.append(("Windows TheRock/HIP SDK", therock))

    mlir_rocm = _mlir_baked_rocm_path()
    if mlir_rocm is not None:
        candidates.append(("MLIR baked-in ROCM_PATH", mlir_rocm))
    candidates.append(("/opt/rocm", Path("/opt/rocm")))

    for label, root in candidates:
        normalized = _normalize_toolkit_root(root, require_lld=require_lld)
        if normalized is None:
            if label == "FLYDSL_COMPILE_ROCM_PATH":
                warnings.warn(
                    f"FLYDSL_COMPILE_ROCM_PATH={str(root)!r} is ignored "
                    "(missing amdgcn/bitcode/ocml.bc or llvm/bin/ld.lld); "
                    "falling back to bundled bitcode or ROCM_PATH/ROCM_ROOT/ROCM_HOME.",
                    stacklevel=2,
                )
            continue
        return _validate_toolkit_option_path(str(normalized))
    return ""


@lru_cache(maxsize=4)
def _device_bitcode_fingerprint(toolkit: str) -> str:
    """Digest the device bitcode reachable from *toolkit*.

    Only the four libraries ``appendStandardLibs()`` may pull in are hashed:
    linked-in ocml/ockl changes the ISA; ld.lld itself does not.
    """
    if not toolkit:
        return "none"
    bitcode_dir = Path(toolkit) / "amdgcn" / "bitcode"
    digest = hashlib.sha256()
    for name in _DEVICE_BITCODE_FILES:
        digest.update(name.encode())
        path = bitcode_dir / name
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def amdgpu_triple(arch: str) -> str:
    """Target triple carrying the GPU as its subarch, e.g. gfx950 -> ``amdgpu9.50-amd-amdhsa``.

    LLVM's AMDGPU attributor identifies the GPU only from the triple's subarch, and
    codegen without one is deprecated. The subarch is the arch digits split before the
    last two characters (gfx942 -> 9.42, gfx90a -> 9.0a, gfx1250 -> 12.50); the
    ``-strict`` variant appends ``s`` (gfx1250-strict -> 12.50s).
    """
    match = re.fullmatch(r"gfx(\d+)([0-9a-z]{2})(-strict)?", arch)
    if match is None:
        raise ValueError(f"Cannot derive an AMDGPU target triple from arch {arch!r}")
    major, minor, strict = match.groups()
    return f"amdgpu{major}.{minor}{'s' if strict else ''}-amd-amdhsa"


def _ktrace_tracing_enabled(compile_hints: dict) -> bool:
    if "ktrace" in compile_hints:
        return bool(compile_hints["ktrace"])
    return bool(env.ktrace.enable)


class RocmBackend(BaseBackend):
    """ROCm / AMDGPU compile backend (HIP runtime, ROCDL lowering)."""

    @staticmethod
    def supports_target(target: GPUTarget) -> bool:
        return target.backend == "rocm"

    @classmethod
    def ktrace_backend(cls):
        from ._rocm_ktrace import ROCM_KTRACE_BACKEND

        return ROCM_KTRACE_BACKEND

    @staticmethod
    def detect_target() -> GPUTarget:
        arch = get_rocm_arch()
        if not arch:
            raise RuntimeError("No ROCm GPU architecture detected; set FLYDSL_GPU_ARCH (e.g. gfx1201)")
        return GPUTarget(backend="rocm", arch=arch, warp_size=get_warp_size(arch))

    @classmethod
    def make_target(cls, arch: str) -> GPUTarget:
        return GPUTarget(backend="rocm", arch=arch, warp_size=get_warp_size(arch))

    @classmethod
    def llvm_address_space(cls, address_space) -> int:
        """Map an address space to its AMDGPU LLVM representation."""
        from ..._mlir.dialects.fly import AddressSpace

        mapping = {
            AddressSpace.Generic: 0,
            AddressSpace.Global: 1,
            AddressSpace.Shared: 3,
            AddressSpace.Register: 5,
        }
        try:
            return mapping[address_space]
        except KeyError:
            raise ValueError(f"ROCm address space {address_space} does not lower to a bare LLVM pointer") from None

    # -- compile pipeline ------------------------------------------------

    def _pipeline_parts(self, *, compile_hints: dict, external: bool = False) -> Tuple[List[str], str]:
        # MLIR Chipset::parse only accepts bare gfxNNNN. The gpu.module target keeps
        # the full arch (e.g. gfx1250-strict) so LLVM codegen sees it.
        chipset = self.target.arch.split("-", 1)[0]

        # ROCDL never reads gpu-module-to-binary's opts=, so nothing may be
        # routed through it.
        bin_cli_opts = []

        ktrace_fragments = []
        if _ktrace_tracing_enabled(compile_hints):
            ktrace_fragments = ["convert-fly-ktrace-to-rocdl"]

        resource_check_fragments = []
        if compile_hints.get("check_resource_limits"):
            resource_check_fragments = ["gpu.module(fly-check-resource-limits)"]

        pre_binary_fragments = [
            "fly-canonicalize",
            "fly-rocdl-expand-ops",
            "fly-layout-lowering",
            "fly-int-swizzle-simplify",
            "canonicalize",
            *resource_check_fragments,
            "fly-convert-atom-call-to-ssa-form",
            "fly-promote-regmem-to-vectorssa",
            *ktrace_fragments,
            "convert-fly-to-rocdl",
            "canonicalize",
            f"gpu.module(convert-scf-to-cf,cse,"
            f"convert-rocdl-math-ops,"
            f"convert-gpu-to-rocdl{{chipset={chipset} index-bitwidth=0 runtime=HIP use-bare-ptr-memref-call-conv=true}},"
            f"fly-rocdl-cluster-attr)",
        ]
        binary_prep_fragments = [
            # gpu.module bodies already went through convert-scf-to-cf above; only host functions remain.
            "func.func(convert-scf-to-cf)",
            # gpu-to-llvm applies every loaded dialect's ConvertToLLVM patterns.
            "convert-vector-to-llvm",
            "gpu-to-llvm{use-bare-pointers-for-host=true use-bare-pointers-for-kernels=true}",
            "reconcile-unrealized-casts",
            *(
                ["ensure-debug-info-scope-on-llvm-func{emission-kind=LineTablesOnly}"]
                if env.debug.enable_debug_info
                else []
            ),
        ]
        opts = f'opts="{" ".join(bin_cli_opts)}"'
        toolkit = rocm_toolkit_path(for_external=external)
        if toolkit:
            opts = f'toolkit="{toolkit}" {opts}'
        if not external:
            binary_fragment = f"{FLY_GPU_BINARY_PASS}{{{opts}}}"
        elif HAS_INPROCESS_LLD:
            # ROCDL's format=bin/fatbin always spawn ld.lld. Stop at isa so the
            # external tree only does codegen; fly-emit-gpu-binary then
            # assemble+links in process (see run_external_binary_codegen).
            binary_fragment = f"gpu-module-to-binary{{format=isa {opts}}}"
        else:
            binary_fragment = f"gpu-module-to-binary{{format=fatbin {opts}}}"
        return [*pre_binary_fragments, *binary_prep_fragments], binary_fragment

    def pipeline_fragments(self, *, compile_hints: dict) -> List[str]:
        pre_binary_fragments, binary_fragment = self._pipeline_parts(compile_hints=compile_hints)
        return [*pre_binary_fragments, binary_fragment]

    def external_binary_pipeline_fragments(self, *, compile_hints: dict) -> Tuple[List[str], str]:
        return self._pipeline_parts(compile_hints=compile_hints, external=True)

    def hash(self) -> str:
        """Fold the device bitcode into the JIT cache key.

        Linked-in ocml/ockl changes the generated code but no FlyDSL shared
        library, so the native-library hashes alone would not invalidate a
        stale cache after a rebuild against a different ROCm.
        """
        toolkit = rocm_toolkit_path()
        return f"{self.target}:{toolkit}:{_device_bitcode_fingerprint(toolkit)}"

    def lower_compile_hints(self, module, *, compile_hints: dict) -> None:
        """Materialize a scalar waves-per-EU override on kernel entries.

        ``region_mode="manual"`` marks every kernel entry with
        ``amdgpu-fly-region-mode=manual``: the instruction order written in the
        kernel is then the emitted order within each basic block.  The default,
        ``"auto"``, adds nothing.  ``"*=auto,mma=manual"`` sets the default and
        single regions by name, as ``FLYDSL_REGION_MODE`` does; ``"*=auto"``
        also sets regions written ``mode="manual"`` (:mod:`flydsl.expr.region`).
        """
        if compile_hints.get("maxnreg") is not None:
            raise ValueError(
                "maxnreg is not supported. It only ever reached LLVM through "
                "gpu-module-to-binary opts=, which ROCDL never reads, so it has "
                "been silently inert. The underlying amdgpu-num-vgpr attribute is "
                "deprecated in LLVM ('use amdgpu-waves-per-eu instead') and is "
                "silently doubled on gfx90a/gfx942/gfx950, where it is a combined "
                "VGPR+AGPR budget rather than a VGPR cap. Use waves_per_eu to "
                "target occupancy; see the `llvm` skill to verify it applied."
            )

        waves_per_eu = compile_hints.get("waves_per_eu")
        wpe_str = None if waves_per_eu is None else _normalize_waves_per_eu(waves_per_eu)
        manual_order = kernel_region_mode(compile_hints) == "manual"

        with module.context:
            from ..._mlir import ir as _ir
            from ...expr.region import kernel_regions

            for func_op in _iter_gpu_kernel_funcs(module):
                if wpe_str is not None:
                    func_op.attributes["rocdl.waves_per_eu"] = _ir.StringAttr.get(wpe_str)
                if manual_order:
                    _add_passthrough_default(func_op, REGION_MODE_ATTR, "manual")
                regions = kernel_regions(func_op)
                if regions:
                    # Tells LLVM to look for region markers, and whether one of them is manual-mode code.
                    manual = any(entry["mode"] != "auto" for entry in regions)
                    _add_passthrough_default(func_op, REGIONS_ATTR, "manual" if manual else "auto")

    #: LLVM option that takes the path prefix of the region reports.
    region_report_llvm_option = "amdgpu-fly-region-report"

    def region_kernels(self, module, *, compile_hints: dict) -> dict:
        """Kernels LLVM must write a region report for: ``{symbol: {"mode", "regions", "waves_per_eu"}}``.

        A kernel is in it when its default mode is ``"manual"`` or it declares
        a region. ``waves_per_eu`` is the lower bound of its
        ``rocdl.waves_per_eu``, 0 when it has none: the hint and a kernel's own
        attribute both end there.
        """
        from ..._mlir import ir as _ir
        from ...expr.region import kernel_regions

        mode = kernel_region_mode(compile_hints)
        kernels = {}
        with module.context:
            for func_op in _iter_gpu_kernel_funcs(module):
                regions = kernel_regions(func_op)
                if mode != "manual" and not regions:
                    continue
                kernels[_ir.StringAttr(func_op.attributes["sym_name"]).value] = {
                    "mode": mode,
                    "regions": regions,
                    "waves_per_eu": _min_waves_per_eu(func_op),
                }
        return kernels

    def region_accesses(self, module) -> dict:
        """The loads and stores written in each kernel, per region: ``{symbol: {region id: {kind: count}}}``.

        For the module right behind ``convert-fly-to-rocdl``: every memory
        access is an ``llvm.load`` or an ``llvm.store`` there and control flow
        is still structured, so a region is the ops between its two markers.
        Region 0 is the code outside every region. A kind is
        ``load.as<address space>`` or ``store.as<n>``, the name the code
        generator's report uses; stack variables are left out. The passes
        behind this point merge two identical loads and delete a load nothing
        reads before the code generator sees either, so its report cannot name
        them: ``region_report.check_written`` compares these counts with it.
        """
        from ..._mlir import ir as _ir

        counts = {}
        with module.context:
            for func_op in _iter_gpu_kernel_funcs(module):
                per_region: dict = {}
                _count_accesses(func_op.regions, [], per_region)
                counts[_ir.StringAttr(func_op.attributes["sym_name"]).value] = per_region
        return counts

    def region_atom_ops(self, module) -> dict:
        """``fx.copy`` / ``fx.gemm`` ops and atom calls of each kernel: ``{symbol: [(region id, "fx.copy" |
        "fx.gemm", location, is atom call), ...]}``.

        Counted in the traced module and behind the pass that expands a copy or
        a gemm into its atom calls: an expansion of one written op into several
        calls is what the region cannot place.
        """
        return _kernel_ops(module, _pick_atom_op)

    def region_lds_loads(self, module) -> dict:
        """The loads into LDS of each kernel that the compiler waits for.

        ``{symbol: {"loads": [(region id, location, cause), ...]}}`` for the module right behind
        ``convert-fly-to-rocdl``, where control flow is still structured; ``lds_variables`` is added from
        :meth:`region_lds_variables`. ``cause`` is ``None`` when LLVM can tell which LDS the load writes: the
        author gave it alias scopes, or its LDS address is an offset of an LDS variable, whose scope LLVM
        gives it. Otherwise it says why it has none: ``"integer"`` (an address made from an integer); a
        read that has a scope does not wait for such a load (``region_report.check_lds_loads``). Not
        listed: a load the compiler never waits for (an asynchronous one).
        """
        found = {}
        for symbol, func_op, lds in _kernel_funcs(module):
            loads: list = []
            _collect_ops(func_op.regions, [], lambda op, name: _pick_lds_load(op, name, lds), loads)
            if loads:
                found[symbol] = {"loads": loads}
        return found

    def region_lds_variables(self, module) -> dict:
        """``{symbol: n}``: how many LDS variables each kernel uses in the module handed to LLVM.

        Counted there and not behind ``convert-fly-to-rocdl``: a variable whose address is taken but never
        used (a field of a shared struct the kernel does not touch) is deleted before LLVM gives the LDS
        variables their scopes, and with one variable left LLVM gives none.
        """
        return {symbol: _lds_variables_used(func_op, lds) for symbol, func_op, lds in _kernel_funcs(module)}

    def required_llvm_options(self, module=None, *, compile_hints: dict) -> dict:
        """Region modes need their LLVM switch: without it LLVM ignores the attribute and the markers.

        Under it a region may hold branches, loops and other regions, and the
        checker follows each written load and store to the instruction selected
        for it.
        """
        options = {}
        if kernel_region_mode(compile_hints) == "manual" or (
            module is not None and self.region_kernels(module, compile_hints=compile_hints)
        ):
            options[REGION_MODES_LLVM_SWITCH] = True
        return options

    def check_llvm_options(self, llvm_options: dict) -> None:
        """Refuse the ``amdgpu-fly-`` names in the compile hint ``llvm_options`` with a ``ValueError``.

        They are the switches of FlyDSL's LLVM extensions. Set by hand they
        hold for the whole module, apart from the region report,
        and the guards and test switches among them turn off what the checks of
        a region rely on. The ones a kernel needs are set from what it holds
        (``required_llvm_options``).
        """
        names = sorted(name for name in llvm_options if str(name).startswith(FLY_LLVM_PREFIX))
        if not names:
            return
        quoted = ", ".join(f'"{name}"' for name in names)
        if len(names) == 1:
            head = f"{quoted} is a switch of FlyDSL's own LLVM extensions and is not taken from llvm_options"
            cure = f"drop it; {_FLY_SWITCH_CURES.get(names[0], _FLY_SWITCH_OTHER)}"
        else:
            head = f"{quoted} are switches of FlyDSL's own LLVM extensions and are not taken from llvm_options"
            cures = "; ".join(f'"{name}": {_FLY_SWITCH_CURES.get(name, _FLY_SWITCH_OTHER)}' for name in names)
            cure = f"drop them; {cures}"
        raise ValueError(f"compile hint llvm_options: {head}. fix: {cure}")

    def gpu_module_targets(self, *, compile_hints: dict, link_libs: Sequence[str] = ()) -> List[str]:
        # The one #rocdl.target, carrying every compile option
        from ..._mlir import ir

        flags = [
            flag
            for flag, enabled in (
                ("no_wave64", get_warp_size(self.target.arch) != 64),
                ("fast", compile_hints.get("fast_fp_math")),
                ("unsafe_math", compile_hints.get("unsafe_fp_math")),
            )
            if enabled
        ]
        params = f'O = 2, triple = "{amdgpu_triple(self.target.arch)}", chip = "{self.target.arch}", abi = "600"'
        if flags:
            params += f", flags = {{{', '.join(flags)}}}"
        if link_libs:
            params += f", link = {ir.ArrayAttr.get([ir.StringAttr.get(os.fspath(lib)) for lib in link_libs])}"
        return [f"#rocdl.target<{params}>"]

    # -- cache / fingerprint ---------------------------------------------

    def toolkit_fingerprint(self) -> str:
        # Same resolver as the embedded pipeline / backend.hash(), so disk and
        # in-memory cache keys track the bitcode that was actually linked.
        # External codegen is keyed separately via FLYDSL_COMPILE_LLVM_DIR.
        toolkit = rocm_toolkit_path()
        return f"rocm-bitcode:{_device_bitcode_fingerprint(toolkit)}"

    @classmethod
    def jit_runtime_lib_basenames(cls) -> List[str]:
        if os.name == "nt":
            return ["fly_jit_runtime.dll", "mlir_c_runner_utils.dll"]
        return [
            "libfly_jit_runtime.so",
            "libmlir_c_runner_utils.so",
        ]

    @classmethod
    def aot_runtime_config(cls) -> AOTRuntimeConfig:
        if sys.platform == "win32":
            # The runtime ships as LLVM-dialect IR (fly_rocm_aot_runtime.mlir, not an
            # archive); compiler/_aot.py merges it into each export.
            return AOTRuntimeConfig(
                archive_basename="fly_rocm_aot_runtime.mlir",
                runtime_libraries=("amdhip64.lib",),
                linker_flags=("amdhip64.lib",),
            )
        return AOTRuntimeConfig(
            archive_basename="libfly_rocm_aot_runtime.a",
            runtime_libraries=("libamdhip64.so",),
            linker_flags=("-lamdhip64", "-pthread", "-ldl"),
        )


def kernel_region_mode(compile_hints: dict) -> str:
    """A kernel's default mode, ``"auto"`` when unset: the ``region_mode`` hint and its override.

    ``"auto"`` leaves instruction order and registers to the compiler.
    ``"manual"`` keeps the written instruction order within each basic block.
    The override is ``FLYDSL_REGION_MODE`` (:mod:`flydsl.expr.region`).
    """
    from ...expr.region import kernel_mode

    return kernel_mode(compile_hints)


def _normalize_waves_per_eu(waves_per_eu) -> "str | None":
    """Validate and normalize ``waves_per_eu`` to a ``"min,max"`` string.

    Accepted forms:
      int            – single minimum value, e.g. ``2`` → ``"2"``
      (int, int)     – explicit (min, max), e.g. ``(1, 1)`` → ``"1,1"``
      str            – pre-formatted, e.g. ``"1,1"`` passed through as-is

    Returns *None* when the effective value is zero (no-op).
    """
    if isinstance(waves_per_eu, bool):
        raise TypeError(f"waves_per_eu must be an int, tuple(int, int), or str, got {waves_per_eu!r}")

    if isinstance(waves_per_eu, int):
        if waves_per_eu < 0:
            raise ValueError(f"waves_per_eu must be >= 0, got {waves_per_eu}")
        return None if waves_per_eu == 0 else str(waves_per_eu)

    if isinstance(waves_per_eu, (tuple, list)):
        if len(waves_per_eu) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) for v in waves_per_eu):
            raise TypeError(f"waves_per_eu tuple must be (int, int), got {waves_per_eu!r}")
        lo, hi = waves_per_eu
        if lo < 0 or hi < 0:
            raise ValueError(f"waves_per_eu values must be >= 0, got {waves_per_eu!r}")
        if lo > hi:
            raise ValueError(f"waves_per_eu min ({lo}) must be <= max ({hi})")
        return f"{lo},{hi}"

    if isinstance(waves_per_eu, str):
        # Parse and validate the same way as a tuple so that "2,1" and "abc"
        # are caught here instead of failing deep inside LLVM codegen.
        parts = waves_per_eu.split(",")
        if len(parts) not in (1, 2):
            raise ValueError(f'waves_per_eu string must be "min" or "min,max", got {waves_per_eu!r}')
        try:
            vals = [int(p) for p in parts]
        except ValueError:
            raise ValueError(f"waves_per_eu string must contain integers, got {waves_per_eu!r}") from None
        if any(v < 0 for v in vals):
            raise ValueError(f"waves_per_eu values must be >= 0, got {waves_per_eu!r}")
        if len(vals) == 2 and vals[0] > vals[1]:
            raise ValueError(f"waves_per_eu min ({vals[0]}) must be <= max ({vals[1]})")
        return None if vals == [0] else ",".join(str(v) for v in vals)

    raise TypeError(f"waves_per_eu must be an int, tuple(int, int), or str, got {type(waves_per_eu).__name__}")


#: Which operand of a memory access op is its pointer.
_ACCESS_POINTER = {"llvm.load": 0, "llvm.store": 1}
#: Address space of stack variables: not an access the author wrote.
_PRIVATE_ADDRESS_SPACE = 5


def _count_accesses(regions, open_regions: list, counts: dict) -> None:
    """Add the loads and stores of ``regions`` to ``counts[innermost open region id][kind]``, in program order."""
    for region in regions:
        for block in region.blocks:
            for op in block.operations:
                name = op.operation.name
                if name == "rocdl.fly.region.begin":
                    open_regions.append(int(op.attributes["id"].value))
                elif name == "rocdl.fly.region.end":
                    open_regions.pop()
                elif name in _ACCESS_POINTER:
                    pointer = str(op.operands[_ACCESS_POINTER[name]].type)
                    space = int(pointer[pointer.index("<") + 1 : -1]) if "<" in pointer else 0
                    if space != _PRIVATE_ADDRESS_SPACE:
                        kinds = counts.setdefault(open_regions[-1] if open_regions else 0, {})
                        kind = f"{name[len('llvm.'):]}.as{space}"
                        kinds[kind] = kinds.get(kind, 0) + 1
                _count_accesses(op.regions, open_regions, counts)


def _kernel_ops(module, pick) -> dict:
    """``{symbol: [(innermost open region id, *pick(op)), ...]}`` of the ops of each kernel that ``pick`` takes."""
    from ..._mlir import ir as _ir

    found = {}
    with module.context:
        for top in module.body.operations:
            if top.operation.name != "gpu.module":
                continue
            for func_op in top.regions[0].blocks[0].operations:
                if func_op.operation.name not in ("gpu.func", "llvm.func") or "sym_name" not in func_op.attributes:
                    continue
                ops: list = []
                _collect_ops(func_op.regions, [], pick, ops)
                if ops:
                    found[_ir.StringAttr(func_op.attributes["sym_name"]).value] = ops
    return found


def _collect_ops(regions, open_regions: list, pick, found: list) -> None:
    for region in regions:
        for block in region.blocks:
            for op in block.operations:
                name = op.operation.name
                if name == "rocdl.fly.region.begin":
                    open_regions.append(int(op.attributes["id"].value))
                elif name == "rocdl.fly.region.end":
                    # Unstructured control flow can list an end before its begin: the id is not read there.
                    if open_regions:
                        open_regions.pop()
                else:
                    picked = pick(op, name)
                    if picked is not None:
                        found.append((open_regions[-1] if open_regions else 0, *picked))
                _collect_ops(op.regions, open_regions, pick, found)


_ATOM_OPS = {
    "fly.copy": ("fx.copy", False),
    "fly.gemm": ("fx.gemm", False),
    "fly.copy_atom_call": ("fx.copy", True),
    "fly.copy_atom_call_ssa": ("fx.copy", True),
    "fly.mma_atom_call": ("fx.gemm", True),
    "fly.mma_atom_call_ssa": ("fx.gemm", True),
}


def _pick_atom_op(op, name):
    kind = _ATOM_OPS.get(name)
    return None if kind is None else (kind[0], str(op.location), kind[1])


#: Loads into LDS the compiler waits for, by the operand that is their LDS address. The asynchronous ones
#: (``*.async.*``) are waited for by the author's ``wait_asyncmark``, never by the compiler.
_LDS_LOAD_ADDRESS = {"rocdl.raw.ptr.buffer.load.lds": 1, "rocdl.global.load.lds": 1, "rocdl.load.to.lds": 1}
#: Ops through which a pointer stays an offset of the LDS variable it starts at.
_POINTER_OFFSET_OPS = ("llvm.getelementptr", "llvm.bitcast", "llvm.addrspacecast")


def _lds_globals(gpu_module) -> set:
    """Names of the LDS variables (``llvm.mlir.global`` of address space 3) of a ``gpu.module``."""
    from ..._mlir import ir as _ir

    names = set()
    for op in gpu_module.regions[0].blocks[0].operations:
        if op.operation.name == "llvm.mlir.global" and "addr_space" in op.attributes:
            if _ir.IntegerAttr(op.attributes["addr_space"]).value == 3:
                names.add(_ir.StringAttr(op.attributes["sym_name"]).value)
    return names


def _kernel_funcs(module):
    """``(symbol, function, names of the LDS variables of its module)`` of each kernel of the module."""
    from ..._mlir import ir as _ir

    with module.context:
        for top in module.body.operations:
            if top.operation.name != "gpu.module":
                continue
            lds = _lds_globals(top)
            for func_op in top.regions[0].blocks[0].operations:
                kernel = any(key in func_op.attributes for key in ("kernel", "gpu.kernel", "rocdl.kernel"))
                if func_op.operation.name in ("gpu.func", "llvm.func") and kernel:
                    yield _ir.StringAttr(func_op.attributes["sym_name"]).value, func_op, lds


def _lds_variables_used(func_op, lds: set) -> int:
    """How many LDS variables the function takes the address of."""
    from ..._mlir import ir as _ir

    used = set()

    def visit(op):
        if op.name == "llvm.mlir.addressof":
            name = _ir.FlatSymbolRefAttr(op.attributes["global_name"]).value
            if name in lds:
                used.add(name)
        return _ir.WalkResult.ADVANCE

    func_op.operation.walk(visit, _ir.WalkOrder.PRE_ORDER)
    return len(used)


def _is_variable_offset(value, lds: set) -> bool:
    """Whether a pointer is an LDS variable or an offset of one (not an address made from an integer)."""
    from ..._mlir import ir as _ir

    while True:
        owner = value.owner
        if isinstance(owner, _ir.Block):
            return False
        name = owner.operation.name
        if name == "llvm.mlir.addressof":
            return _ir.FlatSymbolRefAttr(owner.attributes["global_name"]).value in lds
        if name == "llvm.inttoptr":
            # LLVM folds inttoptr(ptrtoint(p)) with nothing between back to p, which keeps p's scope.
            source = owner.operands[0].owner
            if isinstance(source, _ir.Block) or source.operation.name != "llvm.ptrtoint":
                return False
            value = source.operands[0]
            continue
        if name not in _POINTER_OFFSET_OPS:
            return False
        value = owner.operands[0]


def _pick_lds_load(op, name, lds: set):
    if name in _LDS_LOAD_ADDRESS:
        address = op.operands[_LDS_LOAD_ADDRESS[name]]
        if "alias_scopes" in op.attributes or _is_variable_offset(address, lds):
            return str(op.location), None
        return str(op.location), "integer"
    return None


def _iter_gpu_kernel_funcs(module):
    """Yield entry ``gpu.func`` ops, excluding device helpers."""
    for top in module.body.operations:
        if top.operation.name != "gpu.module":
            continue
        for op in top.regions[0].blocks[0].operations:
            if op.operation.name == "gpu.func" and ("kernel" in op.attributes or "gpu.kernel" in op.attributes):
                yield op


def _min_waves_per_eu(func_op) -> int:
    """Lower bound of a kernel's ``rocdl.waves_per_eu`` (int or ``"min[,max]"``); 0 if unset."""
    from ..._mlir import ir

    if "rocdl.waves_per_eu" not in func_op.attributes:
        return 0
    attr = func_op.attributes["rocdl.waves_per_eu"]
    try:
        return ir.IntegerAttr(attr).value
    except (TypeError, ValueError):
        return int(ir.StringAttr(attr).value.split(",")[0])


def _add_passthrough_default(func_op, key: str, value: str) -> None:
    """Append ``[key, value]`` to ``llvm.passthrough`` unless the kernel already sets ``key``.

    convert-gpu-to-rocdl drops an unprefixed ``passthrough`` attribute, so only
    ``llvm.passthrough`` reaches LLVM.
    """
    from ..._mlir import ir

    def _entry_key(entry):
        try:
            return ir.StringAttr(entry).value
        except (TypeError, ValueError):
            return ir.StringAttr(ir.ArrayAttr(entry)[0]).value

    name = "llvm.passthrough"
    existing = list(ir.ArrayAttr(func_op.attributes[name])) if name in func_op.attributes else []
    if any(_entry_key(entry) == key for entry in existing):
        return
    new_entry = ir.ArrayAttr.get([ir.StringAttr.get(key), ir.StringAttr.get(value)])
    func_op.attributes[name] = ir.ArrayAttr.get([*existing, new_entry])


def _set_passthrough(func_op, key: str, value: str) -> None:
    """Replace one LLVM passthrough key while preserving unrelated entries."""
    from ..._mlir import ir

    def _entry_key(entry):
        try:
            pair = ir.ArrayAttr(entry)
            return ir.StringAttr(pair[0]).value if len(pair) else None
        except (TypeError, ValueError):
            return None

    new_entry = ir.ArrayAttr.get([ir.StringAttr.get(key), ir.StringAttr.get(value)])
    existing = func_op.attributes["passthrough"] if "passthrough" in func_op.attributes else None
    kept = [entry for entry in existing if _entry_key(entry) != key] if existing is not None else []
    func_op.attributes["passthrough"] = ir.ArrayAttr.get([*kept, new_entry])
