# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

from __future__ import annotations

from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Sequence, Tuple

if TYPE_CHECKING:
    from .ktrace import KtraceBackend


@dataclass(frozen=True)
class GPUTarget:
    """Immutable description of a GPU compilation target.

    Modeled after Triton's GPUTarget — carries just enough info for the
    compile pipeline and cache-key logic.
    """

    backend: str  # e.g. "rocm"
    arch: str  # e.g. "gfx942", "gfx950"
    warp_size: int  # Target wave size (gfx9 CDNA: 64; gfx10/11/12, including CDNA5: 32)


@dataclass(frozen=True)
class AOTRuntimeConfig:
    """Deployment contract between the generic exporter and a backend.

    The archive implements FlyDSL's target-neutral AOT module ABI. It is
    embedded into every exported object. ``runtime_libraries`` names the
    libraries needed at link time, not their eventual ELF SONAMEs; the linker
    selects those when building the deployed executable or shared library.
    ``linker_flags`` does not include installation-specific search paths.
    """

    archive_basename: str
    runtime_libraries: Tuple[str, ...]
    linker_flags: Tuple[str, ...]


class BaseBackend(metaclass=ABCMeta):
    """Abstract compile-backend interface.

    Each backend provides:
    * target detection and arch defaults,
    * MLIR pass-pipeline fragments for lowering Fly IR to device binary,
    * gpu.module target attributes,
    * native-library patterns for toolchain fingerprinting (cache key),
    * runtime artifacts for JIT and AOT export.
    """

    def __init__(self, target: GPUTarget) -> None:
        assert self.supports_target(target), f"{type(self).__name__} does not support target {target}"
        self.target = target

    # -- target helpers --------------------------------------------------

    @staticmethod
    @abstractmethod
    def supports_target(target: GPUTarget) -> bool:
        """Return True if this backend can compile for *target*."""
        ...

    @staticmethod
    @abstractmethod
    def detect_target() -> GPUTarget:
        """Auto-detect the current device and return a GPUTarget."""
        ...

    @classmethod
    def make_target(cls, arch: str) -> GPUTarget:
        """Build a GPUTarget for an explicit *arch* string.

        Defaults to ``detect_target()`` then overrides the arch.
        Subclasses should override to compute correct ``warp_size`` etc.
        """
        base = cls.detect_target()
        return GPUTarget(backend=base.backend, arch=arch, warp_size=base.warp_size)

    @classmethod
    def llvm_address_space(cls, address_space) -> int:
        """Map a semantic pointer address space to this backend's LLVM number."""
        raise NotImplementedError(f"{cls.__name__} does not expose !fly.ptr as !llvm.ptr")

    # -- compile pipeline ------------------------------------------------

    @abstractmethod
    def pipeline_fragments(self, *, compile_hints: dict) -> List[str]:
        """Ordered list of MLIR PassManager.parse fragments.

        ``compile_hints`` carries per-kernel knobs such as ``waves_per_eu``
        (from ``CompilationContext.get_compile_hints()``).
        """
        ...

    def lower_compile_hints(self, module, *, compile_hints: dict) -> None:
        """Optionally materialize backend-specific hints before the pipeline."""
        return None

    def required_llvm_options(self, module=None, *, compile_hints: dict) -> dict:
        """LLVM ``cl::opt`` values the hints, or what ``module`` declares, depend on; set around the compile.

        Unlike ``llvm_options``, an LLVM that does not register one of these
        fails the compile: without it the hint would silently not apply.
        """
        return {}

    def check_llvm_options(self, llvm_options: dict) -> None:
        """Raise ``ValueError`` for an option the compile hint ``llvm_options`` may not name."""
        return None

    #: LLVM option that takes the path prefix of the region reports; None without region support.
    region_report_llvm_option = None

    def region_kernels(self, module, *, compile_hints: dict) -> dict:
        """Kernels of ``module`` whose code generation must be confirmed by a region report."""
        return {}

    def register_plan_tags(self, comp_ctx) -> dict:
        """Names of the register-group tags declared while ``comp_ctx`` was traced, for region reports."""
        return {}

    @classmethod
    def ktrace_backend(cls) -> KtraceBackend:
        raise NotImplementedError(f"ktrace is not supported by {cls.__name__}")

    def external_binary_pipeline_fragments(self, *, compile_hints: dict) -> Tuple[List[str], str]:
        """Split the pipeline for external device binary code generation.

        Returns ``(pre_binary_fragments, binary_fragment)``.  The former runs
        in the bundled MLIR runtime; the latter is run by the external LLVM
        toolchain to produce device code object bytes.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support external LLVM codegen")

    @abstractmethod
    def gpu_module_targets(self, *, compile_hints: dict, link_libs: Sequence[str] = ()) -> List[str]:
        """Target attributes attached to the ``gpu.module`` when it is created.

        They are the only place the target and its compile options are recorded:
        passes read the target from the module, and the pipeline attaches none.
        ``link_libs`` are external bitcode files to link into the device module.
        """
        ...

    # -- cache / fingerprint ---------------------------------------------

    def hash(self) -> str:
        """Return a string uniquely identifying this backend + target.

        Used as part of the JIT cache key (analogous to Triton's
        ``BaseBackend.hash()``).  Subclasses may override to include
        toolchain version info (e.g. ptxas version).
        """
        return f"{self.target}"

    def toolkit_fingerprint(self) -> str:
        """Identify external toolchain files that code generation reads (e.g. device libraries).

        Namespaces JIT disk cache entries only; memory-only caching never computes it.
        """
        return ""

    @abstractmethod
    def jit_runtime_lib_basenames(self) -> List[str]:
        """Basenames of shared libraries passed to ``ExecutionEngine``.

        A backend may define this as a classmethod, so resolving its runtime
        libraries detects no GPU target.
        """
        ...

    @classmethod
    def aot_runtime_config(cls) -> AOTRuntimeConfig:
        """Backend runtime contract for self-contained AOT host objects."""
        raise NotImplementedError(f"{cls.__name__} does not support AOT export")

    @classmethod
    def aot_object_index(cls, arch: str) -> int:
        """Index of the compiled object selected for ``arch``.

        Backends that emit a fat ``gpu.binary`` can override this method to
        map the requested architecture to their target-list ordering.
        """
        return 0
