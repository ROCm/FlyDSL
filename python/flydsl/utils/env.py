# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Generic, Optional, TypeVar

T = TypeVar("T")


class EnvOption(Generic[T]):
    """Descriptor that reads a typed value from an environment variable.

    Subclass and override ``parse_value`` for custom types.  When accessed
    as an instance attribute of an ``EnvManager`` subclass, the descriptor
    reads ``os.environ[env_var]``, parses it, and returns the result (or
    the default if the variable is unset).
    """

    def __init__(
        self,
        default: T,
        env_var: Optional[str] = None,
        description: str = "",
        validator: Optional[Callable[[T], bool]] = None,
    ):
        self.default = default
        self.env_var = env_var
        self.description = description
        self.validator = validator
        self.name: Optional[str] = None

    def __set_name__(self, owner: type, name: str):
        self.name = name

    def parse_value(self, raw: str) -> T:
        raise NotImplementedError

    def invalid_text(self, value: T) -> str:
        return f"Invalid value for environment variable {self.env_var}: {value!r}"

    def __get__(self, obj: Optional[object], objtype: Optional[type] = None) -> T:
        if obj is None:
            return self  # type: ignore

        if self.env_var is None:
            raise RuntimeError(
                f"EnvOption '{self.name or '<unknown>'}' has no env_var set. "
                "EnvOption must be used as a class attribute in an EnvManager subclass."
            )

        raw = os.environ.get(self.env_var)
        if raw is None:
            return self.default

        try:
            value = self.parse_value(raw)
        except (ValueError, TypeError) as e:
            raise ValueError(f"Failed to parse environment variable {self.env_var}={raw!r}: {e}") from e

        if self.validator is not None and not self.validator(value):
            raise ValueError(self.invalid_text(value))

        return value


class OptBool(EnvOption[bool]):
    """Boolean environment option (truthy: ``1``, ``true``, ``yes``, ``on``)."""

    def __init__(
        self,
        default: bool = False,
        env_var: Optional[str] = None,
        description: str = "",
    ):
        super().__init__(default, env_var, description)

    def parse_value(self, raw: str) -> bool:
        return raw.lower() in ("1", "true", "yes", "on")


class OptInt(EnvOption[int]):
    """Integer environment option with optional min/max validation."""

    def __init__(
        self,
        default: int = 0,
        env_var: Optional[str] = None,
        description: str = "",
        min_value: Optional[int] = None,
        max_value: Optional[int] = None,
    ):
        validator = None
        if min_value is not None or max_value is not None:

            def validator(v: int) -> bool:
                if min_value is not None and v < min_value:
                    return False
                if max_value is not None and v > max_value:
                    return False
                return True

        super().__init__(default, env_var, description, validator)
        self.min_value = min_value
        self.max_value = max_value

    def parse_value(self, raw: str) -> int:
        return int(raw)


class OptStr(EnvOption[str]):
    """String environment option with optional ``choices`` validation."""

    def __init__(
        self,
        default: str = "",
        env_var: Optional[str] = None,
        description: str = "",
        choices: Optional[list[str]] = None,
    ):
        validator = None
        if choices is not None:

            def validator(v: str) -> bool:
                return v in choices

        super().__init__(default, env_var, description, validator)
        self.choices = choices

    def parse_value(self, raw: str) -> str:
        return raw

    def invalid_text(self, value: str) -> str:
        if not self.choices:
            return super().invalid_text(value)
        named = [repr(choice) for choice in self.choices if choice]
        allowed = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " or " + named[-1]
        unset = ", or is unset" if "" in self.choices else ""
        return (
            f"Invalid value for environment variable {self.env_var}: {value!r}; it takes {allowed}{unset}. "
            "fix: set one of them" + (", or unset it" if unset else "")
        )


E = TypeVar("E", int, str)


class OptList(EnvOption[list[E]]):
    """List environment option parsed from a separated string (default: comma)."""

    def __init__(
        self,
        default: Optional[list[E]] = None,
        env_var: Optional[str] = None,
        description: str = "",
        separator: str = ",",
        element_type: type = str,
    ):
        super().__init__(default or [], env_var, description)
        self.separator = separator
        self.element_type = element_type

    def parse_value(self, raw: str) -> list[E]:
        if not raw:
            return []
        items = [s.strip() for s in raw.split(self.separator)]
        if self.element_type is int:
            return [int(s) for s in items]
        return items


class EnvManagerMeta(type):
    def __new__(mcs, name: str, bases: tuple, namespace: dict, **kwargs):
        parent_prefix = None
        env_bases = [b for b in bases if hasattr(b, "env_prefix")]
        if len(env_bases) > 1:
            raise TypeError(f"EnvManager subclass '{name}' can only inherit from one EnvManager parent")

        parent_prefix = env_bases[0].env_prefix if env_bases else None

        if "env_prefix" in namespace:
            child_prefix = namespace["env_prefix"]
            if parent_prefix:
                namespace["env_prefix"] = f"{parent_prefix}_{child_prefix}"
        elif parent_prefix:
            namespace["env_prefix"] = parent_prefix

        cls = super().__new__(mcs, name, bases, namespace)

        options: Dict[str, EnvOption] = {}
        for key, value in namespace.items():
            if isinstance(value, EnvOption):
                if value.env_var is None:
                    upper_key = re.sub(r"([a-z])([A-Z])", r"\1_\2", key).upper()
                    value.env_var = f"{cls.env_prefix}_{upper_key}"
                options[key] = value

        cls.options = options
        return cls


class EnvManager(metaclass=EnvManagerMeta):
    """Base class for environment-variable-driven configuration.

    Subclasses declare ``EnvOption`` descriptors as class attributes.
    The metaclass auto-generates ``env_var`` names from the prefix
    and attribute name if not explicitly provided.
    """

    env_prefix: str = "FLYDSL"
    options: Dict[str, EnvOption]

    def to_dict(self) -> Dict[str, Any]:
        return {name: getattr(self, name) for name in self.options}

    @classmethod
    def help(cls) -> str:
        lines = [f"{cls.__name__} Options:", ""]
        for name, opt in cls.options.items():
            desc = opt.description or "No description"
            lines.append(f"  {name}:")
            lines.append(f"    Environment: {opt.env_var}")
            lines.append(f"    Default: {opt.default!r}")
            lines.append(f"    Description: {desc}")
            lines.append("")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.help()


class AutotuneEnvManager(EnvManager):
    """Autotuning options (``FLYDSL_AUTOTUNE_*`` environment variables)."""

    env_prefix = "AUTOTUNE"

    config_dir = OptStr("", description="Directory for offline config artifacts; empty disables artifacts")


class CompileEnvManager(EnvManager):
    """Compile-time options (``FLYDSL_COMPILE_*`` environment variables)."""

    env_prefix = "COMPILE"

    opt_level = OptInt(2, min_value=0, max_value=3, description="Optimization level")
    compile_only = OptBool(
        False,
        env_var="COMPILE_ONLY",
        description="Only compile without execution, useful for verifying compilation without a GPU",
    )
    backend = OptStr("rocm", description="GPU compile backend id (e.g. rocm)")
    llvm_dir = OptStr("", description="External LLVM/MLIR install prefix for final code generation")
    rocm_path = OptStr(
        "",
        description=(
            "ROCm toolkit root supplying AMDGCN device bitcode (<root>/amdgcn/bitcode). "
            "Overrides the bitcode bundled with FlyDSL and the ROCM_PATH/ROCM_ROOT/ROCM_HOME variables"
        ),
    )


class DebugEnvManager(EnvManager):
    """Debug and diagnostics options (``FLYDSL_DEBUG_*`` / ``FLYDSL_DUMP_*``)."""

    env_prefix = "DEBUG"

    dump_asm = OptBool(False, description="Dump only the final ISA to file (FLYDSL_DUMP_IR without the IR stages)")
    dump_ir = OptBool(False, env_var="FLYDSL_DUMP_IR", description="Dump IR to file")
    dump_dir = OptStr(
        str(Path.home() / ".flydsl" / "debug"), env_var="FLYDSL_DUMP_DIR", description="Directory for dumping IR"
    )

    ast_diff = OptBool(False, description="Print AST diff during rewrite")

    # Logging options
    log_level = OptStr("WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR"], description="Logging level")
    log_to_file = OptStr("", description="Log file path, empty to disable file logging")
    log_to_console = OptBool(False, description="Enable console logging")

    # MLIR pass manager options
    print_origin_ir = OptBool(False, description="Print origin IR")
    print_after_all = OptBool(False, description="Print IR after each MLIR pass")
    enable_debug_info = OptBool(False, description="Generate debug info in compiled code")
    enable_verifier = OptBool(True, description="Verify IR module")

    show_stacktrace = OptBool(
        False,
        env_var="FLYDSL_DEBUG_SHOW_STACKTRACE",
        description=(
            "Show the full raw Python traceback (DSL-internal frames + the chained "
            "MLIRError) for compile errors, instead of the filtered Python-native view"
        ),
    )

    max_loc_depth = OptInt(
        5,
        min_value=1,
        description=(
            "Max number of user frames recorded in a source-location call-site "
            "chain (innermost op -> kernel); overflow drops the middle frames"
        ),
    )


class RegionEnvManager(EnvManager):
    """Region report and lock options (``FLYDSL_REGION_*`` environment variables)."""

    env_prefix = "REGION"

    lock = OptStr(
        "",
        choices=["", "update", "compare"],
        description="'update' rewrites the region lock files instead of checking them; 'compare' only checks "
        "them and writes none: a missing file or section is an error",
    )
    report = OptStr("", description="Directory that keeps the region report of every compile; empty keeps none")
    mode = OptStr(
        "",
        description="Overrides region modes without editing the kernel: 'manual' sets the kernel default, "
        "'*=auto,mma=manual' the default and single regions by name",
    )


class RuntimeEnvManager(EnvManager):
    """Runtime options (``FLYDSL_RUNTIME_*`` environment variables)."""

    env_prefix = "RUNTIME"

    kind = OptStr(
        "rocm",
        description="Device runtime kind (must match FLYDSL_COMPILE_BACKEND; e.g. rocm for HIP)",
    )
    cache_dir = OptStr(str(Path.home() / ".flydsl" / "cache"), description="Directory for caching compiled kernels")
    enable_cache = OptBool(True, description="Enable kernel caching")
    run_only = OptBool(
        False,
        description=("Skip JIT compilation; only load AOT cache. " "Raise RuntimeError on cache miss."),
    )


class KtraceEnvManager(EnvManager):

    env_prefix = "KTRACE"

    enable = OptBool(False, description="Emit in-kernel wave tracing instrumentation (gfx942/gfx950)")
    buffer_bytes = OptInt(
        64 << 20,
        min_value=1 << 12,
        max_value=1 << 31,
        description="Device trace buffer size in bytes; a run that needs more is rejected, not truncated",
    )
    blocks = OptStr(
        "",
        description="Restrict recording to 'x,y,z' or 'xcc:N'; empty records every workgroup",
    )
    dump_dir = OptStr("", description="Directory for trace output; empty writes to the working directory")


autotune = AutotuneEnvManager()
compile = CompileEnvManager()
debug = DebugEnvManager()
ktrace = KtraceEnvManager()
region = RegionEnvManager()
runtime = RuntimeEnvManager()

__all__ = [
    "autotune",
    "compile",
    "debug",
    "ktrace",
    "region",
    "runtime",
]
