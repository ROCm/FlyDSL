# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Typed instruction specifications and their common call path.

An :class:`Instruction` declares its DSL arguments, immediates and result once. The normal and
forced implementations consume a :class:`Call` with logical operand names and Python immediates.
Each implementation handles its own ABI. Both paths share argument binding, register tensor reads,
scheduling, result conversion and optional ``out`` writes.

:class:`MatrixInstruction` requires its exact compute types. :class:`MmaInstruction` and
:class:`CopyInstruction` also expose the thread and value layouts of their FlyROCDL atoms.
"""

from __future__ import annotations

import inspect
import re
import struct
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from types import MappingProxyType

from ....._mlir import ir
from ....._mlir.dialects import _rocdl_ops_gen as _ods_gen
from ....._mlir.dialects import arith, llvm, vector
from ....._mlir.dialects.fly_rocdl import TargetAddressSpace
from ....meta import dsl_loc_tracing
from ....numeric import BFloat16, Boolean, Float, Int32, Numeric
from ....primitive import AddressSpace, MemRefType, size
from ....typing import Pointer, Tensor, Vector, VectorAlias, as_ir_value
from ....utils.arith import constant, unwrap
from ...utils import _buffer_address
from . import _sched
from ._operands import FLOAT_MODIFIERS, Literal, SourceModifier

REQUIRED = inspect.Parameter.empty

_OPS = {
    cls.OPERATION_NAME: cls
    for cls in vars(_ods_gen).values()
    if isinstance(cls, type) and issubclass(cls, ir.OpView) and hasattr(cls, "OPERATION_NAME")
}


def bit_width(ty: ir.Type) -> int | None:
    if isinstance(ty, ir.VectorType):
        elem = bit_width(ty.element_type)
        return None if elem is None else elem * ty.shape[0]
    if isinstance(ty, (ir.IntegerType, ir.FloatType)):
        return ty.width
    return None


def _bitcast(value, ty):
    if value.type == ty:
        return value
    # LLVM cannot translate narrow floats such as FP8, even inside a vector.
    if not isinstance(value.type, ir.VectorType):
        if not isinstance(ty, ir.VectorType):
            return arith.bitcast(ty, value)
        value = vector.from_elements(ir.VectorType.get([1], value.type), [value])
    if isinstance(ty, ir.VectorType):
        return vector.bitcast(ty, value)
    packed = vector.bitcast(ir.VectorType.get([1], ty), value)
    return vector.extract(packed, static_position=[0], dynamic_position=[])


ValueType = type[Numeric] | type[Vector]


class Ptr(Enum):
    """Element-independent LLVM address spaces used by the memory instructions."""

    GLOBAL = 1
    LDS = 3
    CONSTANT = 4
    BUFFER = 8

    @property
    def ir_type(self):
        return ir.Type.parse(f"!llvm.ptr<{self.value}>")

    @property
    def width(self):
        return {Ptr.GLOBAL: 64, Ptr.LDS: 32, Ptr.CONSTANT: 64, Ptr.BUFFER: 128}[self]

    @property
    def tensor_space(self):
        if self is Ptr.GLOBAL:
            return AddressSpace.Global
        if self is Ptr.LDS:
            return AddressSpace.Shared
        if self is Ptr.BUFFER:
            return TargetAddressSpace.BufferDesc
        return None

    def check_tensor(self, tensor, what):
        space = tensor.address_space if isinstance(tensor.type, MemRefType) else None
        if space == AddressSpace.Register:
            if isinstance(tensor.type.element_type, ir.IntegerType) and bit_width(_tensor_type(tensor)) == self.width:
                return
        expected = self.tensor_space
        if expected is not None and space == expected:
            return
        memory = f", a tensor with address space {expected}," if expected is not None else ""
        raise TypeError(
            f"{what}: expected {self.ir_type}{memory} or a {self.width}-bit integer register tensor, got {tensor.type}"
        )


def spec_text(spec):
    """Describe a type outside an MLIR context."""
    if isinstance(spec, Ptr):
        return f"``!llvm.ptr<{spec.value}>`` ({spec.name.lower()})"
    return f"``{spec.__name__}``"


def _alternatives(spec):
    return spec if isinstance(spec, tuple) else (spec,)


@dataclass(frozen=True, slots=True)
class Arg:
    """Logical register or pointer. A dependent operand takes the type of an earlier argument."""

    name: str
    type: ValueType | tuple[ValueType, ...] | Ptr | None = None
    default: object = REQUIRED
    like: str | None = None
    native_modifiers: tuple[type[SourceModifier], ...] = ()

    @property
    def modifiers(self):
        """Accepted with either selection policy. Only ``native_modifiers`` can use instruction fields."""
        if isinstance(self.type, type) and issubclass(self.type, Float):
            return FLOAT_MODIFIERS
        return self.native_modifiers

    def text(self):
        if self.like is not None:
            return f"type of {self.like}"
        return " | ".join(map(spec_text, _alternatives(self.type)))


@dataclass(frozen=True, slots=True)
class Imm:
    """An immediate with an optional register form. Fixed values are omitted from the signature."""

    name: str
    kind: type[Numeric] | str = Int32
    default: object = REQUIRED
    values: range | tuple[int, ...] | None = None
    fixed: int | Callable | None = None
    force_only: bool = False
    flags: tuple[str, ...] = ()
    register: str | None = None

    def __post_init__(self):
        if self.force_only and (self.default is REQUIRED or self.fixed is not None):
            raise ValueError(f"{self.name}: force-only controls must be optional keyword arguments")
        if self.kind is Boolean and self.values is None:
            object.__setattr__(self, "values", range(2))

    def enum_cases(self):
        cases = ENUMS[self.kind][2]
        return {name: cases[name] for name in self.flags} if self.flags else cases

    def text(self):
        immediate = self._immediate_text()
        return f"{immediate} or a register of type {self.kind.__name__}" if self.register else immediate

    def _immediate_text(self):
        if self.kind in ENUMS:
            prefix = "flags " if ENUMS[self.kind][1] else ""
            return prefix + ", ".join(f"{name}={value}" for name, value in self.enum_cases().items())
        if isinstance(self.values, range) and self.values.step == 1:
            if len(self.values) == 1:
                return f"only {self.values.start}"
            return f"{self.values.start}..{self.values.stop - 1}"
        if self.values is not None:
            return f"one of {sorted(self.values)}"
        return spec_text(self.kind)


@dataclass(frozen=True, slots=True)
class Dtype:
    """A result that accepts a keyword-only dtype to reinterpret its bits at the same width."""

    native: ValueType


def _camel(name):
    head, *rest = name.split("_")
    return head + "".join(p[:1].upper() + p[1:] for p in rest)


# ---------------------------------------------------------------------------------------------------------------------
# Attributes

# kind: (attribute mnemonic, is bit enum, cases). Values from mlir/Dialect/LLVMIR/ROCDLEnums.td.
ENUMS = {
    "perm_b": (
        "mfma_perm_b",
        False,
        {
            "none": 0,
            "bcast_first_32": 1,
            "bcast_second_32": 2,
            "rotate_16_right": 3,
            "bcast_first_16": 4,
            "bcast_second_16": 5,
            "bcast_third_16": 6,
            "bcast_fourth_16": 7,
        },
    ),
    "neg_mod": ("mfma_neg_modifier", True, {"neg_a": 1, "neg_b": 2, "neg_c": 4}),
    "matrix_format": (
        "matrix_format",
        False,
        {"fp8_e4m3": 0, "fp8_e5m2": 1, "fp6_e2m3": 2, "fp6_e3m2": 3, "fp4_e2m1": 4},
    ),
    # Cache policy of a gfx942/gfx950 memory access (sc0 = GLC, nt = SLC, sc1 = SCC bits of the raw encoding).
    "cpol_gfx942": ("gfx942_cache_policy", True, {"sc0": 0x1, "nt": 0x2, "swz": 0x8, "sc1": 0x10}),
}


def _static(value, what):
    """Extract an immediate without creating IR."""
    if isinstance(value, Numeric):
        if not value.is_static():
            raise TypeError(f"{what} must be a compile-time constant, got a run-time value")
        value = value.value
    if isinstance(value, ir.BoolAttr):
        value = value.value
    elif isinstance(value, ir.IntegerAttr):
        # MLIR sign-extends an i1 true to -1 when read through IntegerAttr.
        value = bool(value.value) if isinstance(value.type, ir.IntegerType) and value.type.width == 1 else value.value
    if isinstance(value, IntEnum):
        value = int(value)
    if not isinstance(value, (bool, int, str)):
        raise TypeError(f"{what} must be a Python int/bool, got {type(value).__name__}")
    return value


def _enum_value(spec, value, what):
    mnemonic, is_bits, _ = ENUMS[spec.kind]
    cases = spec.enum_cases()
    if isinstance(value, str):
        names = [n.strip() for n in value.split("|")]
        if not is_bits and len(names) != 1:
            raise ValueError(f"{what}: {mnemonic} takes a single value, got {value!r}")
        bits = 0
        for name in names:
            if is_bits and name == "none":
                continue
            if name not in cases:
                raise ValueError(f"{what}: unknown {mnemonic} value {name!r}, expected {sorted(cases)}")
            bits |= cases[name]
        return bits
    if is_bits:
        if value & ~sum(cases.values()):
            raise ValueError(f"{what}: {value:#x} has bits outside {mnemonic} ({sorted(cases)})")
    elif value not in cases.values():
        raise ValueError(f"{what}: {value} is not a {mnemonic} value, expected one of {sorted(cases.values())}")
    return int(value)


def _enum_attr(kind, value):
    mnemonic, is_bits, cases = ENUMS[kind]
    names = [name for name, v in cases.items() if (v & value if is_bits else v == value)]
    return ir.Attribute.parse(f"#rocdl.{mnemonic}<{'|'.join(names) or 'none'}>")


def _immediate(spec: Imm, value, what):
    if value is None and spec.default is None:
        return None
    # ROCDL enum attributes have no typed Python accessor on this MLIR pin.
    if spec.kind in ENUMS and type(value) is ir.Attribute:
        value = str(value).removeprefix(f"#rocdl.{ENUMS[spec.kind][0]}<").removesuffix(">")
    value = _static(value, what)
    if spec.kind in ENUMS:
        return _enum_value(spec, value, what)
    if isinstance(value, str):
        raise TypeError(f"{what} must be an integer, got {value!r}")
    if spec.values is not None and value not in spec.values:
        raise ValueError(f"{what} must be {spec.text()}, got {value}")
    return bool(value) if spec.kind is Boolean else int(value)


def _dsl_type(ty):
    if isinstance(ty, ir.VectorType):
        return VectorAlias(Numeric.from_ir_type(ty.element_type), ty.shape[0])
    return Numeric.from_ir_type(ty)


def _require_register_tensor(tensor: Tensor, what: str):
    if not isinstance(tensor.type, MemRefType) or tensor.address_space != AddressSpace.Register:
        raise TypeError(f"{what} must be a register tensor, got {tensor.type}")


def _literal_word(value, ty, what):
    """Preserve the bits of typed scalars. Python numbers use the declared operand type."""
    if isinstance(value, Numeric):
        if value.width != ty.width:
            raise TypeError(f"{what}: Literal expects a {ty.width}-bit scalar, got {type(value).__name__}")
        ty, value = type(value), value.value
    if issubclass(ty, Float):
        rounded = ir.FloatAttr.get(ty.ir_type, float(value)).value
        # BF16 uses the upper half of the rounded FP32 representation.
        fmt = "f" if ty is BFloat16 else {16: "e", 32: "f", 64: "d"}[ty.width]
        word = int.from_bytes(struct.pack(">" + fmt, rounded)[: ty.width // 8], "big")
    elif ty.width == 64:
        word = int(value)
    else:
        word = int(value) & ((1 << ty.width) - 1)
    if not 0 <= word <= 0xFFFFFFFF:
        raise ValueError(f"{what}: Literal requires a value representable by one 32-bit literal word")
    return word


def _operand(raw, spec, what, *, exact):
    """Return a logical DSL value and the caller's type before any same-width reinterpretation."""
    if isinstance(raw, Tensor):
        if not isinstance(spec, Ptr):
            raw = raw.load() if isinstance(_tensor_type(raw), ir.VectorType) else raw[0]
        elif raw.address_space == AddressSpace.Register:
            address = _bitcast(as_ir_value(raw.load()), ir.IntegerType.get_signless(spec.width))
            return llvm.inttoptr(spec.ir_type, address), None
        else:
            raw = raw.iter
    if isinstance(raw, Pointer):
        if spec is Ptr.BUFFER:
            return raw, None
        raw = raw.llvm_ptr
    elif isinstance(raw, (bool, int, float)):
        if not isinstance(spec, type) or not issubclass(spec, Numeric):
            raise TypeError(f"{what}: cannot infer the type of Python literal {raw!r}; pass a DSL value")
        raw = constant(raw, type=spec.ir_type)

    value = unwrap(as_ir_value(raw))
    if not isinstance(value, ir.Value):
        raise TypeError(f"{what}: expected a DSL value or ir.Value, got {type(value).__name__}")
    if isinstance(spec, Ptr) and value.type == spec.ir_type:
        return value, None
    given = None
    if isinstance(raw, Numeric):
        given = type(raw)
    elif isinstance(raw, Vector):
        given = VectorAlias(raw.dtype, raw.shape)

    choices = _alternatives(spec)
    for ty in choices:
        if ty.ir_type == value.type:
            if exact and given is not None:
                logical = VectorAlias(raw.dtype, raw.numel) if isinstance(raw, Vector) else given
                if logical is not ty:
                    raise TypeError(f"{what}: expected {ty.__name__}, got {given.__name__}")
            return ty(value), given or ty
    width = bit_width(value.type)
    if not exact and width is not None:
        same = [ty for ty in choices if bit_width(ty.ir_type) == width]
        if len(same) == 1:
            ty = same[0]
            return ty(_bitcast(value, ty.ir_type)), given or _dsl_type(value.type)
    expected = " | ".join(str(ty.ir_type) for ty in choices)
    raise TypeError(f"{what}: expected {expected}, got {value.type}")


def _dtype_type(dtype, what):
    if isinstance(dtype, ir.Type):
        return dtype, _dsl_type(dtype)
    ty = getattr(dtype, "ir_type", None)
    if not isinstance(ty, ir.Type):
        raise TypeError(f"{what}: dtype must be a DSL type such as fx.Float16 or fx.Float16x8")
    return ty, dtype


@dataclass(frozen=True, slots=True)
class MachineOperand:
    """MIR operand with encoding positions listed least significant bit first.

    ``field`` identifies the ISA operand independently of its LLVM spelling in ``name``.
    On an optional output, return_if names the keyword that enables its DSL result.
    """

    name: str
    kind: str
    dtype: ValueType | Ptr
    regclass: str | None
    bits: tuple[int, ...]
    abi_type: ValueType | Ptr
    insert_bits: tuple[tuple[str, int, int], ...] = ()
    modifier_for: str | None = None
    return_if: str | None = None
    isa_field: str | None = None

    @property
    def field(self) -> str:
        return self.isa_field or self.name

    @property
    def immediate(self):
        return self.regclass is None


@dataclass(frozen=True, slots=True)
class MachineForm:
    """A bound MIR opcode, including its hardware encoding when it has one."""

    mir: str
    encoding: str | None
    targets: tuple[str, ...]
    predicates: tuple[str, ...]
    uses: tuple[str, ...]
    constraints: str
    native_intrinsic: str | None = None
    defs: tuple[str, ...] = ()
    outputs: tuple[MachineOperand, ...] = ()
    inputs: tuple[MachineOperand, ...] = ()
    api_name: str | None = None
    load: bool = False
    store: bool = False
    access_bytes: int = 0
    alias: str | None = None
    literal_sources: tuple[str, ...] = ()

    @property
    def intrinsic(self) -> str:
        """Stable binding identifier used by instruction catalogs and schedule reports."""
        return self.native_intrinsic or _sched._binding_id(self.mir)


@dataclass(frozen=True, slots=True)
class Call:
    """One bound call, before any implementation-specific packing."""

    instruction: Instruction
    args: dict[str, Numeric | Vector | ir.Value]
    imms: dict[str, int | bool | None]
    result_type: ir.Type | tuple[ir.Type, ...] | None
    modifiers: dict[str, type[SourceModifier]] = field(default_factory=dict)
    literals: dict[str, int] = field(default_factory=dict)
    result_indices: tuple[int, ...] | None = None

    def operand(self, name):
        return unwrap(as_ir_value(self.args[name]))


@dataclass(frozen=True, slots=True)
class Ods:
    """Adapt logical operands and immediates to a ROCDL operation."""

    name: str
    names: dict[str, str] = field(default_factory=dict)
    types: dict[str, ValueType | tuple[ValueType, ...]] = field(default_factory=dict)
    operands: tuple[str, ...] = ()

    def __call__(self, call: Call):
        fields = {}
        for name in call.args:
            value = call.operand(name)
            if name in self.types:
                choices = _alternatives(self.types[name])
                (ty,) = [t.ir_type for t in choices if bit_width(t.ir_type) == bit_width(value.type)]
                value = _bitcast(value, ty)
            fields[self.names.get(name, _camel(name))] = value
        for imm in call.instruction.imms:
            name = imm.name
            value = call.imms.get(name)
            if value is None or (imm.kind == "cpol_gfx942" and not value):
                continue
            if imm.kind in ENUMS:
                value = _enum_attr(imm.kind, value)
            elif name in self.operands:
                value = unwrap(constant(value, type=imm.kind.ir_type))
            fields[self.names.get(name, _camel(name))] = value
        if call.result_type is not None:
            fields["res"] = call.result_type
        op = _OPS[self.name](**fields)
        return None if call.result_type is None else op.result


@dataclass(frozen=True, slots=True)
class Ir:
    """Name a custom DSL or IR implementation for the catalog."""

    name: str
    build: Callable

    def __call__(self, call: Call):
        return self.build(call)


def _implementation_name(impl):
    return getattr(impl, "name", None) or getattr(impl, "__name__", type(impl).__name__)


_TARGET_CHIP_RE = re.compile(r'chip\s*=\s*"([^"]+)"')
_ARCH_MODULE = {"gfx942": "cdna3", "gfx950": "cdna4"}


def _active_target_arch() -> str | None:
    """Target arch for the kernel currently being traced, or ``None`` outside a kernel."""
    from .....compiler.backends import current_target
    from .....compiler.kernel_function import CompilationContext

    in_kernel = CompilationContext.get_current() is not None
    try:
        owner = ir.InsertionPoint.current.block.owner
    except (RuntimeError, ValueError):
        owner = None
    op = owner.operation if owner is not None else None
    while op is not None:
        if op.name == "gpu.module" and "targets" in op.attributes:
            match = _TARGET_CHIP_RE.search(str(op.attributes["targets"]))
            if match is not None:
                return match.group(1)
            in_kernel = True
        elif op.name == "gpu.func" or "rocdl.kernel" in op.attributes:
            in_kernel = True
        op = op.parent
    if not in_kernel:
        return None
    return current_target().arch


class Instruction:
    """One mnemonic with a common call contract and optional machine controls.

    Supply ``forced`` for a machine binding and optionally ``normal`` for an optimizable
    implementation. A single implementation serves both selection policies. Both consume a Call.
    Results may have a fixed DSL type, follow an input ("=name"), or accept a same-width Dtype.
    Register tensors supply scalars or flat vectors. All reads precede the optional out write.
    """

    exact_operands = False
    sched = None
    arches = None

    def __init__(
        self, name, *, forced=None, normal=None, args=(), imms=(), result=None, doc="", sched=None, legacy_names=()
    ):
        if forced is None and normal is None:
            raise ValueError(f"{name}: supply a forced or normal implementation")
        self.normal = forced if normal is None else normal
        self.forced = normal if forced is None else forced
        self.forms = getattr(self.forced, "forms", ())
        self.args, self.imms, self.result = tuple(args), tuple(imms), result
        outputs = self.form.outputs if self.form else ()
        self.return_flags = tuple(dict.fromkeys(a.return_if for a in outputs if a.return_if))
        self._force_only = tuple(i.name for i in self.imms if i.force_only)
        if self._force_only and not self.mir_intrinsic:
            raise ValueError(f"{name}: force-only controls require a machine binding")
        if sched is not None:
            self.sched = sched
        self.__name__ = self.__qualname__ = name
        self._description = doc
        self.__module__ = sys._getframe(1).f_globals.get("__name__", __name__)
        self.__signature__ = self._signature()
        self._aliases = tuple(
            (pos, old, new)
            for pos, (old, new) in enumerate(zip(legacy_names, self.__signature__.parameters))
            if old != new
        )
        self.__doc__ = self._doc(doc)
        self._emit_traced = dsl_loc_tracing(self._emit)

    def _check_arch(self):
        if self.arches is None:
            return
        arch = _active_target_arch()
        if not arch:
            return
        chip = arch.split("-", 1)[0]
        if chip in self.arches:
            return
        supported = ", ".join(self.arches)
        label = (
            f"{_ARCH_MODULE[self.arches[0]]}.{self.__name__}"
            if len(self.arches) == 1 and self.arches[0] in _ARCH_MODULE
            else self.__name__
        )
        raise ValueError(f"{label} is not supported on target arch {arch!r}; supported: {supported}")

    def _signature(self):
        P = inspect.Parameter
        imms = [i for i in self.imms if i.fixed is None]
        params = [P(a.name, P.POSITIONAL_OR_KEYWORD, default=a.default) for a in self.args]
        params += [P(i.name, P.POSITIONAL_OR_KEYWORD) for i in imms if i.default is REQUIRED]
        if isinstance(self.result, Dtype):
            params.append(P("dtype", P.KEYWORD_ONLY, default=None))
        params += [P(flag, P.KEYWORD_ONLY, default=False) for flag in self.return_flags]
        params += [P(i.name, P.KEYWORD_ONLY, default=i.default) for i in imms if i.default is not REQUIRED]
        if self.result is not None:
            params.append(P("out", P.KEYWORD_ONLY, default=None))
        params.append(P("force", P.KEYWORD_ONLY, default=False))
        return inspect.Signature(params)

    def signature(self, force=False):
        """Return the parameters for normal selection or, with force=True, machine selection."""
        sig = self.__signature__
        if force or not self._force_only:
            return sig
        return sig.replace(parameters=[p for p in sig.parameters.values() if p.name not in self._force_only])

    @property
    def op(self) -> str:
        """Operation emitted by the default implementation."""
        return _implementation_name(self.normal)

    @property
    def form(self) -> MachineForm | None:
        """The default machine form of the forced implementation, if any."""
        return getattr(self.forced, "form", None)

    @property
    def mir_intrinsic(self) -> str | None:
        """The default binding identifier, including the selected form's encoding suffix."""
        return self.form.intrinsic if self.form else None

    @property
    def literal_sources(self) -> tuple[str, ...]:
        """Logical source names accepting Literal in at least one forced form."""
        return getattr(self.forced, "literal_sources", ())

    def _select_results(self, values):
        """Select logical result types and their original positions in the machine result."""
        if not self.return_flags:
            return self.result, None
        for flag in self.return_flags:
            if not isinstance(values[flag], bool):
                raise TypeError(f"{self.__name__}: {flag} must be a compile-time bool")
        required = iter(_alternatives(self.result))
        indices, types = [], []
        for i, output in enumerate(self.form.outputs):
            if output.return_if and not values[output.return_if]:
                continue
            indices.append(i)
            types.append(output.dtype if output.return_if else next(required))
        return (types[0] if len(types) == 1 else tuple(types)), tuple(indices)

    def _result_text(self, rule=REQUIRED):
        r = self.result if rule is REQUIRED else rule
        if r is None:
            return "None"
        if isinstance(r, Dtype):
            return f"{spec_text(r.native)}, or ``dtype`` of the same width"
        if isinstance(r, str):
            return f"type of {r[1:]}"
        if isinstance(r, tuple):
            return "(" + ", ".join(map(spec_text, r)) + ")"
        return spec_text(r)

    def _return_docs(self):
        if self.return_flags:
            for output in self.form.outputs:
                if output.return_if:
                    yield f"``{output.return_if}=True`` includes ``{output.name}`` ({spec_text(output.dtype)})."

    def _doc(self, text):
        lines = [f"{self.__name__}{self.__signature__}", ""]
        if text:
            lines.append(text.strip())
        lines.append(f"The default {self.__name__}{self.signature()} uses {self.op}.")
        if self._aliases:
            lines.append("Also accepts " + ", ".join(f"{old} for {new}" for _, old, new in self._aliases) + ".")
        lines.append(
            "Pass ``force=True`` for this call or inherit it from ``ScheduleRegion(mode=ScheduleMode.Manual)``."
        )
        if self.mir_intrinsic:
            lines.append(f"force=True selects {self.form.mir} by default (binding {self.mir_intrinsic}).")
        else:
            lines.append(f"force=True: {_implementation_name(self.forced)} (schedule-only). LLVM selects the form.")
        if self.args:
            for a in self.args:
                line = f"``{a.name}`` takes {a.text()}."
                if isinstance(a.type, Ptr):
                    line += f" A {a.type.width}-bit integer register tensor can hold the address bits."
                    if a.type is not Ptr.CONSTANT:
                        line += " A matching memory tensor supplies its iterator without loading elements."
                if supported := a.modifiers:
                    line += " Both selection paths accept " + ", ".join(f"Mod.{m.__name__}" for m in supported) + "."
                    if supported != a.native_modifiers:
                        line += " Forced selection warns and expands modifiers without native support."
                lines.append(line)
            if any(not isinstance(a.type, Ptr) for a in self.args):
                lines.append("Tensors passed as data operands must use register memory.")
        if self.literal_sources:
            sources = ", ".join(f"``{s}``" for s in self.literal_sources)
            lines.append(f"Use ``inst.Literal(value)`` on {sources}. Forced selection emits a trailing literal word.")
        for imm in self.imms:
            if imm.fixed is None:
                selection = " (implies force=True)" if imm.force_only else ""
                lines.append(f"``{imm.name}``{selection} accepts {imm.text()}.")
        lines.append(f"Returns {self._result_text()}.")
        if self.return_flags:
            lines.extend(self._return_docs())
            lines.append("Pass one register tensor per selected result as ``out`` to store and return ``None``.")
        elif isinstance(self.result, tuple):
            lines.append(
                "Supply a tuple of register tensors as ``out`` to store the results in order and return ``None``."
            )
        elif self.result is not None:
            lines.append("Passing a register ``fx.Tensor`` as ``out`` stores the result there and returns ``None``.")
        return "\n".join(lines)

    def __repr__(self):
        return f"<rocdl instruction {self.__name__} ({self.op})>"

    def __call__(self, *args, force: bool = False, **kwargs):
        """Select this instruction's machine implementation without changing the enclosing schedule."""
        if not isinstance(force, bool):
            raise TypeError(f"{self.__name__}: force must be a bool")
        return self._emit_traced(*args, force=force or _sched._forced(), **kwargs)

    def _bind_sources(self, values, force):
        """Check source modifiers and tensor address spaces before reading any operands."""
        modifiers = {}
        literals = {}
        for a in self.args:
            raw = values[a.name]
            if isinstance(raw, Literal):
                raw = values[a.name] = raw.value
                what = f"{self.__name__}: operand '{a.name}'"
                if not isinstance(raw, (int, float)) and not (isinstance(raw, Numeric) and raw.is_static()):
                    raise TypeError(f"{what}: Literal requires a compile-time scalar")
                if a.name not in self.literal_sources:
                    raise TypeError(f"{what} does not support Literal")
                literals[a.name] = _literal_word(raw, a.type, what)
            elif isinstance(raw, SourceModifier):
                modifier = type(raw)
                if modifier not in a.modifiers:
                    what = f"{self.__name__}: operand '{a.name}'"
                    raise TypeError(f"{what} does not support Mod.{modifier.__name__}")
                modifiers[a.name] = modifier
                raw = values[a.name] = raw.value
            if isinstance(raw, Tensor):
                what = f"{self.__name__}: operand '{a.name}'"
                if isinstance(a.type, Ptr):
                    a.type.check_tensor(raw, what)
                else:
                    _require_register_tensor(raw, what)
        if len(literals) > 1 and len(set(literals.values())) > 1:
            raise ValueError(f"{self.__name__}: all Literal sources must share one literal word")
        return modifiers, literals if force else {}

    def _bind_immediates(self, values, operands):
        imms = {}
        for spec in self.imms:
            if spec.fixed is not None or (spec.name not in values and self.normal is not self.forced):
                continue
            raw = values.get(spec.name, spec.default)
            what = f"{self.__name__}: '{spec.name}'"
            if spec.register and (isinstance(raw, ir.Value) or isinstance(raw, Numeric) and not raw.is_static()):
                if isinstance(raw, Tensor):
                    _require_register_tensor(raw, what)
                operands[spec.register], _ = _operand(raw, spec.kind, what, exact=self.exact_operands)
            else:
                imms[spec.name] = _immediate(spec, raw, what)
        return imms

    def _emit(self, *args, force, **kwargs):
        self._check_arch()
        # BUFFER offset was the byte address. With vaddr supplied, offset is the encoded immediate.
        for pos, old, new in self._aliases:
            if old in kwargs and pos >= len(args) and new not in kwargs:
                kwargs[new] = kwargs.pop(old)
        force = force or any(name in kwargs for name in self._force_only)
        signature = self.signature(force)
        try:
            bound = signature.bind(*args, force=force, **kwargs)
        except TypeError as exc:
            raise TypeError(f"{self.__name__}{signature}: {exc}") from None
        bound.apply_defaults()
        values = bound.arguments
        out, dtype = values.get("out"), values.get("dtype")
        rule, indices = self._select_results(values)
        multi = isinstance(rule, tuple)
        if out is not None:
            if multi and (not isinstance(out, tuple) or len(out) != len(rule)):
                raise TypeError(f"{self.__name__}: out must be a tuple of {len(rule)} tensors")
            if not multi and not isinstance(out, Tensor):
                raise TypeError(f"{self.__name__}: out must be an fx.Tensor, got {type(out).__name__}")
            if dtype is not None:
                raise TypeError(f"{self.__name__}: pass dtype or out, not both; out sets the result type")
            for tensor in out if multi else (out,):
                if not isinstance(tensor, Tensor):
                    raise TypeError(f"{self.__name__}: out entries must be fx.Tensor")
                _require_register_tensor(tensor, f"{self.__name__}: out")

        modifiers, literals = self._bind_sources(values, force)
        operands, given = {}, {}
        imms = self._bind_immediates(values, operands)
        for a in self.args:
            spec = type(operands[a.like]) if a.like else a.type
            what = f"{self.__name__}: operand '{a.name}'"
            value, given[a.name] = _operand(values[a.name], spec, what, exact=self.exact_operands)
            modifier = modifiers.get(a.name)
            # CDNA literal sources need e32, while native float modifiers need e64.
            if modifier and (not force or modifier not in a.native_modifiers or literals):
                if force:
                    reason = "alongside Literal" if literals else "on this operand"
                    warnings.warn(
                        f"{what} cannot encode Mod.{modifier.__name__} natively {reason}. "
                        "Applying it before the instruction may require extra instructions.",
                        stacklevel=4,
                    )
                value = modifiers.pop(a.name).apply(value)
            operands[a.name] = value
        # A buffer view shifts only the source. The DMA immediate would also shift the LDS destination.
        if isinstance(operands.get("srsrc"), Pointer):
            operands["srsrc"], operands["vaddr"] = _buffer_address(operands["srsrc"], operands["vaddr"])
        elif isinstance(operands.get("sbase"), Pointer):
            operands["sbase"], operands["soffset"] = _buffer_address(operands["sbase"], operands["soffset"])
        for i in self.imms:
            if i.fixed is not None:
                value = i.fixed(operands) if callable(i.fixed) else i.fixed
                imms[i.name] = _immediate(i, value, f"{self.__name__}: '{i.name}'")

        result, target, cls = self._result_type(rule, operands, given, values)
        call = Call(self, operands, imms, result, modifiers, literals, indices)

        _sched._check(self)

        impl = self.forced if force else self.normal
        value = impl(call)

        _sched._order(self)

        if result is None:
            return None
        if multi:
            results = tuple(
                _finish(v, t, c, out[i] if out else None)
                for i, (v, t, c) in enumerate(zip(value, target, cls, strict=True))
            )
            return results if out is None else None
        return _finish(value, target, cls, out)

    def _result_type(self, rule, operands, given, values):
        """Native result type, caller's IR type and DSL class."""
        if rule is None:
            return None, None, None
        out, dtype = values["out"], values.get("dtype")
        if isinstance(rule, tuple):
            types = tuple(c.ir_type for c in rule)
            if out is not None and tuple(map(_tensor_type, out)) != types:
                raise TypeError(f"{self.__name__}: out must hold {self._result_text(rule)}")
            return types, types, rule
        if isinstance(rule, str):
            name = rule[1:]
            native_cls = type(operands[name])
            native = native_cls.ir_type
            cls = given[name]
            if out is None and isinstance(values[name], Tensor) and not issubclass(cls, Vector):
                cls = VectorAlias(cls, 1)
            target = cls.ir_type
        else:
            cls = native_cls = rule.native if isinstance(rule, Dtype) else rule
            target = native = cls.ir_type
            if dtype is not None:
                target, cls = _dtype_type(dtype, f"{self.__name__}: dtype")
                if bit_width(target) != bit_width(native):
                    raise TypeError(
                        f"{self.__name__}: dtype must be {bit_width(native)} bits like {native}, got {target}"
                    )
        if out is not None:
            out_type = _tensor_type(out)
            if isinstance(rule, Dtype):
                if bit_width(out_type) != bit_width(native):
                    raise TypeError(
                        f"{self.__name__}: out must hold {bit_width(native)} bits like {native}, got {out_type}"
                    )
                target = out_type
            else:
                if isinstance(target, ir.VectorType) and target.shape[0] == 1:
                    target = target.element_type
                if out_type != target:
                    raise TypeError(f"{self.__name__}: out must hold {target}, got a tensor of {out_type}")
                if self.exact_operands:
                    actual = VectorAlias(out.dtype, target.shape[0]) if isinstance(target, ir.VectorType) else out.dtype
                    if actual is not native_cls:
                        raise TypeError(f"{self.__name__}: out must hold {native_cls.__name__}, got {actual.__name__}")
        return native, target, cls


def _finish(value, target, cls, out):
    value = _bitcast(unwrap(as_ir_value(value)), target)
    if out is None:
        return cls(value)
    if isinstance(target, ir.VectorType):
        out.store(value)
    else:
        out[0] = value


def instruction_table(namespace):
    """Index the architecture's callable wrappers by mnemonic without requiring an MLIR context."""
    return MappingProxyType({name: op for name, op in namespace.items() if isinstance(op, Instruction)})


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """The callable and the machine forms verified for its target."""

    instruction: Instruction

    @property
    def forms(self):
        return self.instruction.forms

    @property
    def status(self) -> str:
        return "bound" if self.instruction.mir_intrinsic else "schedule-only"

    @property
    def selects_encoding(self) -> bool:
        """Native LDS transfers choose their address mode in LLVM. MIR markers have no encoding."""
        return self.preserves_instances and not getattr(self.instruction.forced, "selects_address_mode", False)

    @property
    def preserves_instances(self) -> bool:
        """All bound forms have hardware encodings. LLVM can still merge native operations such as waits."""
        return bool(self.forms) and all(f.encoding is not None for f in self.forms)

    @property
    def ordered(self) -> bool:
        """The instruction participates in ordering within straight-line segments in Manual mode."""
        return self.preserves_instances


def instruction_catalog(instructions):
    return MappingProxyType({name: CatalogEntry(op) for name, op in instructions.items()})


class MatrixInstruction(Instruction):
    """A matrix instruction (MFMA, scaled MFMA), typically called on register fragments.

    Operands are declared in the types the instruction computes in (``vector<4xbf16>`` for a BF16 MFMA, even where
    the MLIR op takes the bits as ``vector<4xi16>``) and must have exactly those types: data of another type is not
    reinterpreted, neither as an operand nor through ``out``.
    """

    exact_operands = True
    sched = "mfma_wmma"

    def _bind_immediates(self, values, operands):
        imms = super()._bind_immediates(values, operands)
        if "abid" in imms:
            cbsz, abid = imms["cbsz"], imms["abid"]
            if self.form.mir.startswith("V_SMFMAC_"):
                if cbsz and abid:
                    raise ValueError(f"{self.__name__}: nonzero cbsz selects the first index set, use abid=0")
            elif abid >= 1 << cbsz:
                raise ValueError(f"{self.__name__}: abid must be less than {1 << cbsz} for cbsz={cbsz}")
        return imms


def _tensor_type(tensor):
    """The scalar or flat vector type of a register tensor."""
    count = size(tensor).get_static_leaf_int
    elem = tensor.dtype.ir_type
    return elem if count == 1 else ir.VectorType.get([count], elem)


class MmaInstruction(MatrixInstruction):
    """An MMA instruction whose register layout is the one a FlyROCDL MMA atom implements.

    ``mma_op`` (zero-argument callable) builds the Fly MMA op type that lowers to this instruction. Besides the call,
    the object exposes the atom's layouts under the names :class:`fx.MmaAtom` uses: ``thr_layout``, ``shape_mnk``,
    ``layout_A_tv``, ``layout_B_tv``, ``layout_C_tv`` (static ``fx.Layout`` / ``fx.IntTuple`` values, inside a
    kernel), plus ``mma_op`` and ``atom_type`` (types; outside a kernel they need only an active MLIR context, and
    ``str(instr.atom_type.tv_layout_a)`` prints the layout). A layout maps ``(thread, value)`` to the column-major
    offset in the ``M x K`` (A), ``N x K`` (B) or ``M x N`` (C) tile; the thread index is the lane id.
    """

    def __init__(self, name, *, mma_op, **kwargs):
        self._mma_op = mma_op
        super().__init__(name, **kwargs)
        self.__module__ = sys._getframe(1).f_globals.get("__name__", __name__)

    def _doc(self, text):
        return super()._doc(text) + "\nRegister layout: ``layout_A_tv`` / ``layout_B_tv`` / ``layout_C_tv``."

    @property
    def mma_op(self):
        return self._mma_op()

    @property
    def atom_type(self):
        from ....primitive import MmaAtomType

        return MmaAtomType.get(self.mma_op)

    @property
    def thr_layout(self):
        return _static_value(self.atom_type.thr_layout)

    @property
    def thr_id(self):
        return self.thr_layout

    @property
    def shape_mnk(self):
        return _static_value(self.atom_type.shape_mnk)

    @property
    def layout_A_tv(self):
        return _static_value(self.atom_type.tv_layout_a)

    @property
    def layout_B_tv(self):
        return _static_value(self.atom_type.tv_layout_b)

    @property
    def layout_C_tv(self):
        return _static_value(self.atom_type.tv_layout_c)


class CopyInstruction(Instruction):
    """A copy instruction whose data layout is the one a FlyROCDL copy atom implements.

    ``copy_op`` builds the Fly copy op type; ``val_bits`` is the element width the layouts count in. Layouts use the
    :class:`fx.CopyAtom` names: ``thr_layout``, ``layout_src_tv``, ``layout_dst_tv``, ``layout_ref_tv``; ``copy_op`` and
    ``atom_type`` give the types.
    """

    def __init__(self, name, *, copy_op, val_bits, **kwargs):
        self._copy_op, self.val_bits = copy_op, val_bits
        super().__init__(name, **kwargs)
        self.__module__ = sys._getframe(1).f_globals.get("__name__", __name__)

    def _doc(self, text):
        return super()._doc(text) + "\nData layout: ``layout_src_tv`` / ``layout_dst_tv`` (``val_bits`` per value)."

    @property
    def copy_op(self):
        return self._copy_op()

    @property
    def atom_type(self):
        from ....primitive import CopyAtomType

        return CopyAtomType.get(self.copy_op, self.val_bits)

    @property
    def thr_layout(self):
        return _static_value(self.atom_type.thr_layout)

    @property
    def thr_id(self):
        return self.thr_layout

    @property
    def layout_src_tv(self):
        return _static_value(self.atom_type.tv_layout_src)

    @property
    def layout_dst_tv(self):
        return _static_value(self.atom_type.tv_layout_dst)

    @property
    def layout_ref_tv(self):
        return _static_value(self.atom_type.tv_layout_ref)


def _static_value(ty):
    from ....primitive import static

    return static(ty)
