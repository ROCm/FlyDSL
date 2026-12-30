# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Project a logical instruction call onto the operands of a native machine form."""

from collections.abc import Callable
from dataclasses import dataclass, field

from ....._mlir import ir
from ....._mlir.dialects import _rocdl_ops_gen as _rocdl
from ....._mlir.dialects import llvm, vector
from ....numeric import Int32
from ....typing import as_ir_value
from ....utils.arith import constant, unwrap
from ._core import Call, MachineForm, _bitcast, bit_width
from ._sched import extension_intrinsic


def _as_register(value, ty):
    if value.type == ty:
        return value
    if isinstance(value.type, llvm.PointerType):
        # The MUBUF and SMEM patterns use four words for the resource descriptor.
        value = llvm.ptrtoint(ir.IntegerType.get_signless(128), value)
    width = bit_width(value.type)
    if width < bit_width(ty):
        return llvm.zext(ty, _bitcast(value, ir.IntegerType.get_signless(width)))
    return _bitcast(value, ty)


def _as_literal(word, ty):
    imm = unwrap(constant(word, type=Int32.ir_type))
    value = extension_intrinsic(ty, "llvm.amdgcn.inst.literal", [imm])
    value.owner.attributes["rocdl.inst_imm"] = imm.owner.attributes["value"]
    return value


def _from_register(value, ty):
    if value.type == ty:
        return value
    width = bit_width(ty)
    if width < bit_width(value.type):
        # Sub-dword loads and compare-exchange return only the low part of the register tuple.
        raw = _bitcast(value, ir.IntegerType.get_signless(bit_width(value.type)))
        value = llvm.trunc(ir.IntegerType.get_signless(width), raw, llvm.IntegerOverflowFlags.none)
    return _bitcast(value, ty)


def _emit(form, operands, result_type, immediates, result_indices=None):
    types = [a.abi_type.ir_type for a in form.outputs]
    if form.native_intrinsic:
        op = extension_intrinsic(None, form.native_intrinsic, operands)
    else:
        if not hasattr(_rocdl, "FlyMachineInstSEOp"):
            raise RuntimeError(f"{form.mir} requires LLVM built with the FlyDSL fly-machine-op.patch extension")
        props = [reg.lower() for reg in form.uses if reg in ("SCC", "VCC")]
        op = _rocdl.FlyMachineInstSEOp(
            types, form.mir, operands, keep=True, props=props or None, access_bytes=form.access_bytes or None
        )
    if immediates:
        # MLIR block merging otherwise turns different immargs into a PHI.
        op.attributes["rocdl.inst_imm"] = ir.DenseI32ArrayAttr.get(immediates)
    if not types:
        return None
    values = op.results if result_indices is None else tuple(op.results[i] for i in result_indices)
    if len(values) == 1:
        return _from_register(values[0], result_type)
    if isinstance(result_type, tuple):
        return tuple(_from_register(v, t) for v, t in zip(values, result_type, strict=True))
    return vector.from_elements(result_type, values)


@dataclass(frozen=True, slots=True)
class Machine:
    """Bind ISA fields to logical arguments, constants or projections, in MIR operand order."""

    form: MachineForm
    projection: dict[str, str | int | Callable] = field(default_factory=dict)

    @property
    def name(self):
        return self.form.intrinsic

    @property
    def forms(self):
        return (self.form,)

    @property
    def literal_sources(self):
        names = (self.projection.get(name, name) for name in self.form.literal_sources)
        return tuple(name for name in names if isinstance(name, str))

    def _field(self, spec, call):
        if spec.modifier_for and spec.field not in self.projection:
            name = self.projection.get(spec.modifier_for, spec.modifier_for)
            modifier = call.modifiers.get(name)
            return modifier.encoding if modifier is not None else 0
        source = self.projection.get(spec.field, spec.field)
        if callable(source):
            return source(call)
        if isinstance(source, str):
            if source in call.literals:
                return _as_literal(call.literals[source], spec.abi_type.ir_type)
            return call.imms[source] if spec.immediate else call.operand(source)
        return source

    def __call__(self, call: Call):
        for name in call.literals:
            if name not in self.literal_sources:
                raise TypeError(f"{call.instruction.__name__}: {self.form.mir} cannot encode Literal on '{name}'")
        fields = {spec.name: self._field(spec, call) for spec in self.form.inputs}
        operands = []
        immediates = []
        for spec in self.form.inputs:
            value = fields[spec.name]
            ty = spec.abi_type.ir_type
            if spec.immediate:
                for name, source, dest in spec.insert_bits:
                    value |= ((fields[name] >> source) & 1) << dest
                immediates.append(int(value))
                value = unwrap(constant(int(value), type=ty))
            else:
                value = _as_register(unwrap(as_ir_value(value)), ty)
            operands.append(value)
        return _emit(self.form, operands, call.result_type, immediates, call.result_indices)


@dataclass(frozen=True, slots=True)
class Select:
    """Choose a machine form from the bound operands, before constructing any IR."""

    choices: tuple[Machine, ...]
    index: Callable[[Call], int]

    @property
    def form(self):
        return self.choices[0].form

    @property
    def forms(self):
        return tuple(c.form for c in self.choices)

    @property
    def literal_sources(self):
        return tuple(dict.fromkeys(name for c in self.choices for name in c.literal_sources))

    @property
    def name(self):
        return self.form.intrinsic

    def __call__(self, call):
        return self.choices[self.index(call)](call)
