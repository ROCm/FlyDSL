# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Scalar memory, arithmetic and condition-code instructions shared by CDNA3 and CDNA4."""

from ....._mlir.dialects import llvm
from ....numeric import Boolean, Int32, Uint32, Uint64
from ....typing import Int32x2
from ._core import Arg, Dtype, Imm, Instruction, Ir, Ptr
from ._machine import Machine, Select


def load(forms):
    immediate, register = (Machine(form, {"cpol": 0}) for form in forms)
    name = immediate.form.api_name
    offset = Imm("offset", default=0, values=range(1 << 20), register="soffset")
    return Instruction(
        name,
        forced=Select((immediate, register), lambda call: int(offset.register in call.args)),
        args=(Arg("sbase", Ptr.CONSTANT),),
        imms=(offset,),
        result=Dtype(Int32x2 if "DWORDX2" in name else Int32),
        doc="Read from a wave-uniform constant pointer with an immediate or wave-uniform register byte offset.",
    )


_SCALAR = {
    "S_ADD_I32": lambda c: c.args["src0"] + c.args["src1"],
    "S_ADD_U32": lambda c: c.args["src0"] + c.args["src1"],
    "S_ADDK_I32": lambda c: c.args["src0"] + c.imms["simm16"],
    "S_SUB_I32": lambda c: c.args["src0"] - c.args["src1"],
    "S_SUB_U32": lambda c: c.args["src0"] - c.args["src1"],
    "S_AND_B32": lambda c: c.args["src0"] & c.args["src1"],
    "S_LSHL_B32": lambda c: c.args["src0"] << (c.args["src1"] & 31),
    "S_LSHR_B32": lambda c: Uint32(c.args["src0"]) >> (c.args["src1"] & 31),
    "S_MUL_I32": lambda c: c.args["src0"] * c.args["src1"],
    "S_MUL_HI_U32": lambda c: Uint32((Uint64(c.args["src0"]) * Uint64(c.args["src1"])) >> 32),
    "S_MIN_U32": lambda c: llvm.intr_umin(c.operand("src0"), c.operand("src1")),
    "S_MOV_B32": lambda c: c.args["src0"],
}


def arithmetic(form):
    name = form.api_name
    ty = Uint32 if name.endswith("_U32") else Int32
    return Instruction(
        name,
        normal=Ir(name, _SCALAR[name]),
        forced=Machine(form),
        args=[Arg(a.name, ty) for a in form.inputs if not a.immediate],
        imms=[Imm(a.name, values=range(-32768, 32768)) for a in form.inputs if a.immediate],
        result=ty,
        doc="Operands must be wave-uniform. Returns the scalar value. SCC is not a DSL result.",
    )


_COMPARE = {
    "S_CMP_EQ_U64": (Uint64, lambda x, y: x == y),
    "S_CMP_EQ_U32": (Uint32, lambda x, y: x == y),
    "S_CMP_LE_U32": (Uint32, lambda x, y: x <= y),
    "S_CMP_LT_I32": (Int32, lambda x, y: x < y),
}


def compare(form):
    ty, predicate = _COMPARE[form.api_name]
    return Instruction(
        form.api_name,
        normal=Ir(form.api_name, lambda c: predicate(c.args["src0"], c.args["src1"])),
        forced=Machine(form),
        args=(Arg("src0", ty), Arg("src1", ty)),
        result=Boolean,
        doc="Compare two wave-uniform values and return the Boolean scalar condition.",
    )


def _add_carry(call):
    total = Uint64(call.args["src0"]) + Uint64(call.args["src1"])
    if "carry" in call.args:
        total = total + Uint64(call.args["carry"])
    return Uint32(total), total > 0xFFFFFFFF


def carry(form):
    args = (Arg("src0", Uint32), Arg("src1", Uint32))
    if "SCC" in form.uses:
        args += (Arg("carry", Boolean),)
    return Instruction(
        form.api_name,
        normal=Ir("uadd with carry", _add_carry),
        forced=Machine(form),
        args=args,
        result=(Uint32, Boolean),
        doc="Add wave-uniform words and return the low 32 bits and the Boolean carry-out.",
    )
