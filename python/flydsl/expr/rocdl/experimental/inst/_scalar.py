# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Scalar memory, arithmetic and condition-code instructions shared by CDNA3 and CDNA4."""

from ....._mlir.dialects import llvm
from ....numeric import Boolean, Int32, Uint32, Uint64
from ....typing import Int32x2
from ._core import Arg, Dtype, Imm, Instruction, Ir, Ptr
from ._machine import Machine, Select


def load(forms):
    immediate = Machine(forms[0], {"cpol": 0, "offset": "soffset"})
    register = Machine(forms[1], {"cpol": 0})
    name = immediate.form.api_name
    offset = Imm("soffset", default=0, values=range(1 << 20), register="soffset")
    return Instruction(
        name,
        forced=Select((immediate, register), lambda call: int(offset.register in call.args)),
        args=(Arg("sbase", Ptr.CONSTANT),),
        imms=(offset,),
        result=Dtype(Int32x2 if "DWORDX2" in name else Int32),
        doc="Read from a wave-uniform constant pointer with an immediate or wave-uniform register byte offset.",
    )


def _add_carry(call):
    x, y, carry = (call.args[key] for key in ("ssrc0", "ssrc1", "scc"))
    if not isinstance(call.result_type, tuple):
        return x + y + Uint32(carry)
    total = Uint64(x) + Uint64(y) + Uint64(carry)
    return Uint32(total), total > 0xFFFFFFFF


def _add_sub(op, *, subtract=False):
    def build(call):
        if "simm16" in call.imms:
            x, y = call.args["sdst"], Int32(call.imms["simm16"])
        else:
            x, y = call.args["ssrc0"], call.args["ssrc1"]
        if not isinstance(call.result_type, tuple):
            return x - y if subtract else x + y
        pair = op(llvm.StructType.get_literal(call.result_type), x.ir_value(), y.ir_value())
        return tuple(llvm.extractvalue(t, pair, [i]) for i, t in enumerate(call.result_type))

    return build


def _nonzero(build):
    def apply(call):
        value = build(call)
        return (value, value != 0) if isinstance(call.result_type, tuple) else value

    return apply


def _min_u32(call):
    value = llvm.intr_umin(call.operand("ssrc0"), call.operand("ssrc1"))
    if isinstance(call.result_type, tuple):
        return value, call.args["ssrc0"] < call.args["ssrc1"]
    return value


_SCALAR = {
    "S_ADD_I32": _add_sub(llvm.intr_sadd_with_overflow),
    "S_ADD_U32": _add_sub(llvm.intr_uadd_with_overflow),
    "S_ADDK_I32": _add_sub(llvm.intr_sadd_with_overflow),
    "S_ADDC_U32": _add_carry,
    "S_SUB_I32": _add_sub(llvm.intr_ssub_with_overflow, subtract=True),
    "S_SUB_U32": _add_sub(llvm.intr_usub_with_overflow, subtract=True),
    "S_AND_B32": _nonzero(lambda c: c.args["ssrc0"] & c.args["ssrc1"]),
    "S_LSHL_B32": _nonzero(lambda c: c.args["ssrc0"] << (c.args["ssrc1"] & 31)),
    "S_LSHR_B32": _nonzero(lambda c: Uint32(c.args["ssrc0"]) >> (c.args["ssrc1"] & 31)),
    "S_MUL_I32": lambda c: c.args["ssrc0"] * c.args["ssrc1"],
    "S_MUL_HI_U32": lambda c: Uint32((Uint64(c.args["ssrc0"]) * Uint64(c.args["ssrc1"])) >> 32),
    "S_MIN_U32": _min_u32,
    "S_MOV_B32": lambda c: c.args["ssrc0"],
}


def arithmetic(form):
    name = form.api_name
    ty = Uint32 if name.endswith("_U32") else Int32
    fields = {a.field for a in form.inputs}
    args = [Arg(field, ty) for field in ("ssrc0", "ssrc1", "sdst") if field in fields]
    if "scc" in fields:
        args.append(Arg("scc", Boolean))
    return Instruction(
        name,
        normal=Ir(name, _SCALAR[name]),
        forced=Machine(form),
        args=args,
        imms=(Imm("simm16", values=range(-32768, 32768)),) if "simm16" in fields else (),
        result=ty,
        doc="Operands must be wave-uniform.",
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
        normal=Ir(form.api_name, lambda c: predicate(c.args["ssrc0"], c.args["ssrc1"])),
        forced=Machine(form),
        args=(Arg("ssrc0", ty), Arg("ssrc1", ty)),
        result=Boolean,
        doc="Compare two wave-uniform values and return the Boolean scalar condition.",
    )
