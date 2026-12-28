# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""VALU family adapters shared by the explicit architecture declarations."""

from dataclasses import replace

from ....._mlir import ir
from ....._mlir.dialects import arith, llvm, vector
from ....numeric import Boolean, Float, Float32, Int32, Uint32, Uint64
from ....typing import BFloat16x2, Float32x2, Int32x2, Uint16x2
from ._core import Arg, Imm, Instruction, Ir, Ods, _camel
from ._machine import Machine, Select
from ._operands import FLOAT_MODIFIERS
from ._trans import TRANSCENDENTAL


def _arithmetic(name, build):
    return Ir(name, lambda call: build(*(call.args[a.name] for a in call.instruction.args)))


def _intrinsic(name, build):
    return Ir(name, lambda call: build(*(call.operand(a.name) for a in call.instruction.args)))


_ALIASES = {
    "fadd": _arithmetic("floating-point addition", lambda x, y: x + y),
    "fmul": _arithmetic("floating-point multiplication", lambda x, y: x * y),
    "fma": _intrinsic("llvm.intr.fma", llvm.intr_fma),
    "fsub": _arithmetic("floating-point subtraction", lambda x, y: x - y),
    "maxnum": _intrinsic("llvm.maxnum", llvm.intr_maxnum),
    "minnum": _intrinsic("llvm.minnum", llvm.intr_minnum),
    "max3": _intrinsic("llvm.maxnum", lambda x, y, z: llvm.intr_maxnum(llvm.intr_maxnum(x, y), z)),
    **TRANSCENDENTAL,
    "or": _arithmetic("bitwise OR", lambda x, y: x | y),
    "and": _arithmetic("bitwise AND", lambda x, y: x & y),
    "xor": _arithmetic("bitwise XOR", lambda x, y: x ^ y),
    "add": _arithmetic("integer addition", lambda x, y: x + y),
    "mul": _arithmetic("integer multiplication", lambda x, y: x * y),
    "sub": _arithmetic("integer subtraction", lambda x, y: x - y),
    "subrev": _arithmetic("vsrc1 - src0", lambda x, y: y - x),
    "shl": _arithmetic("vsrc1 << (src0 & 31)", lambda x, y: y << (x & 31)),
    "lshr": _arithmetic("logical right shift", lambda x, y: Uint32(y) >> (x & 31)),
    "ashr": _arithmetic("arithmetic right shift", lambda x, y: y >> (x & 31)),
    "mov": _arithmetic("src0", lambda x: x),
}


def _instruction(name, form, *, alias=None, wide=None, result=None):
    fixed = {"omod": 0}
    if alias:
        fixed["op_sel"] = 0
    forced = Machine(form, fixed)
    modified = {a.modifier_for for a in form.inputs if a.modifier_for}
    if wide:
        extended = Machine(wide, {**fixed, "clamp": 0, "src1": "vsrc1"})
        forced = Select((forced, extended), lambda call: int(bool(call.modifiers)))
        modified.update(extended.projection.get(a.modifier_for, a.modifier_for) for a in wide.inputs if a.modifier_for)
    sources = {a.field: a for a in form.inputs if not a.immediate}
    order = ("src0", "vsrc1", "vdst") if form.api_name.endswith("_e32") else ("src0", "src1", "src2")
    args = tuple(
        Arg(
            field,
            sources[field].dtype if alias else sources[field].abi_type,
            native_modifiers=FLOAT_MODIFIERS if field in modified else (),
        )
        for field in order[: len(sources)]
    )
    imms = tuple(
        Imm(a.field, a.dtype, 0, values=range(1 << len(a.bits)), force_only=True)
        for a in form.inputs
        if a.immediate and not a.modifier_for and a.field not in fixed
    )
    (output,) = form.outputs
    normal = _ALIASES[alias] if alias else None
    doc = f"Compute {normal.name} per lane." if alias else f"Select {form.mir} in every scheduling mode."
    if wide:
        doc += f" With native modifiers and no explicit literal, force=True selects {wide.mir}."
    return Instruction(
        name,
        normal=normal,
        forced=forced,
        legacy_names=("src",) if alias in TRANSCENDENTAL else (),
        args=args,
        imms=imms,
        result=result or (output.dtype if alias else output.abi_type),
        sched="transcendental" if alias in TRANSCENDENTAL else "valu",
        doc=doc,
    )


def explicit(form, *, result=None):
    return _instruction(form.api_name, form, result=result)


def arithmetic(form, *, result=None, modified=None):
    name = form.api_name.rsplit("_", 1)[0]
    return _instruction(name, form, alias=form.alias, result=result, wide=modified)


def pack(form):
    name = form.api_name
    machine = Machine(form, {"clamp": 0, "omod": 0})
    args = tuple(Arg(s, Float32, native_modifiers=FLOAT_MODIFIERS) for s in ("src0", "src1"))
    if name == "V_CVT_PKNORM_U16_F32":
        normal = Ir(
            "llvm.amdgcn.cvt.pknorm.u16",
            lambda c: llvm.call_intrinsic(
                c.result_type, "llvm.amdgcn.cvt.pknorm.u16", [c.operand("src0"), c.operand("src1")], [], []
            ),
        )
        result = Uint16x2
    else:
        normal = Ir(
            "arith.truncf",
            lambda c: arith.truncf(
                c.result_type, vector.from_elements(Float32x2.ir_type, [c.operand("src0"), c.operand("src1")])
            ),
        )
        result = BFloat16x2
    return Instruction(
        name, normal=normal, forced=machine, args=args, result=result, sched="valu", legacy_names=("src_a", "src_b")
    )


def condition(form):
    name = form.api_name
    carry = name.startswith(("V_ADD_CO_", "V_ADDC_CO_"))
    mask = name.startswith("V_CNDMASK_")
    ty = Float32 if "_F32_" in name else Uint32 if "_U32_" in name else Int32
    compact = name.endswith("_e32")
    args = [Arg("src0", ty), Arg("vsrc1" if compact else "src1", ty)]
    predicate = Boolean if compact or carry else Uint64
    if mask or name.startswith("V_ADDC_CO_"):
        args.append(Arg("vcc" if compact else "src2", predicate))
    result = (Uint32, Boolean) if carry else Int32 if mask else predicate
    return Instruction(
        name,
        forced=Machine(form, {"clamp": 0}),
        args=args,
        result=result,
        sched="valu",
        doc="A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects "
        "use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.",
    )


def packed_mul(form):
    machine = Machine(
        form,
        dict(src0_modifiers=8, src1_modifiers=8, clamp=0, op_sel=0, op_sel_hi=0, neg_lo=0, neg_hi=0),
    )
    return Instruction(
        form.api_name,
        normal=_ALIASES["fmul"],
        forced=machine,
        args=(Arg("src0", Float32x2), Arg("src1", Float32x2)),
        result=Float32x2,
        sched="valu",
    )


def med3(form, ty):
    return Instruction(
        form.api_name,
        normal=Ods("rocdl.fmed3"),
        forced=Machine(form, {"clamp": 0, "omod": 0, "op_sel": 0}),
        args=tuple(Arg(f"src{i}", ty, native_modifiers=FLOAT_MODIFIERS) for i in range(3)),
        result="=src0",
        doc="Median of three (``clamp(src0, src1, src2)`` when ``src1 <= src2``).",
        sched="valu",
    )


def dot(form, op, ab, c, doc):
    # VOP3P's default op_sel_hi occupies bit 3 of each source modifier.
    return Instruction(
        form.api_name,
        normal=Ods(op, names={"src0": "a", "src1": "b", "src2": "c"}),
        forced=Machine(
            form,
            {
                "src0_modifiers": 8,
                "src1_modifiers": 8,
                "src2_modifiers": 8,
                "op_sel": 0,
                "op_sel_hi": 0,
                "neg_lo": 0,
                "neg_hi": 0,
            },
        ),
        legacy_names=("a", "b", "c"),
        args=(Arg("src0", ab), Arg("src1", ab), Arg("src2", c)),
        imms=(Imm("clamp", Boolean, False),),
        result=c,
        doc=doc + " ``clamp`` saturates the result.",
        sched="valu",
    )


def _cvt_op_sel(call):
    fields = call.imms
    if "dst_sel_index" in fields or "byte_sel" in fields:
        return (fields["dst_sel_index"] if "dst_sel_index" in fields else fields["byte_sel"]) << 2
    src = fields.get("src_sel_index", fields.get("src_lo_hi_sel", 0))
    dst = fields.get("dst_lo_hi_sel", fields.get("word_sel", 0))
    return src | (dst << 3)


def _sdwa_src_sel(call):
    if "byte_sel" in call.imms:
        return call.imms["byte_sel"]
    return 4 + call.imms["word_sel"]


def cvt(form, ods_args, result, imms=(), *, op=None):
    """Keep conversion arguments in declaration order, naming the old destination separately."""
    sources = iter(("src0", "src1", "src2"))
    fields = ["vdst" if a.name in ("old", "old_vdst") else next(sources) for a in ods_args]
    names = {name: _camel(a.name) for name, a in zip(fields, ods_args, strict=True)}
    projection = {"op_sel": _cvt_op_sel, "src0_sel": _sdwa_src_sel, "clamp": 0, "omod": 0}
    modified = set()
    for spec in form.inputs:
        if spec.modifier_for:
            modified.add(spec.modifier_for)
        elif spec.field.endswith("_modifiers"):
            projection[spec.field] = 0
    return Instruction(
        form.api_name,
        normal=Ods(op or "rocdl." + form.api_name[2:].lower().replace("_", "."), names=names),
        forced=Machine(form, projection),
        legacy_names=tuple(a.name for a in ods_args),
        args=tuple(
            replace(
                a,
                name=name,
                native_modifiers=FLOAT_MODIFIERS if name in modified and issubclass(a.type, Float) else (),
            )
            for name, a in zip(fields, ods_args, strict=True)
        ),
        imms=imms,
        result=result,
        sched="valu",
    )


_SWAP_ARGS = (Arg("vdst", Int32), Arg("src0", Int32))
_SWAP_CONTROLS = (Imm("fi", Boolean, False), Imm("bound_ctrl", Boolean, False))


def explicit_swap(form):
    return Instruction(
        form.api_name,
        forced=Machine(form),
        args=_SWAP_ARGS,
        imms=_SWAP_CONTROLS if form.api_name.endswith("_e64") else (),
        result=(Int32, Int32),
        sched="valu",
    )


def permlane_swap(narrow, wide, rows, op_cls):
    def build(call):
        i32 = Int32.ir_type
        pair = op_cls(
            ir.Type.parse("!llvm.struct<(i32, i32)>"),
            call.operand("vdst"),
            call.operand("src0"),
            call.imms["fi"],
            call.imms["bound_ctrl"],
        )
        return vector.from_elements(call.result_type, [llvm.extractvalue(i32, pair.result, [k]) for k in (0, 1)])

    return Instruction(
        narrow.api_name.removesuffix("_e32"),
        normal=Ir(f"rocdl.permlane{rows}.swap", build),
        forced=Select((Machine(narrow), Machine(wide)), lambda c: int(c.imms["fi"] or c.imms["bound_ctrl"])),
        legacy_names=("old", "src", "fi", "bound_control"),
        args=_SWAP_ARGS,
        imms=_SWAP_CONTROLS,
        result=Int32x2,
        doc=f"Swap {rows}-lane rows between ``vdst`` and ``src0`` (gfx950). Returns both updated values in that order.",
        sched="valu",
    )
