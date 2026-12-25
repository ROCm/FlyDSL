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

_ALIASES = {
    "fadd": Ir("src0 + src1", lambda call: call.args["src0"] + call.args["src1"]),
    "fmul": Ir("src0 * src1", lambda call: call.args["src0"] * call.args["src1"]),
    "fma": Ir(
        "llvm.intr.fma", lambda call: llvm.intr_fma(call.operand("src0"), call.operand("src1"), call.operand("src2"))
    ),
    "fsub": Ir("src0 - src1", lambda c: c.args["src0"] - c.args["src1"]),
    "maxnum": Ir("llvm.maxnum", lambda c: llvm.intr_maxnum(c.operand("src0"), c.operand("src1"))),
    "minnum": Ir("llvm.minnum", lambda c: llvm.intr_minnum(c.operand("src0"), c.operand("src1"))),
    "max3": Ir(
        "llvm.maxnum",
        lambda c: llvm.intr_maxnum(llvm.intr_maxnum(c.operand("src0"), c.operand("src1")), c.operand("src2")),
    ),
    **TRANSCENDENTAL,
    "or": Ir("src0 | src1", lambda c: c.args["src0"] | c.args["src1"]),
    "and": Ir("src0 & src1", lambda c: c.args["src0"] & c.args["src1"]),
    "xor": Ir("src0 ^ src1", lambda c: c.args["src0"] ^ c.args["src1"]),
    "add": Ir("src0 + src1", lambda c: c.args["src0"] + c.args["src1"]),
    "mul": Ir("src0 * src1", lambda c: c.args["src0"] * c.args["src1"]),
    "sub": Ir("src0 - src1", lambda c: c.args["src0"] - c.args["src1"]),
    "subrev": Ir("src1 - src0", lambda c: c.args["src1"] - c.args["src0"]),
    "shl": Ir("src1 << (src0 & 31)", lambda c: c.args["src1"] << (c.args["src0"] & 31)),
    "lshr": Ir("src1 >> (src0 & 31)", lambda c: Uint32(c.args["src1"]) >> (c.args["src0"] & 31)),
    "ashr": Ir("src1 >> (src0 & 31)", lambda c: c.args["src1"] >> (c.args["src0"] & 31)),
    "mov": Ir("src0", lambda c: c.args["src0"]),
}


def _with_old_destination(base, tied):
    return Select((base, Machine(tied, base.projection)), lambda c: int(c.args["old_vdst"] is not None))


def _instruction(name, form, *, alias=None, wide=None, tied=None, result=None):
    fixed = {"omod": 0}
    if alias:
        fixed["op_sel"] = 0
    forced = Machine(form, fixed)
    if wide:
        forced = Select((forced, Machine(wide, {**fixed, "clamp": 0})), lambda call: int(bool(call.modifiers)))
    modified = {a.modifier_for for f in forced.forms for a in f.inputs if a.modifier_for}
    args = tuple(
        Arg(
            a.name,
            a.dtype if alias else a.abi_type,
            native_modifiers=FLOAT_MODIFIERS if a.name in modified else (),
        )
        for a in form.inputs
        if not a.immediate
    )
    if tied:
        args += (Arg("old_vdst", Int32, default=None, keyword_only=True),)
    imms = tuple(
        Imm(a.name, a.dtype, 0, values=range(1 << len(a.bits)), force_only=True)
        for a in form.inputs
        if a.immediate and not a.modifier_for and a.name not in fixed
    )
    (output,) = form.outputs
    normal = _ALIASES[alias] if alias else None
    if tied:
        forced = _with_old_destination(forced, tied)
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


def explicit(form, *, result=None, tied=None):
    return _instruction(form.api_name, form, result=result, tied=tied)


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
    args = [Arg("src0", ty), Arg("src1", ty)]
    predicate = Uint64 if name.endswith("_e64") and not carry else Boolean
    if mask or name.startswith("V_ADDC_CO_"):
        args.append(Arg("src2", predicate))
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
    """Bind conversion operands in ROCDL call order, using the machine names."""
    fields = [a.name for a in form.inputs if not a.immediate]
    # ROCDL takes oldVdst first. AMDGPU places the tied vdst_in or src2 last.
    if ods_args[0].name == "old_vdst":
        fields.insert(0, fields.pop())
    names = {name: _camel(a.name) for name, a in zip(fields, ods_args, strict=True)}
    projection = {"op_sel": _cvt_op_sel, "src0_sel": _sdwa_src_sel, "clamp": 0, "omod": 0}
    modified = set()
    for spec in form.inputs:
        if spec.modifier_for:
            modified.add(spec.modifier_for)
        elif spec.name.endswith("_modifiers"):
            projection[spec.name] = 0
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


_SWAP_ARGS = (Arg("vdst_in", Int32), Arg("src0", Int32))
_SWAP_CONTROLS = (Imm("fi", Boolean, False), Imm("bound_ctrl", Boolean, False))


def explicit_swap(form):
    return Instruction(
        form.api_name,
        forced=Machine(form),
        args=_SWAP_ARGS,
        imms=_SWAP_CONTROLS if form.mir.endswith("_e64") else (),
        result=(Int32, Int32),
        sched="valu",
    )


def permlane_swap(narrow, wide, rows, op_cls):
    def build(call):
        i32 = Int32.ir_type
        pair = op_cls(
            ir.Type.parse("!llvm.struct<(i32, i32)>"),
            call.operand("vdst_in"),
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
        doc=f"Swap {rows}-lane rows between ``vdst_in`` and ``src0`` (gfx950). Returns both updated values in that order.",
        sched="valu",
    )
