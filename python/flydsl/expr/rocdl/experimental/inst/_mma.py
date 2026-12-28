# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Matrix instruction families with logical fragment types and FlyROCDL layouts."""

from dataclasses import dataclass

from ....._mlir import ir
from ....._mlir.dialects.fly_rocdl import MmaOpCDNA3_MFMAType, MmaOpCDNA4_MFMAScaleType
from ....numeric import Float8E4M3FN, Float32, Float64, Int32
from ....typing import VectorAlias
from ._core import Arg, Imm, MachineForm, MatrixInstruction, MmaInstruction, Ods, bit_width
from ._generated import (
    Float4E2M1FNx32,
    Float6E2M3FNx32,
    Float6E3M2FNx32,
    Float8E4M3FNx32,
    Float8E5M2x32,
    Float8E8M0FNUx4,
    Int32x4,
    Int32x6,
    Int32x8,
)
from ._machine import Machine

_MATRIX_NAMES = {"src0": "a", "src1": "b", "src2": "c"}

_MFMA_DOC = """Compute ``src0 * src1 + src2`` over one wave. The result has the type of ``src2``.

``cbsz`` broadcasts A to groups of ``1 << cbsz`` blocks. The source ``abid`` must be smaller than the group.
``blgp`` permutes the B lanes. FP64 only supports ``blgp`` for negating operands."""

_SCALE_DOC = """Compute ``(scale_src0 * src0) * (scale_src1 * src1) + src2`` over one wave (gfx950).

``src0`` and ``src1`` each hold 32 values per lane, in fp8 e4m3 / e5m2, fp6 e2m3 / e3m2 or fp4 e2m1.
Their element types set the instruction's ``cbsz`` and ``blgp`` format fields.
``scale_src0`` and ``scale_src1`` each hold four E8M0 scales (``fx.Float8E8M0FNUx4``).
``opsel_a`` and ``opsel_b`` select the corresponding scales. Layouts count elements in the selected format."""

# The matrix_format (cbsz / blgp) of each scaled MFMA data type.
_FORMATS = {Float8E4M3FNx32: 0, Float8E5M2x32: 1, Float6E2M3FNx32: 2, Float6E3M2FNx32: 3, Float4E2M1FNx32: 4}


def _format_of(name):
    return lambda args: _FORMATS[type(args[name])]


def _element_type(dtype):
    ty = dtype.ir_type
    return ty.element_type if isinstance(ty, ir.VectorType) else ty


def mfma(form, op, a, c, *, b=None, packed=None, atom=False):
    b = b or a
    block_field = form.api_name.split("_")[4]
    blocks = int(block_field[:-1]) if block_field.endswith("B") and a is not Float64 else 1
    types = {"src0": packed, "src1": packed} if packed else {}
    instr = MmaInstruction if atom else MatrixInstruction
    options = {}
    if atom:
        m, n, k = map(int, form.api_name.split("_")[3].split("X"))
        options["mma_op"] = lambda: MmaOpCDNA3_MFMAType.get(
            m, n, k, _element_type(a), _element_type(b), _element_type(c)
        )
    return instr(
        form.api_name,
        normal=Ods(op, names=_MATRIX_NAMES, types=types),
        forced=Machine(form),
        legacy_names=_MATRIX_NAMES.values(),
        args=(Arg("src0", a), Arg("src1", b), Arg("src2", c)),
        imms=(
            Imm("cbsz", Int32, 0, values=range(blocks.bit_length())),
            Imm("abid", Int32, 0, values=range(blocks)),
            Imm("blgp", "neg_mod" if a is Float64 else "perm_b", 0),
        ),
        result="=src2",
        doc=_MFMA_DOC,
        **options,
    )


@dataclass(frozen=True, slots=True)
class _MixedPrecision:
    forms: tuple[MachineForm, ...]

    @property
    def form(self):
        return self.forms[0]

    def __call__(self, call):
        widths = (bit_width(call.operand("src0").type), bit_width(call.operand("src1").type))
        form = next(f for f in self.forms if tuple(bit_width(i.abi_type.ir_type) for i in f.inputs[:2]) == widths)
        projection = {}
        if "scale_src0" in call.args:
            projection.update(
                src0_modifiers=call.imms["opsel_a"] << 2,
                src1_modifiers=call.imms["opsel_b"] << 2,
            )
        return Machine(form, projection)(call)


def unscaled_mfma(forms, acc):
    return MatrixInstruction(
        forms[0].api_name,
        forced=_MixedPrecision(forms),
        args=(Arg("src0", tuple(_FORMATS)), Arg("src1", tuple(_FORMATS)), Arg("src2", acc)),
        imms=(
            Imm("cbsz", "matrix_format", fixed=_format_of("src0")),
            Imm("blgp", "matrix_format", fixed=_format_of("src1")),
        ),
        result="=src2",
        doc="Unscaled wave matrix multiply-add. The two input formats determine cbsz and blgp.",
    )


def scale_mfma(forms, op, acc):
    name = forms[0].api_name
    mn, _, k = map(int, name.split("_")[4].split("X"))
    data = tuple(_FORMATS)
    packed = (Int32x8, Int32x6, Int32x4)
    return MmaInstruction(
        name,
        normal=Ods(
            op,
            names={**_MATRIX_NAMES, "scale_src0": "scaleA", "scale_src1": "scaleB"},
            types={"src0": packed, "src1": packed, "scale_src0": Int32, "scale_src1": Int32},
        ),
        forced=_MixedPrecision(forms),
        legacy_names=(*_MATRIX_NAMES.values(), "scale_a", "scale_b"),
        args=(
            Arg("src0", data),
            Arg("src1", data),
            Arg("src2", acc),
            Arg("scale_src0", Float8E8M0FNUx4),
            Arg("scale_src1", Float8E8M0FNUx4),
        ),
        imms=(
            Imm("cbsz", "matrix_format", fixed=_format_of("src0")),
            Imm("blgp", "matrix_format", fixed=_format_of("src1")),
            Imm("opsel_a", Int32, 0, values=range(4)),
            Imm("opsel_b", Int32, 0, values=range(4)),
        ),
        result="=src2",
        doc=_SCALE_DOC,
        mma_op=lambda: MmaOpCDNA4_MFMAScaleType.get(
            mn, mn, k, Float8E4M3FN.ir_type, Float8E4M3FN.ir_type, Float32.ir_type
        ),
    )


def smfmac(spec, elem_a, elem_b=None):
    op, a, b, acc, form = spec

    def fragment(abi, elem):
        return VectorAlias(elem, abi.__dsl_size_of__() * 8 // elem.width)

    # Each nonzero in sparse A consumes two index bits in the lane's 32-bit index register.
    index_sets = 32 // (2 * a.__dsl_size_of__() * 8 // elem_a.width)
    return MatrixInstruction(
        form.api_name,
        normal=Ods(op, names={"src0": "a", "src1": "b", "vdst": "c", "src2": "index"}, types={"src0": a, "src1": b}),
        forced=Machine(form),
        args=(
            Arg("src0", fragment(a, elem_a)),
            Arg("src1", fragment(b, elem_b or elem_a)),
            Arg("vdst", acc),
            Arg("src2", Int32),
        ),
        imms=(
            Imm("cbsz", Int32, 0, values=range(4 if index_sets > 1 else 1)),
            Imm("abid", Int32, 0, values=range(index_sets)),
        ),
        result="=vdst",
        doc="Sparse matrix multiply-add with 2:4 compressed ``src0``, dense ``src1`` and per-lane sparsity metadata ``src2``.\n"
        "The hardware updates the registers holding ``vdst``. The ``out`` tensor receives the result.\n"
        "Use ``vdst=acc, out=acc`` for an in-place update. Keeping the old value live may require a copy.\n"
        "With ``cbsz=0``, ``abid`` selects the sparse index set. "
        "Nonzero ``cbsz`` uses the first set and requires ``abid=0``.",
    )
