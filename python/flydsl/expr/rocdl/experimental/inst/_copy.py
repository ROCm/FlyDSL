# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""CDNA memory instruction families. The architecture modules specify widths, types and opcodes."""

import warnings
from dataclasses import dataclass

from ....._mlir.dialects import llvm, vector
from ....._mlir.dialects.fly_rocdl import CopyOpCDNA4LdsReadTransposeType
from ....numeric import Int32
from ....typing import VectorAlias
from ....utils.arith import constant, unwrap
from ._core import ENUMS, Arg, CopyInstruction, Dtype, Imm, Instruction, Ir, MachineForm, Ods, Ptr
from ._machine import Machine, _emit

_AUX = Imm("aux", "cpol_gfx942", 0)
_UNSWIZZLED_AUX = Imm("aux", _AUX.kind, 0, flags=("sc0", "nt", "sc1"))
_CPOL = ENUMS[_AUX.kind][2]
_BUFFER_OFFSET = Imm("offset", default=0, values=range(1 << 12), force_only=True)
_GLOBAL_OFFSET = Imm("offset", default=0, values=range(-4096, 4096), force_only=True)
_DS_OFFSET = Imm("offset", default=0, values=range(1 << 16), force_only=True)
_BUFFER_ADDRESS = (Arg("srsrc", Ptr.BUFFER), Arg("vaddr", Int32), Arg("soffset", Int32, default=0))
_BUFFER_NAMES = {"srsrc": "rsrc", "vaddr": "offset"}
_LDS = Arg("addr", Ptr.LDS)
_GLOBAL = Arg("vaddr", Ptr.GLOBAL)


def _buffer(form, data="vdata_in"):
    def cpol(call):
        policy = call.imms["aux"] & ~_CPOL["swz"]
        if form.load and form.store:
            policy |= _CPOL["sc0"]  # Request the old value for a returning atomic.
        return policy

    def swz(call):
        return int(bool(call.imms["aux"] & _CPOL["swz"]))

    return Machine(form, {"vdata_in": data, "cpol": cpol, "swz": swz})


def buffer_load(form, native):
    return Instruction(
        form.api_name,
        normal=Ods("rocdl.raw.ptr.buffer.load", names=_BUFFER_NAMES),
        forced=_buffer(form),
        legacy_names=_BUFFER_NAMES.values(),
        args=_BUFFER_ADDRESS,
        imms=(_AUX, _BUFFER_OFFSET),
        result=Dtype(native),
        doc=f"Load {form.access_bytes} bytes per lane from ``srsrc + vaddr + soffset + offset``. Out-of-range lanes read 0.",
        sched="vmem_read",
    )


def buffer_store(form, native):
    return Instruction(
        form.api_name,
        normal=Ods("rocdl.raw.ptr.buffer.store", names=_BUFFER_NAMES),
        forced=_buffer(form),
        legacy_names=("vdata", *_BUFFER_NAMES.values()),
        args=(Arg("vdata", native), *_BUFFER_ADDRESS),
        imms=(_AUX, _BUFFER_OFFSET),
        doc="Store ``vdata`` to ``srsrc + vaddr + soffset + offset``. Out-of-range lanes are dropped.",
        sched="vmem_write",
    )


def global_load(form, native):
    alignment = min(4, form.access_bytes)
    return Instruction(
        form.api_name,
        normal=Ir("llvm.load", lambda call: llvm.load(call.result_type, call.operand("vaddr"), alignment=alignment)),
        forced=Machine(form, {"cpol": 0}),
        args=(_GLOBAL,),
        imms=(_GLOBAL_OFFSET,),
        result=Dtype(native),
        sched="vmem_read",
        doc=f"Load {form.access_bytes} bytes at a global pointer aligned to {alignment} bytes. "
        "In normal mode a wave-uniform address can select a scalar load.",
    )


def global_store(form, native):
    alignment = min(4, form.access_bytes)
    return Instruction(
        form.api_name,
        normal=Ir(
            "llvm.store", lambda call: llvm.store(call.operand("vdata"), call.operand("vaddr"), alignment=alignment)
        ),
        forced=Machine(form, {"cpol": 0}),
        args=(Arg("vdata", native), _GLOBAL),
        imms=(_GLOBAL_OFFSET,),
        sched="vmem_write",
        doc=f"Store {form.access_bytes} bytes at a global pointer aligned to {alignment} bytes.",
    )


def buffer_atomic(form, op, data):
    return Instruction(
        form.api_name,
        normal=Ods(f"rocdl.raw.ptr.buffer.atomic.{op}", names={**_BUFFER_NAMES, "vdata_in": "vdata"}),
        forced=_buffer(form),
        legacy_names=("vdata", *_BUFFER_NAMES.values()),
        args=(Arg("vdata_in", data), *_BUFFER_ADDRESS),
        imms=(_UNSWIZZLED_AUX, _BUFFER_OFFSET),
        result="=vdata_in",
        doc=f"Atomic {op} at ``srsrc + vaddr + soffset + offset``. Returns the previous memory value.",
        sched="vmem_read|vmem_write",
    )


def buffer_cmpswap(form, data):
    def pair(call):
        return vector.from_elements(VectorAlias(data, 2).ir_type, [call.operand("src"), call.operand("cmp")])

    return Instruction(
        form.api_name,
        normal=Ods("rocdl.raw.ptr.buffer.atomic.cmpswap", names=_BUFFER_NAMES),
        forced=_buffer(form, pair),
        legacy_names=("src", "cmp", *_BUFFER_NAMES.values()),
        args=(Arg("src", data), Arg("cmp", like="src"), *_BUFFER_ADDRESS),
        imms=(_UNSWIZZLED_AUX, _BUFFER_OFFSET),
        result="=src",
        doc="Store ``src`` where memory equals ``cmp``. Returns the previous value.",
        sched="vmem_read|vmem_write",
    )


def s_buffer_load(form, native):
    def cpol(call):
        policy = call.imms["aux"]
        if policy & ~_CPOL["sc0"]:
            warnings.warn(f"{form.api_name} can only encode sc0. Ignoring other cache hints.", stacklevel=4)
        return policy & _CPOL["sc0"]

    return Instruction(
        form.api_name,
        normal=Ods("rocdl.ptr.s.buffer.load", names={"sbase": "rsrc", "soffset": "offset"}),
        forced=Machine(form, {"cpol": cpol}),
        legacy_names=("rsrc", "offset"),
        args=(Arg("sbase", Ptr.BUFFER), Arg("soffset", Int32)),
        imms=(_UNSWIZZLED_AUX,),
        result=Dtype(native),
        doc="Scalar load from ``sbase + soffset``. Both operands must be wave-uniform. "
        "Only the sc0 cache flag has an encoding.",
    )


@dataclass(frozen=True, slots=True)
class _LdsDma:
    """Use LLVM's native width-selecting DMA intrinsic to set M0 and track both memory accesses."""

    forms: tuple[MachineForm, ...]
    selects_address_mode = True

    @property
    def form(self):
        return self.forms[0]

    def __call__(self, call):
        def imm(name):
            return unwrap(constant(call.imms[name], type=Int32.ir_type))

        if "srsrc" in call.args:
            operands = [
                call.operand("srsrc"),
                call.operand("lds_ptr"),
                imm("size"),
                call.operand("vaddr"),
                call.operand("soffset"),
            ]
        else:
            operands = [call.operand("global_ptr"), call.operand("lds_ptr"), imm("size")]
        _emit(
            self.form, [*operands, imm("offset"), imm("aux")], None, [call.imms[k] for k in ("size", "offset", "aux")]
        )


def lds_dma(forms):
    form = forms[0]
    n = form.access_bytes
    stride = 4 if n <= 4 else 16
    if form.api_name.startswith("BUFFER_"):
        aux = _AUX
        offset = _BUFFER_OFFSET.values
        src = "srsrc + vaddr + soffset"
        args = (_BUFFER_ADDRESS[0], Arg("lds_ptr", Ptr.LDS), *_BUFFER_ADDRESS[1:])
        normal = Ods(
            "rocdl.raw.ptr.buffer.load.async.lds",
            names={"srsrc": "rsrc", "vaddr": "voffset"},
            operands=("size", "offset"),
        )
    else:
        aux = _UNSWIZZLED_AUX
        offset = _GLOBAL_OFFSET.values
        src = "global_ptr"
        args = (Arg("global_ptr", Ptr.GLOBAL), Arg("lds_ptr", Ptr.LDS))
        normal = Ods("rocdl.global.load.async.lds")
    return Instruction(
        form.api_name,
        normal=normal,
        forced=_LdsDma(forms),
        legacy_names=("rsrc", "lds_ptr", "voffset") if form.api_name.startswith("BUFFER_") else (),
        args=args,
        imms=(Imm("size", fixed=n), Imm("offset", Int32, 0, values=offset), aux),
        doc=f"Each lane asynchronously reads {n} bytes from ``{src} + offset`` and writes to "
        f"``lds_ptr + offset + lane * {stride}``. Reserve {stride} bytes per lane in LDS, including padding. "
        "``lds_ptr`` must be wave-uniform. Track completion with ``ASYNCMARK()`` / ``WAIT_ASYNCMARK(count=n)``.",
        sched="ldsdma",
    )


def _ds(form):
    return Machine(form, {"gds": 0})


def ds_read(form, mem, extend_to=None):
    size = form.access_bytes

    def build(call):
        value = llvm.load(mem.ir_type, call.operand("addr"), alignment=16 if size == 12 else size)
        if extend_to is None:
            return value
        extend = llvm.sext if extend_to.signed else llvm.zext
        return extend(call.result_type, value)

    return Instruction(
        form.api_name,
        normal=Ir("llvm.load", build),
        forced=_ds(form),
        legacy_names=("ptr",),
        args=(_LDS,),
        imms=(_DS_OFFSET,),
        result=extend_to if extend_to is not None else Dtype(mem),
        doc=f"Load {size} bytes per lane from LDS at ``addr``" + (", extended to 32 bits." if extend_to else "."),
        sched="ds_read",
    )


def ds_write(form, data):
    size = form.access_bytes

    def build(call):
        llvm.store(call.operand("data0"), call.operand("addr"), alignment=16 if size == 12 else size)

    return Instruction(
        form.api_name,
        normal=Ir("llvm.store", build),
        forced=_ds(form),
        legacy_names=("vdata", "ptr"),
        args=(Arg("data0", data), _LDS),
        imms=(_DS_OFFSET,),
        doc=f"Store {size} bytes per lane (``data0``) to LDS at ``addr``.",
        sched="ds_write",
    )


def ds_atomic(form, bin_op, data):
    def build(call):
        return llvm.atomicrmw(
            bin_op,
            call.operand("addr"),
            call.operand("data0"),
            llvm.AtomicOrdering.monotonic,
            syncscope="workgroup",
            alignment=form.access_bytes,
        )

    return Instruction(
        form.api_name,
        normal=Ir("llvm.atomicrmw", build),
        forced=_ds(form),
        legacy_names=("vdata", "ptr"),
        args=(Arg("data0", data), _LDS),
        imms=(_DS_OFFSET,),
        result="=data0" if form.outputs else None,
        doc=f"Atomic {bin_op.name.strip('_')} of ``data0`` into LDS at ``addr``."
        + (" Returns the previous value." if form.outputs else ""),
        sched="ds_read|ds_write",
    )


def ds_cmpst(form, data):
    def build(call):
        order = llvm.AtomicOrdering.monotonic
        pair = llvm.cmpxchg(
            call.operand("addr"),
            call.operand("data0"),
            call.operand("data1"),
            order,
            order,
            syncscope="workgroup",
            alignment=form.access_bytes,
        )
        return llvm.extractvalue(call.result_type, pair, [0])

    return Instruction(
        form.api_name,
        normal=Ir("llvm.cmpxchg", build),
        forced=_ds(form),
        legacy_names=("src", "cmp", "ptr"),
        args=(Arg("data1", data), Arg("data0", like="data1"), _LDS),
        imms=(_DS_OFFSET,),
        result="=data1",
        doc="In LDS at ``addr`` store ``data1`` if memory equals ``data0``. Returns the previous value.",
        sched="ds_read|ds_write",
    )


def ds_read_tr(form, granularity, native):
    bits = form.access_bytes * 8
    return CopyInstruction(
        form.api_name,
        normal=Ods(f"rocdl.ds.read.tr{granularity}.b{bits}", names={"addr": "ptr"}),
        forced=_ds(form),
        legacy_names=("ptr",),
        args=(_LDS,),
        imms=(_DS_OFFSET,),
        result=Dtype(native),
        doc=f"Transposing LDS read of {bits} bits per lane in {granularity}-bit elements.",
        copy_op=lambda: CopyOpCDNA4LdsReadTransposeType.get(granularity, bits),
        val_bits=granularity,
        sched="ds_read",
    )
