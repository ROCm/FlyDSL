"""ISA text helpers for GFX9 / CDNA (gfx942, gfx950):
instruction classes for the timeline and register def/use parsing.

The trace decoder only knows the coarse categories of the trace format (SMEM, SALU, VMEM, LDS,
VALU, ...). For tuning we want the execution resources apart, so the class here is derived
from the mnemonic first and falls back to the decoder category.
"""

from __future__ import annotations

import re

# key, label, colour.  Order = legend order; the index is what the HTML stores per code line.
CLASSES = [
    ("MATRIX", "Matrix core (MFMA)", "#e6194b"),
    ("LDS", "LDS 读写 (ds_*)", "#3cb44b"),
    ("VMEM", "VMEM (buffer / global / flat)", "#911eb4"),
    ("VALU", "VALU", "#4363d8"),
    ("SALU", "SALU", "#9aa5b1"),
    ("SMEM", "SMEM (s_load)", "#008080"),
    ("WAIT", "s_waitcnt (计数器等待)", "#ffd21f"),
    ("SYNC", "s_barrier", "#f032e6"),
    ("BRANCH", "Branch", "#42d4f4"),
    ("MISC", "nop / endpgm / 其它", "#5b6470"),
]
CLASS_ID = {key: i for i, (key, _l, _c) in enumerate(CLASSES)}

# Decoder category (rocprofiler_thread_trace_decoder_inst_category_t) -> class, used when the
# mnemonic says nothing.
_DECODER_FALLBACK = {
    0: "MISC",
    1: "SMEM",
    2: "SALU",
    3: "VMEM",
    4: "VMEM",
    5: "LDS",
    6: "VALU",
    7: "BRANCH",
    8: "BRANCH",
    9: "MISC",
    10: "MISC",
    11: "MISC",
    12: "VMEM",
}
DECODER_CATEGORIES = [
    "NONE",
    "SMEM",
    "SALU",
    "VMEM",
    "FLAT",
    "LDS",
    "VALU",
    "JUMP",
    "NEXT",
    "IMMED",
    "CONTEXT",
    "MESSAGE",
    "BVH",
]
WAVE_STATES = ["EMPTY", "IDLE", "EXEC", "WAIT", "STALL"]

_MISC_S = (
    "s_nop",
    "s_endpgm",
    "s_code_end",
    "s_sleep",
    "s_setvskip",
    "s_sethalt",
    "s_setkill",
    "s_icache_inv",
    "s_ttracedata",
    "s_incperflevel",
    "s_decperflevel",
    "s_trap",
    "s_sendmsg",
    "s_set_gpr_idx",
    "s_endpgm_saved",
    "s_endpgm_ordered_ps_done",
    "s_wakeup",
    "s_denorm_mode",
    "s_round_mode",
    "s_clause",
)
_SMEM_S = (
    "s_load_",
    "s_buffer_load",
    "s_scratch_load",
    "s_store_",
    "s_buffer_store",
    "s_scratch_store",
    "s_dcache",
    "s_gl1_inv",
    "s_memtime",
    "s_memrealtime",
    "s_atc_probe",
)
_BRANCH_S = ("s_cbranch", "s_branch", "s_call", "s_setpc", "s_swappc", "s_rfe", "s_subvector_loop")


def mnemonic(isa: str) -> str:
    return isa.split(None, 1)[0] if isa and not isa.startswith(";") else ""


def is_wait(isa: str) -> bool:
    """An instruction the wave sits in until a condition holds: a counter wait or a barrier."""
    return mnemonic(isa).startswith(("s_waitcnt", "s_wait_", "s_barrier", "s_sleep"))


def classify(isa: str, decoder_cat: int = 0) -> str:
    m = mnemonic(isa)
    if not m:
        return "MISC"
    if m.startswith(("v_mfma", "v_smfma")):
        return "MATRIX"
    if m.startswith("ds_"):
        return "LDS"
    if m.startswith(("global_", "buffer_", "flat_", "scratch_", "image_")):
        return "VMEM"
    if m.startswith("v_"):
        return "MISC" if m == "v_nop" else "VALU"
    if m.startswith(("s_waitcnt", "s_wait_")):
        return "WAIT"
    if m.startswith("s_barrier"):
        return "SYNC"
    if m.startswith(_BRANCH_S):
        return "BRANCH"
    if m.startswith(_SMEM_S):
        return "SMEM"
    if m.startswith(_MISC_S):
        return "MISC"
    if m.startswith("s_"):
        return "SALU"
    return _DECODER_FALLBACK.get(decoder_cat, "MISC")


# ---------------------------------------------------------------------------------------------
# Register def/use
# ---------------------------------------------------------------------------------------------
# v3, v[58:65], a0, a[0:15], s3, s[0:1], ttmp7, vcc, scc, exec, m0
_REG = re.compile(
    r"\b(?:(?P<bank>ttmp|a|v|s)\[(?P<lo>\d+)(?::(?P<hi>\d+))?\]"
    r"|(?P<pfx>ttmp|a|v|s)(?P<n>\d+)\b"
    r"|(?P<flag>vcc_lo|vcc_hi|vcc|scc|exec_lo|exec_hi|exec|m0)\b)"
)
_COMMENT = re.compile(r"/\*.*?\*/")


def _regs(text: str) -> set[str]:
    out: set[str] = set()
    for m in _REG.finditer(text):
        if m.group("flag"):
            out.add(m.group("flag").split("_")[0])
        elif m.group("bank"):
            lo = int(m.group("lo"))
            hi = int(m.group("hi")) if m.group("hi") else lo
            if hi - lo > 512:
                hi = lo
            bank = m.group("bank")
            out.update(f"{bank}{i}" for i in range(lo, hi + 1))
        else:
            out.add(f"{m.group('pfx')}{m.group('n')}")
    return out


_NO_DST = (
    "global_store",
    "buffer_store",
    "flat_store",
    "scratch_store",
    "ds_write",
    "ds_wrap",
    "s_cbranch",
    "s_branch",
    "s_waitcnt",
    "s_wait_",
    "s_barrier",
    "s_nop",
    "s_endpgm",
    "s_code_end",
    "s_sleep",
    "s_sendmsg",
    "s_ttracedata",
    "s_setvskip",
    "s_sethalt",
    "s_setkill",
    "s_trap",
    "v_nop",
    "s_dcache",
    "s_icache",
    "s_gl1_inv",
    "s_set_gpr_idx",
    "s_setpc",
)
_CMP = re.compile(r"^(s_cmp|s_bitcmp|v_cmp)")
_SCC_WRITERS = (
    "s_add_",
    "s_sub_",
    "s_addc_",
    "s_subb_",
    "s_addk_",
    "s_and",
    "s_or",
    "s_xor",
    "s_nand",
    "s_nor",
    "s_xnor",
    "s_lshl",
    "s_lshr",
    "s_ashr",
    "s_bfe",
    "s_bfm",
    "s_min",
    "s_max",
    "s_abs",
    "s_not",
    "s_andn",
    "s_orn",
    "s_wqm",
    "s_quadmask",
    "s_bcnt",
    "s_absdiff",
    "s_lshl1_add",
    "s_lshl2_add",
    "s_lshl3_add",
    "s_lshl4_add",
)


def def_use(isa: str) -> tuple[set[str], set[str]]:
    """(written registers, read registers) of one disassembled instruction, best effort."""
    m = mnemonic(isa)
    if not m:
        return set(), set()
    body = _COMMENT.sub("", isa[len(m) :])
    defs: set[str] = set()
    uses: set[str] = set()
    ops = [o.strip() for o in body.split(",")]
    ops = [o for o in ops if o]
    if ops:
        if m.startswith(_NO_DST):
            for o in ops:
                uses |= _regs(o)
        elif _CMP.match(m):
            # v_cmp_* may name its mask destination first (vcc / sN); s_cmp writes scc
            first = _regs(ops[0])
            if m.startswith("v_cmp") and first and all(r.startswith(("vcc", "s", "exec")) for r in first):
                defs |= first
                ops = ops[1:]
            else:
                defs.add("scc" if m.startswith("s_") else "vcc")
            for o in ops:
                uses |= _regs(o)
        else:
            defs |= _regs(ops[0])
            rest = ops[1:]
            if "_co_" in m and rest:  # v_add_co_u32 v1, vcc, v2, v3: the carry out is written too
                defs |= _regs(rest[0])
                rest = rest[1:]
            for o in rest:
                uses |= _regs(o)
    if m.startswith(_SCC_WRITERS):
        defs.add("scc")
    if m.startswith(("s_addc_", "s_subb_", "s_cselect", "s_cmov")):
        uses.add("scc")
    if m.startswith("s_cbranch_scc"):
        uses.add("scc")
    if m.startswith("s_cbranch_vcc"):
        uses.add("vcc")
    if m.startswith("s_cbranch_exec"):
        uses.add("exec")
    if m.startswith("s_ttracedata") and not m.endswith("_imm"):
        uses.add("m0")
    return defs, uses
