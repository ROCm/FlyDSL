# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The cure of a pin overlap that only the widened place of a part makes.

A part of a wider value (a 64-bit element of a 128-bit load) placed alone is held by the compiler as words of
the whole register, which is placed whole. Its place can then cover another placed value although the places
asked for share no register. The cures tell the user to move one of the two, or to rebind a variable, and
neither ends it; the cure names the whole register and places it whole. The compile cases need no device.
"""

import re

import pytest

from flydsl.compiler import region_report as rr

_WHY = (
    " (the value is a part of a wider one: an element of a vector, the low half of a zero-extended index, a "
    "constant shared with a wider one, or a slot of register memory carried around a loop)"
)


def test_the_registers_of_a_pin_are_read_in_every_register_file():
    # The lock writes a placed register as it is and any other as a value, so a pin in an accumulation
    # register that is not read as placed changes the lock lines of every instruction that uses it.
    pins = [{"kind": "pin", "want": want, "got": want} for want in ("a0-a1", "v8", "s4-s5")]
    placed = rr._planned({"plan": pins[:1], "regions": [{"plan": pins[1:]}]})
    assert placed == frozenset({("a", 0), ("a", 1), ("v", 8), ("s", 4), ("s", 5)})


def _part(asked, words, whole, reg):
    return (
        f"[{asked} was asked for a 64-bit value, which the compiler holds as words {words} of the 128-bit register "
        f"%{reg}{_WHY}, so the whole register is asked to be at {whole}]"
    )


# A live-in placed at its listing's registers, the other live-in from another load (a lift of a decode loop).
_ONE_PART = (
    "plan: pin of %504 wants v166-v167, got v4-v5: overlap: v164-v167 and v164-v165 share a register and both "
    "values are live at once (VGPR budget 256): %504 (128 bits) '...' "
    + _part("v166-v167", "2-3", "v164-v167", 504)
    + " and %704 (64 bits) '...'"
)
# Two parts of two loads, each widened to the same whole place: LLVM reads them as two values of one variable.
_TWO_PARTS = (
    "plan: pin of %21 wants v164-v165, got v2-v3: overlap: v164-v167 and v164-v167 share a register and both "
    "values are live at once (VGPR budget 256): %21 (128 bits) '...' "
    + _part("v164-v165", "0-1", "v164-v167", 21)
    + " and %15 (128 bits) '...' "
    + _part("v166-v167", "2-3", "v164-v167", 15)
    + "; both are asked to be there, "
    "so they are two values of one placed variable, such as a slot of register memory that is written while its "
    "previous value is still in use, and one of them gets another register"
)


def _cure(line):
    [cured] = rr._cured([line], set())
    return cured[len(line.rstrip(".")) + 2 :]


def test_a_part_widened_over_another_value_is_cured_by_placing_the_whole_value():
    assert _cure(_ONE_PART) == (
        "fix: v166-v167 is words 2-3 of a 128-bit register that the compiler keeps whole at v164-v167, and that "
        "register, not the place asked for, shares a register with v164-v165. Make what the region reads at "
        "v164-v167 one 128-bit value and place it whole "
        "(`w = reg.rocdl.VGPR32[164:168](fx.Vector.from_elements([a, b]))`, the parts in the order of their "
        "registers), then read w[0], w[1] where the parts were read; or place the 128-bit value the part comes "
        "from whole at a place that shares no register with v164-v165."
    )


def test_two_parts_widened_to_one_place_are_not_cured_as_one_variable():
    cure = _cure(_TWO_PARTS)
    assert cure.startswith("fix: v164-v165 is words 0-1 of a 128-bit register that the compiler keeps whole at ")
    assert "shares a register with v166-v167. " in cure and "rebinding" not in cure


def test_a_part_asked_where_the_other_value_is_keeps_the_general_cures():
    # The places asked for share a register: the overlap is the user's, not the widening's.
    assert _cure(_ONE_PART.replace("v164-v165 share", "v166-v167 share")) == rr._KIND_CURES["overlap"]
    second = _part("v166-v167", "2-3", "v164-v167", 15)
    one_variable = _TWO_PARTS.replace(second, _part("v164-v165", "0-1", "v164-v167", 15))
    assert _cure(one_variable).startswith("fix: place the variable's value where it is read and again where it is")


# ---------------------------------------------------------------------------------------------------------------
# The cure applied once: the kernel written as the message says compiles with the place it asked for.


def _compiler():
    torch = pytest.importorskip("torch")
    import flydsl
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir._mlir_libs import _mlirDialectsFly
    from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH
    from flydsl.experimental import register_allocation as reg

    try:
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
        _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)
    except RuntimeError:
        pytest.skip("LLVM built without the fly-region-modes extension")
    return flydsl, flyc, fx, reg, torch


def _kernel(fx, flyc, reg, whole):
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import vector
    from flydsl.expr.utils.arith import _to_raw as raw

    def int_type(bits):
        return ir.IntegerType.get_signless(bits)

    def load128(A, at):
        # One 128-bit load: its two 64-bit elements are words 0-1 and 2-3 of one register.
        ptr = fx.rocdl.make_buffer_ptr(A, num_records_bytes=512 * 4)
        src = fx.make_view(ptr + at * 4, fx.make_layout(16, 1))
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy(128, 0), fx.Int8)
        regs = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
        fx.copy(atom, src, regs)
        return fx.memref_load_vec(regs)

    def element(q, i):
        return fx.Int64(vector.extract(vector.bitcast(ir.VectorType.get([2], int_type(64)), raw(q)), [], [i]))

    def word(v, i):
        one = vector.from_elements(ir.VectorType.get([1], int_type(64)), [raw(v)])
        return fx.Int32(vector.extract(vector.bitcast(ir.VectorType.get([2], int_type(32)), one), [], [i]))

    @flyc.kernel
    def k(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        q1 = load128(A, tid * 4)
        q2 = load128(A, tid * 4 + 256)
        a, b = element(q2, 0), element(q1, 1)
        if fx.const_expr(whole):
            w = reg.rocdl.VGPR32[164:168](fx.Vector.from_elements([a, b]))
            lo, hi = w[0], w[1]
        else:
            lo = reg.rocdl.VGPR32[164:166](a)
            hi = reg.rocdl.VGPR32[166:168](b)
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
        with fx.region("body", mode="manual", compiler="check", hazards="fix"):
            x = fx.rocdl.mir("V_ADD_U32_e64", word(lo, 0), word(hi, 1), 0, type=fx.Int32, out=reg.rocdl.VGPR32[30])
            y = fx.rocdl.mir("V_ADD_U32_e64", word(lo, 1), word(hi, 0), 0, type=fx.Int32, out=reg.rocdl.VGPR32[31])
        C[tid] = x + y + fx.Int32(vector.extract(raw(q1), [], [0]))

    return k


def _compile(kernel):
    _, flyc, fx, _, torch = _compiler()

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(512, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


@pytest.mark.l1b_target_dialect
@pytest.mark.rocm_lower
def test_following_the_cure_of_a_widened_overlap_removes_it(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    for switch in ("FLYDSL_REGION_MODE", "FLYDSL_REGION_LOCK", "FLYDSL_REGION_REPORT"):
        monkeypatch.delenv(switch, raising=False)
    flydsl, flyc, fx, reg, _ = _compiler()
    with pytest.raises(flydsl.RegionError) as failed:
        _compile(_kernel(fx, flyc, reg, whole=False))
    text = str(failed.value)
    # The head names the kernel's mode as the kernel's: the only region of this kernel is manual.
    assert re.search(r"^region check failed: kernel \S+  arch gfx942  .*  kernel mode auto  VGPR budget", text)
    overlaps = [line for line in text.splitlines() if ": overlap: " in line and ". fix: " in line]
    assert overlaps and all("rebinding" not in line for line in overlaps)
    assert "(`w = reg.rocdl.VGPR32[164:168](fx.Vector.from_elements([a, b]))`" in overlaps[0]
    # The kernel written as the cure says, with a and b the parts in the order of their registers.
    plan = list(_compile(_kernel(fx, flyc, reg, whole=True)).region_reports().values())[0]["plan"]
    assert {item["want"]: item["result"] for item in plan}["v164-v167"] == "honoured"
