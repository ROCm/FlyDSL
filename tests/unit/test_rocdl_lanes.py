# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Lane masks, EXEC and inactive lanes: ``fx.rocdl.lane_in_mask``, ``exec_mask``, ``strict_wwm``,
``set_inactive``, ``writelane`` (provisional names).

The device tests are the assembly patterns these functions express: a block run on the lanes of a 64-bit
mask, EXEC read as a value, and reads of lanes that are off which rely on what those lanes held. Each of the
latter has a control that shows what happens without the function (gfx942, wave64).
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import func

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.l1b_target_dialect, pytest.mark.rocm_lower]

_needs_device = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm not available")
R = fx.rocdl


@pytest.fixture(autouse=True)
def _gfx942_fresh_cache(monkeypatch, tmp_path):
    if not torch.cuda.is_available():
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))


def _emit(build_fn, arg_types=("i64", "i32")):
    """The IR text of a function whose body is ``build_fn(*args)``."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            f = func.FuncOp("test", ir.FunctionType.get([ir.Type.parse(t) for t in arg_types], []))
            with ir.InsertionPoint(f.add_entry_block()):
                build_fn(*f.entry_block.arguments)
                func.ReturnOp([])
        module.operation.verify()
        return str(module)


class TestEmission:
    def test_a_64_bit_mask_is_an_inverse_ballot(self, monkeypatch):
        seen = []
        text = _emit(lambda m, x: seen.append(R.lane_in_mask(fx.Int64(m))))
        assert '"llvm.amdgcn.inverse.ballot.i64"' in text
        assert isinstance(seen[0], fx.Boolean)

    def test_the_two_words_of_an_sgpr_pair_are_one_mask(self):
        def build(m, x):
            words = fx.Vector.from_elements([fx.Int32(x), fx.Int32(x)], fx.Int32)
            R.lane_in_mask(words)

        text = _emit(build)
        assert "llvm.bitcast" in text and "vector<2xi32> to i64" in text
        assert '"llvm.amdgcn.inverse.ballot.i64"' in text

    def test_a_python_int_is_a_constant_mask_of_the_wave(self):
        text = _emit(lambda m, x: R.lane_in_mask(0xFFFF_0000_0000_FFFF))
        assert "-281474976645121 : i64" in text  # 0xFFFF00000000FFFF as a signed i64

    def test_a_per_lane_boolean_is_its_own_mask(self):
        seen = []

        def build(m, x):
            b = fx.Int32(x) < 5
            seen.append((b, R.lane_in_mask(b)))

        text = _emit(build)
        assert seen[0][0] is seen[0][1]
        assert "inverse.ballot" not in text

    @pytest.mark.parametrize("mask", [True, 1.5])
    def test_no_mask(self, mask):
        with pytest.raises(TypeError):
            _emit(lambda m, x: R.lane_in_mask(mask))

    def test_exec_is_a_ballot_of_true(self):
        seen = []
        text = _emit(lambda m, x: seen.append(R.exec_mask()))
        assert '"llvm.amdgcn.ballot.i64"' in text
        assert isinstance(seen[0], fx.Int64)

    def test_whole_wave_functions_keep_the_type(self):
        seen = []

        def build(m, x):
            v = fx.Int32(x)
            seen.append(R.strict_wwm(R.set_inactive(v, 0)))
            seen.append(R.writelane(7, 3, v))
            seen.append(R.strict_wwm(fx.Float32(1.0)))

        text = _emit(build)
        for name in ("strict.wwm.i32", "set.inactive.i32", "writelane.i32", "strict.wwm.f32"):
            assert f'"llvm.amdgcn.{name}"' in text
        assert [type(v) for v in seen] == [fx.Int32, fx.Int32, fx.Float32]

    def test_set_inactive_needs_one_type(self):
        with pytest.raises(TypeError, match="set_inactive: inactive has type i64, value i32"):
            _emit(lambda m, x: R.set_inactive(fx.Int32(x), fx.Int64(m)))


def _run(kernel, n_out=128):
    @flyc.jit
    def launch(C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    out = torch.full((n_out,), -1, dtype=torch.int32, device="cuda")
    launch(flyc.from_c_void_p(fx.Int32, out.data_ptr()))
    torch.cuda.synchronize()
    return out.tolist()


def _mask_kernel(kind):
    @flyc.kernel
    def kernel(C: fx.Pointer):
        tid = fx.Int32(fx.thread_idx.x)
        # v_cmp_gt_u32_e64 s[..], 40, v0: the mask of lanes 0..39 in an SGPR pair
        m = R.mir("V_CMP_GT_U32_e64", 40, tid, type=fx.Int64)
        if fx.const_expr(kind == "sgpr_pair"):
            if R.lane_in_mask(m):
                C[tid] = tid
        if fx.const_expr(kind == "two_words"):
            if R.lane_in_mask(fx.Vector.from_elements([fx.Int32(m), fx.Int32(m >> 32)], fx.Int32)):
                C[tid] = tid
        if fx.const_expr(kind == "inverted"):  # control: the other lanes
            if R.lane_in_mask(~m):
                C[tid] = tid
        if fx.const_expr(kind == "constant"):
            if R.lane_in_mask(0xFF00_0000_0000_FF00):
                C[tid] = tid
        if fx.const_expr(kind == "first_n"):  # s_bfm_b64 exec, 20, 0
            if R.lane_in_mask(R.mir("S_BFM_B64", 20, 0, type=fx.Int64)):
                C[tid] = tid
        if fx.const_expr(kind == "nested"):  # EXEC & mask: lanes 32..47 of the mask are off already
            if tid < 32:
                if R.lane_in_mask(0x0000_FFFF_0000_FFFF):
                    C[tid] = tid

    return kernel


@_needs_device
@pytest.mark.parametrize(
    "kind, lanes",
    [
        ("sgpr_pair", range(40)),
        ("two_words", range(40)),
        ("inverted", range(40, 64)),
        ("constant", [*range(8, 16), *range(56, 64)]),
        ("first_n", range(20)),
        ("nested", range(16)),
    ],
)
def test_a_block_runs_on_the_lanes_of_the_mask(kind, lanes):
    out = _run(_mask_kernel(kind), 64)
    assert out == [t if t in set(lanes) else -1 for t in range(64)]


@flyc.kernel
def _exec_kernel(C: fx.Pointer):
    tid = fx.Int32(fx.thread_idx.x)
    if tid < 40:
        e = R.exec_mask()
        C[tid * 2] = fx.Int32(e)
        C[tid * 2 + 1] = fx.Int32(e >> 32)


@_needs_device
def test_exec_mask_reads_the_lanes_that_are_on():
    out = _run(_exec_kernel)
    assert out[:80] == [-1, 0xFF] * 40  # lanes 0..39
    assert out[80:] == [-1] * 48


def _inactive_read_kernel(kept):
    @flyc.kernel
    def kernel(C: fx.Pointer):
        tid = fx.Int32(fx.thread_idx.x)
        old = tid + 100  # v1 on every lane, before the branch
        if tid < 32:
            new = tid * 2  # v1 on lanes 0..31; lane 40 is off and its v1 still holds 140
            value = R.set_inactive(new, old) if fx.const_expr(kept) else new
            # v_readlane_b32 s0, v1, 40
            C[tid] = R.strict_wwm(fx.Int32(R.readlane(fx.Int32.ir_type, value, 40)))

    return kernel


@_needs_device
def test_readlane_of_a_lane_that_is_off_reads_what_it_held():
    assert _run(_inactive_read_kernel(kept=True), 64) == [140] * 32 + [-1] * 32
    # control: without set_inactive, whole-wave mode recomputes the lane, 40 * 2
    assert _run(_inactive_read_kernel(kept=False), 64) == [80] * 32 + [-1] * 32


def _dpp_kernel(whole_wave):
    @flyc.kernel
    def kernel(C: fx.Pointer):
        tid = fx.Int32(fx.thread_idx.x)
        old = tid + 1000
        if tid % 2 == 0:
            x = tid * 2
            if fx.const_expr(whole_wave):
                src = R.set_inactive(x, old)
            else:
                src = x
            # v_mov_b32_dpp v2, v1 row_shr:1 bound_ctrl:0 (asm spelling), the odd lanes off
            moved = fx.Int32(
                R.update_dpp(fx.Int32.ir_type, fx.Int32(0).ir_value(), src.ir_value(), 0x111, 0xF, 0xF, True)
            )
            C[tid] = R.strict_wwm(moved) if fx.const_expr(whole_wave) else moved

    return kernel


@_needs_device
def test_dpp_reads_the_value_a_lane_that_is_off_held():
    # lane 2k reads lane 2k-1 (off): its value before the branch; the first lane of a row reads 0 (bound_ctrl)
    want = [(0 if t % 16 == 0 else 1000 + t - 1) if t % 2 == 0 else -1 for t in range(64)]
    assert _run(_dpp_kernel(whole_wave=True), 64) == want
    # control: outside whole-wave mode a lane that is off is no DPP source; bound_ctrl gives 0
    assert _run(_dpp_kernel(whole_wave=False), 64) == [0 if t % 2 == 0 else -1 for t in range(64)]


@flyc.kernel
def _writelane_kernel(C: fx.Pointer):
    tid = fx.Int32(fx.thread_idx.x)
    old = tid + 100
    if tid < 32:
        # v_writelane_b32 v1, s0, 40 with lane 40 off, then v_readlane_b32 of lanes 40 and 41
        w = R.writelane(7777, 40, R.set_inactive(tid * 2, old))
        C[tid * 2] = R.strict_wwm(fx.Int32(R.readlane(fx.Int32.ir_type, w, 40)))
        C[tid * 2 + 1] = R.strict_wwm(fx.Int32(R.readlane(fx.Int32.ir_type, w, 41)))


@_needs_device
def test_writelane_writes_a_lane_that_is_off():
    assert _run(_writelane_kernel) == [7777, 141] * 32 + [-1] * 64
