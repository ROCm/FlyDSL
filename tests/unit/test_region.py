# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Region scheduling, report isolation and gfx1250 GEMM correctness."""

import json
import re
import runpy
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir._mlir_libs import _mlirDialectsFly
from flydsl.compiler import jit_function
from flydsl.compiler.backends.rocm import REGION_MODES_LLVM_SWITCH
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.rocm_lower


@pytest.fixture(scope="module", autouse=True)
def _require_region_modes():
    try:
        previous = _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, False)
    except RuntimeError as exc:
        if "Unknown LLVM option" not in str(exc):
            raise
        pytest.skip("LLVM built without the fly-region-modes extension")
    _mlirDialectsFly.set_llvm_option_bool(REGION_MODES_LLVM_SWITCH, previous)


@pytest.fixture(autouse=True)
def _isolate_compile(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    monkeypatch.delenv("FLYDSL_REGION_MODE", raising=False)
    monkeypatch.delenv("FLYDSL_REGION_REPORT", raising=False)


def _report(compiled):
    (report,) = compiled.region_reports().values()
    return report


def _launch(kernel):
    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _compile(launch, compiler=flyc.compile):
    buf = torch.zeros(256, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return compiler(launch, ptr, ptr, compile_only=True)


def _two_reads(apart, waits=False):
    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with ScheduleRegion("hot", mode="manual"):
            a, b = A[tid], A[tid + apart]
            if fx.const_expr(waits):
                fx.rocdl.s_waitcnt(vmcnt=0)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
            C[tid] = a + b

    return _launch(kernel)


@pytest.mark.l1b_target_dialect
@pytest.mark.parametrize("mode", ["auto", "manual"])
def test_schedule_region_nesting(mode):
    with pytest.raises(TypeError):
        ScheduleRegion("hot", force=True)

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        named = ScheduleRegion(name="hot", mode=mode)
        inst = ScheduleRegion(force=True)
        with inst:
            with pytest.raises(RuntimeError, match="cannot be nested"), named:
                pass
        with named:
            with pytest.raises(RuntimeError, match="cannot be nested"), inst:
                pass
            C[0] = A[0]

    assert _report(_compile(_launch(kernel)))["regions"][0]["mode"] == mode


@pytest.mark.l1b_target_dialect
def test_region_hint_is_per_compile(monkeypatch):
    launch = _two_reads(64)

    def mode(compiler=flyc.compile):
        return _report(_compile(launch, compiler))["regions"][0]["mode"]

    assert mode() == "manual"
    assert mode(flyc.compile[{"region_mode": "*=auto"}]) == "auto"
    assert mode() == "manual"
    monkeypatch.setenv("FLYDSL_REGION_MODE", "*=auto")
    assert mode(flyc.compile[{"region_mode": "hot=manual"}]) == "auto"


@pytest.mark.l1b_target_dialect
def test_manual_kernel_warns_for_unscoped_lds_load(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator()
        a = fx.recast_iter(fx.Int32, lds.allocate(512, alignment=16).peek().ptr)
        b = fx.recast_iter(fx.Int32, lds.allocate(512, alignment=16).peek().ptr)
        b[tid] = tid
        # Integer address arithmetic removes the alias scope of the first LDS variable.
        addr = fx.Int64(fx.Int32(fx.ptrtoint(a)) + 16)
        ptr = fx.inttoptr(fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16), addr)
        fx.rocdl.raw_ptr_buffer_load_lds(fx.rocdl.cdna3.make_buffer_rsrc(A), ptr.llvm_ptr, 4, tid * 4, 0, 0, 0)
        fx.gpu.barrier()
        C[tid] = a[tid + 4] + b[(tid + 1) % 64]

    with pytest.warns(flydsl.RegionWarning, match="no alias scope"):
        _compile(_launch(kernel))


@pytest.mark.l1b_target_dialect
def test_mode_override_and_cached_report(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "1")
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))
    launch = _two_reads(64)
    manual = _compile(launch)
    (hot,) = _report(manual)["regions"]
    assert (hot["mode"], hot["order"]["result"]) == ("manual", "ok")
    assert hot["listing"]
    hot["listing"].clear()
    assert _report(manual)["regions"][0]["listing"]

    (saved,) = (tmp_path / "reports").glob("*.regions.json")
    expected = json.loads(saved.read_text())
    monkeypatch.setenv("FLYDSL_REGION_MODE", "hot=auto")
    (auto,) = _report(_compile(launch))["regions"]
    assert (auto["mode"], auto["order"]["result"]) == ("auto", "unchecked")
    assert json.loads(saved.read_text()) != expected

    # A memory cache hit must restore the manual report overwritten by the auto build.
    monkeypatch.delenv("FLYDSL_REGION_MODE")
    monkeypatch.setattr(jit_function.MlirCompiler, "compile", lambda *a, **kw: pytest.fail("unexpected recompile"))
    assert _report(_compile(launch)) == _report(manual)
    assert json.loads(saved.read_text()) == expected


@pytest.mark.l1b_target_dialect
def test_merged_buffer_load_fails_and_exports_violation(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_REGION_REPORT", str(tmp_path / "reports"))

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        buf = fx.rocdl.make_buffer_ptr(A)
        with ScheduleRegion("hot", mode="manual"):
            x = fx.rocdl.s_buffer_load(buf, 0)
            y = fx.rocdl.s_buffer_load(buf, 0)
            C[tid] = x + tid
            C[tid + 64] = y + 1

    with pytest.raises(flydsl.RegionError, match=r"removed: 'rocdl\.ptr\.s\.buffer\.load'"):
        _compile(_launch(kernel))
    (saved,) = (tmp_path / "reports").glob("*.regions.json")
    report = json.loads(saved.read_text())
    (hot,) = report["regions"]
    assert report["status"] == hot["status"] == "violation"
    assert [v["check"] for v in hot["violations"]] == ["removed"]

    # Even an older report with a stale top-level status must be rejected.
    report["status"] = "ok"
    symbol = report["kernel"]
    info = {"mode": report["kernel_mode"], "regions": [dict(hot, file=None)]}
    assert not jit_function._accept_cached_region_reports({symbol: report}, {symbol: info})


@pytest.mark.l1b_target_dialect
def test_concurrent_compiles_keep_separate_reports(monkeypatch):
    run_pipeline = jit_function._run_pipeline
    ready = threading.Barrier(2)
    main = threading.current_thread()

    def scheduled(*args, **kwargs):
        # Both compiles have prepared their options. Finish the valid one first.
        ready.wait(timeout=60)
        if threading.current_thread() is main:
            valid.result(timeout=60)
        return run_pipeline(*args, **kwargs)

    monkeypatch.setattr(jit_function, "_run_pipeline", scheduled)
    with ThreadPoolExecutor(max_workers=1) as pool:
        valid = pool.submit(_compile, _two_reads(64))
        with pytest.raises(flydsl.RegionError, match="removed"):
            _compile(_two_reads(0))
        (hot,) = _report(valid.result())["regions"]
        assert sum(i["asm"].startswith("global_load") for i in hot["listing"]) == 2


@pytest.mark.l1b_target_dialect
def test_two_adjacent_waits_are_both_kept():
    (hot,) = _report(_compile(_two_reads(64, waits=True)))["regions"]
    assert hot["status"] == "ok", hot
    loads = [rec["pos"] for rec in hot["listing"] if rec["asm"].startswith("global_load")]
    assert len(loads) == 2, hot["listing"]
    waits = [(p["asm"], p["origin"]) for p in hot["added_lines"] if p["after_pos"] >= loads[-1]]
    assert waits == [("s_waitcnt vmcnt(0)", "author"), ("s_waitcnt lgkmcnt(0)", "author")]


def _check_stage(ops, stage, prefetch, example):
    """Verify the placed registers and the four K steps of each accumulator."""
    vgpr_a, vgpr_b, vgpr_copy_a = example["VGPR_A"], example["VGPR_B"], example["VGPR_COPY_A"]
    reads, loads, writes = [], [], []
    read_at, load_at, write_at = [], [], []
    mfmas = 0
    next_k = {(m, n): 0 for m in range(8) for n in range(2)}
    for asm in ops:
        regs = [int(x) for x in re.findall(r"v\[(\d+):", asm)]
        if asm.startswith("ds_read_b128"):
            read_at.append(mfmas)
            reads.append(regs[0])
        elif asm.startswith("buffer_load_"):
            load_at.append(mfmas)
            loads.append(regs[0])
        elif asm.startswith("ds_write_b128"):
            write_at.append(mfmas)
            writes.append(regs[0])
        elif asm.startswith("v_mfma_"):
            mfmas += 1
            # Each LDS read fills four registers, enough for two MFMA inputs.
            a, b = regs[1:3]
            assert a - a % 4 in reads, asm
            m, ka = divmod(a - vgpr_a, 8)
            n, kb = divmod(b - vgpr_b - 16 * stage, 8)
            assert ka == kb == 2 * next_k[m, n], asm
            next_k[m, n] += 1

    # Count preceding MFMAs so moving a memory op across one cannot go unnoticed.
    assert read_at == [0, 0, 2, *range(3, 52, 4)]
    assert load_at == (list(range(5, 34, 4)) if prefetch else [])
    assert write_at == [45, 49, 53, 57]
    assert all(k == 4 for k in next_k.values())
    assert sorted(reads) == [vgpr_a + 4 * i for i in range(16)]
    assert writes == [vgpr_copy_a + 4 * i for i in range(4)]
    next_b = vgpr_b + 16 * (1 - stage)
    expected_loads = writes + [next_b + i for i in (0, 8, 4, 12)] if prefetch else []
    assert loads == expected_loads
    assert ops[-8].startswith("s_barrier")  # Seven MFMAs follow the barrier.


def _check_listing(region, prefetch_last, example):
    assert all(wait["origin"] == "compiler" for wait in region["added_lines"])
    prefixes = ("ds_read_b128", "ds_write_b128", "buffer_load_", "v_mfma_", "s_barrier")
    ops = [inst["asm"] for inst in region["listing"] if inst["asm"].startswith(prefixes)]
    # Each stage has 64 MFMAs, 16 reads, 4 writes, one barrier and optionally 8 loads.
    assert len(ops) == 93 + (93 if prefetch_last else 85)
    _check_stage(ops[:93], 0, True, example)
    _check_stage(ops[93:], 1, prefetch_last, example)


@pytest.mark.l1b_target_dialect
def test_gfx950_gemm_hot_loop(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx950")
    examples = Path(__file__).resolve().parents[2] / "examples" / "experimental" / "region_modes"
    example = runpy.run_path(str(examples / "02-gemm_hot_loop.py"))
    hot, tail = _report(example["compile_demo"]())["regions"]
    _check_listing(hot, True, example)
    _check_listing(tail, False, example)


@pytest.mark.parametrize("manual_kernel", [False, True])
@pytest.mark.l1b_target_dialect
def test_gfx1250_lane_branch_in_manual_region(monkeypatch, manual_kernel):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1250")
    if manual_kernel:
        monkeypatch.setenv("FLYDSL_REGION_MODE", "manual")

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        with ScheduleRegion("hot", mode="manual"):
            value = A[tid]
            if tid < 16:
                C[tid] = value + 1

    report = _report(_compile(_launch(kernel)))
    assert report["kernel_mode"] == ("manual" if manual_kernel else "auto")
    parts = [r for r in report["regions"] if r.get("name") == "hot"]
    assert parts and all(r["mode"] == "manual" and r["status"] == "ok" for r in parts)
    ops = [i["asm"].split()[0] for r in parts for i in r["listing"]]
    assert [op for op in ops if op.startswith("global_")] == ["global_load_b32", "global_store_b32"]


def _gfx1250_gemm(mode):
    """Compute a 16 x 16 BF16 tile in two WMMA steps on one wave."""

    @flyc.kernel(known_block_size=[32, 1, 1])
    def gemm(a: fx.Tensor, b: fx.Tensor, c: fx.Tensor):
        lane = fx.thread_idx.x
        row, half = lane % 16, lane // 16
        lds = fx.SharedAllocator()

        def stage(src):
            # One 16 x 64 BF16 tile per operand. Keep the single K tile as the rest mode.
            ptr = fx.recast_iter(fx.BFloat16, lds.allocate(16 * 64 * 2, alignment=16).peek().ptr)
            layout = fx.make_layout((16, 64), (64, 1))
            g = fx.make_view(fx.get_iter(src), layout)
            atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(fx.rocdl.TensorLoad(), g, layout, (16, 64), num_warps=1)
            block = fx.zipped_divide(coord, (16, 64))[None, (0, None)]
            s = fx.make_view(ptr, fx.make_layout(((16, 64), 1), ((64, 1), 1024)))
            dst, source = fx.rocdl.cdna5.tdm_partition(atom, 0, fx.make_layout(1, 1), s, block)
            fx.copy(atom, source[None, 0], dst[None, 0])
            return ptr

        sa, sb = stage(a), stage(b)
        fx.rocdl.s_wait_tensorcnt(0)
        fx.barrier()

        def fragment(ptr, k):
            # Each half-wave takes eight BF16s from each half of a 32-element row segment.
            p = ptr + (row * 64 + k + half * 8)
            chunk = fx.Vector.make_type(8, fx.BFloat16)
            lo = fx.ptr_load(p, result_type=chunk)
            hi = fx.ptr_load(p + 16, result_type=chunk)
            frag = fx.make_rmem_tensor(16, fx.BFloat16)
            frag.store(lo.shuffle(hi, list(range(16))))
            return frag

        mma = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        acc = fx.make_rmem_tensor(8, fx.Float32)
        acc.store(fx.full(8, 0.0, fx.Float32))
        with ScheduleRegion("k_loop", mode=mode):
            for step in fx.range_constexpr(2):
                lhs = fragment(sa, step * 32)
                rhs = fragment(sb, step * 32)
                fx.rocdl.s_wait_dscnt(0)
                # B first gives each lane eight consecutive output columns.
                fx.gemm(mma, acc, rhs, lhs, acc)
        fx.ptr_store(acc.load().to(fx.BFloat16), fx.get_iter(c) + (row * 16 + half * 8))

    @flyc.jit
    def launch(a: fx.Tensor, b: fx.Tensor, c: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        gemm(a, b, c).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    return launch


def _check_gemm_order(compiled):
    report = _report(compiled)
    assert report["arch"] == "gfx1250" and report["status"] == "ok"
    (region,) = report["regions"]
    assert (region["name"], region["mode"], region["status"]) == ("k_loop", "manual", "ok")
    assert region["order"]["result"] == "ok"
    # Waits are placed between numbered instructions in the report.
    ops = [i for i in region["listing"] if i["asm"].startswith(("ds_load", "v_wmma"))]
    assert [i["asm"].split()[0] for i in ops] == (["ds_load_b128"] * 4 + ["v_wmma_f32_16x16x32_bf16"]) * 2
    waits = [
        (i["after_pos"], int(i["asm"].split()[1], 0))
        for i in region["added_lines"]
        if i.get("origin") == "author" and i["asm"].startswith("s_wait_dscnt ")
    ]
    assert waits == [(ops[3]["pos"], 0), (ops[8]["pos"], 0)]


@pytest.mark.l1b_target_dialect
def test_gfx1250_gemm_instruction_order(monkeypatch):
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1250")
    a, b, c = [torch.empty(16, k, dtype=torch.bfloat16) for k in (64, 64, 16)]
    _check_gemm_order(flyc.compile(_gfx1250_gemm("manual"), a, b, c, compile_only=True))


@pytest.mark.l2_device
def test_gfx1250_gemm_matches_reference(monkeypatch):
    device = torch.cuda.get_device_properties(torch.cuda.current_device()) if torch.cuda.is_available() else None
    if getattr(device, "gcnArchName", "").split(":")[0] != "gfx1250":
        pytest.skip("requires a gfx1250 device")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1250")
    # Small integers keep products and sums exact in FP32. Round once to the output type.
    rng = torch.Generator().manual_seed(1250)
    a, b = [torch.randint(-4, 5, (16, 64), generator=rng).bfloat16() for _ in range(2)]
    expected = (a.float() @ b.float().T).bfloat16()
    a, b = a.cuda(), b.cuda()
    for mode in ("auto", "manual"):
        c = torch.full_like(expected, float("nan"), device="cuda")
        compiled = flyc.compile(_gfx1250_gemm(mode), a, b, c, torch.cuda.current_stream())
        (region,) = _report(compiled)["regions"]
        assert region["mode"] == mode
        torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)
