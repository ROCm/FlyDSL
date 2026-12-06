# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Tests for ``fx.rocdl.mir``, the op that names one AMDGPU machine instruction.

Requires an LLVM build with the fly-machine-op patch (``rocdl.fly.mir``); the
tests skip when the ODS bindings are unavailable.
"""

import sys

import pytest
import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import func
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler import jit_function
from flydsl.compiler.backends.rocm import RocmBackend
from flydsl.compiler.diagnostics import DSLCompileError
from flydsl.experimental import register_allocation as reg
from flydsl.expr.rocdl.mir import kept_as_written

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(
        not hasattr(mlir_rocdl, "fly_mir"),
        reason="rocdl.fly.mir op not available (needs the fly-machine-op LLVM patch)",
    ),
]


def _emit(build_fn, arg_types=("i32", "i32")):
    """Return the IR text of a function whose body is ``build_fn(*args)``."""
    with ir.Context(), ir.Location.unknown():
        types = [ir.Type.parse(t) for t in arg_types]
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            f = func.FuncOp("test", ir.FunctionType.get(types, []))
            with ir.InsertionPoint(f.add_entry_block()):
                build_fn(*f.entry_block.arguments)
                func.ReturnOp([])
        module.operation.verify()
        return str(module)


class TestEmission:
    def test_one_result(self):
        text = _emit(lambda a, b: fx.rocdl.mir("V_BFM_B32_e64", a, b, type=fx.Int32))
        assert 'rocdl.fly.mir "V_BFM_B32_e64"(%arg0, %arg1) : (i32, i32) -> i32' in text

    def test_result_is_a_dsl_value_of_its_type(self):
        seen = []
        _emit(lambda a, b: seen.append(fx.rocdl.mir("V_CMP_LT_I32_e64", a, b, type=fx.Boolean)))
        assert isinstance(seen[0], fx.Boolean)

    def test_ir_type_gives_an_ir_value(self):
        seen = []

        def build(a, b):
            seen.append(fx.rocdl.mir("V_BFM_B32_e64", a, b, type=ir.IntegerType.get_signless(32)))

        _emit(build)
        assert isinstance(seen[0], ir.Value)

    def test_two_results(self):
        seen = []
        text = _emit(lambda a, b: seen.append(fx.rocdl.mir("V_ADD_CO_U32_e64", a, b, type=(fx.Int32, fx.Boolean))))
        assert 'rocdl.fly.mir "V_ADD_CO_U32_e64"(%arg0, %arg1) : (i32, i32) -> (i32, i1)' in text
        total, carry = seen[0]
        assert isinstance(total, fx.Int32) and isinstance(carry, fx.Boolean)

    def test_python_constants(self):
        # bool -> i1, int -> i32, float -> f32: what an immediate field takes.
        text = _emit(lambda a, b: fx.rocdl.mir("DS_WRITE_B32_gfx9", a, b, 4, False))
        assert "(i32, i32, i32, i1) -> ()" in text
        text = _emit(lambda a, b: fx.rocdl.mir("V_ADD_F32_e64", 1.5, 2.5, type=fx.Float32))
        assert "(f32, f32) -> f32" in text

    def test_no_result_has_side_effects(self):
        text = _emit(lambda a, b: fx.rocdl.mir("S_NOP", 2))
        assert 'rocdl.fly.mir.se "S_NOP"' in text

    def test_side_effects_flavour(self):
        text = _emit(lambda a, b: fx.rocdl.mir("DS_READ_B32_gfx9", a, 0, False, type=fx.Int32, side_effects=True))
        assert 'rocdl.fly.mir.se "DS_READ_B32_gfx9"' in text

    def test_out_places_the_result(self):
        # out= is the existing strict pin on the result.
        seen = []

        def build(a, b):
            placed = fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, out=reg.rocdl.VGPR32[20])
            seen.append((type(placed), placed.ir_value().owner.name))

        text = _emit(build)
        assert '%0 = rocdl.fly.mir "V_ADD_U32_e64"' in text
        assert "%1 = fly.register_value(%0)" in text
        assert '#fly.register_class<"amdgcn", "VGPR_32", 32>, startIdx = 20' in text
        # The placed value, not the op's result, is what the caller goes on with.
        assert seen == [(fx.Int32, "fly.register_value")]

    def test_raw_builders_are_not_exported(self):
        assert not hasattr(fx.rocdl, "fly_mir") and not hasattr(fx.rocdl, "fly_mir_se")
        assert {"mir", "write_m0"} <= set(fx.rocdl.__all__) and "kept_as_written" not in fx.rocdl.__all__

    def test_the_old_name_is_an_error_that_names_the_new_one(self):
        # Spelled with getattr: scripts/check_docs_api.py takes a name the tests call for one that exists.
        with pytest.raises(AttributeError, match=r"is gone\. Write:\n    fx\.rocdl\.mir$"):
            getattr(fx.rocdl, "mi")
        assert not hasattr(fx.rocdl, "mi") and "mi" not in fx.rocdl.__all__ and "mi" not in vars(fx.rocdl)
        # Any other missing name is the ordinary error.
        with pytest.raises(AttributeError, match="has no attribute 'no_such_op'"):
            getattr(fx.rocdl, "no_such_op")

    # Spelled in pieces: scripts/check_docs_api.py takes a name the tests use for one that exists.
    @pytest.mark.parametrize(
        "statement",
        [
            "from flydsl.expr.rocdl import " + "mi",
            "import flydsl.expr.rocdl." + "mi",
            "from flydsl.expr.rocdl." + "mi import kept_as_written",
            "from flydsl.expr.rocdl." + "mi import " + "mi",
        ],
    )
    def test_the_old_name_by_import_is_an_error_that_names_the_new_one(self, statement):
        with pytest.raises(ImportError) as failed:
            exec(statement, {})
        # The text of the attribute, and not "no module named": the old module is a stub that only says so.
        assert type(failed.value) is ImportError
        assert str(failed.value) == "fx.rocdl." + "mi is gone. Write:\n    fx.rocdl.mir"
        assert "flydsl.expr.rocdl." + "mi" not in sys.modules and "mi" not in vars(fx.rocdl)


class TestKeptAsWritten:
    def test_keep_is_on_the_side_effect_op(self):
        # Kept, an op is not merged or dropped before selection either: it takes the side-effect flavour.
        text = _emit(lambda a, b: fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, keep=True))
        assert 'rocdl.fly.mir.se "V_ADD_U32_e64"(%arg0, %arg1) keep : (i32, i32) -> i32' in text

    def test_not_kept_by_default(self):
        text = _emit(lambda a, b: fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, side_effects=True))
        assert 'rocdl.fly.mir.se "V_ADD_U32_e64"(%arg0, %arg1) : (i32, i32) -> i32' in text

    def test_block_keeps_the_ops_traced_in_it(self):
        # What a compiler="check" region does around its body.
        def build(a, b):
            fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32)
            with kept_as_written():
                fx.rocdl.mir("V_SUB_U32_e64", a, b, type=fx.Int32)
                fx.rocdl.mir("S_NOP", 1)
                fx.rocdl.mir("V_XOR_B32_e64", a, b, type=fx.Int32, keep=False)
                with kept_as_written(False):
                    fx.rocdl.mir("V_OR_B32_e64", a, b, type=fx.Int32)
                fx.rocdl.mir("V_AND_B32_e64", a, b, type=fx.Int32)
            fx.rocdl.mir("V_MUL_LO_U32_e64", a, b, type=fx.Int32)

        text = _emit(build)
        assert 'rocdl.fly.mir "V_ADD_U32_e64"(%arg0, %arg1) :' in text
        assert 'rocdl.fly.mir.se "V_SUB_U32_e64"(%arg0, %arg1) keep :' in text
        assert 'rocdl.fly.mir.se "S_NOP"(%c1_i32) keep :' in text
        assert 'rocdl.fly.mir "V_XOR_B32_e64"(%arg0, %arg1) :' in text
        assert 'rocdl.fly.mir "V_OR_B32_e64"(%arg0, %arg1) :' in text
        assert 'rocdl.fly.mir.se "V_AND_B32_e64"(%arg0, %arg1) keep :' in text
        assert 'rocdl.fly.mir "V_MUL_LO_U32_e64"(%arg0, %arg1) :' in text

    def test_block_ends_on_an_exception(self):
        with pytest.raises(RuntimeError):
            with kept_as_written():
                raise RuntimeError("stop")
        text = _emit(lambda a, b: fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32))
        assert 'rocdl.fly.mir "V_ADD_U32_e64"' in text

    def test_keep_false_is_refused_in_a_check_region(self, monkeypatch):
        """A check region keeps every instruction as written; the level decides, not the kept-as-written block."""

        def body(level, **keep):
            def traced(x, tid):
                with fx.region("r", mode="manual", **level):
                    return fx.rocdl.mir("V_ADD_U32_e64", x, tid, type=fx.Int32, out=reg.rocdl.VGPR32[20], **keep)

            return traced

        check = {"compiler": "check", "hazards": "fix"}
        with pytest.raises(ValueError, match='V_ADD_U32_e64 is written keep=False inside a compiler="check" region'):
            _compile(monkeypatch, body(check, keep=False))
        # Written True, or not written, it is kept; in an assist region keep=False is the author's choice.
        for level, keep in ((check, {"keep": True}), (check, {}), ({}, {"keep": False})):
            (blob,) = _compile(monkeypatch, body(level, **keep)).binaries().values()
            assert blob.startswith(b"\x7fELF")

    def test_keep_needs_side_effects(self):
        with pytest.raises(ValueError, match="keep=True needs side_effects=True"):
            _emit(lambda a, b: fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, keep=True, side_effects=False))


class TestArguments:
    @pytest.mark.parametrize("opcode", ["", "v_add_u32 v0, v1"])
    def test_opcode_must_be_a_name(self, opcode):
        with pytest.raises(ValueError, match="opcode must be an instruction name"):
            _emit(lambda a, b: fx.rocdl.mir(opcode, a, b, type=fx.Int32))

    @pytest.mark.parametrize("opcode", [7, None, ["V_ADD_U32_e64"]])
    def test_opcode_that_is_not_a_string_is_a_type_error(self, opcode):
        with pytest.raises(TypeError, match="opcode must be an instruction name"):
            _emit(lambda a, b: fx.rocdl.mir(opcode, a, b, type=fx.Int32))

    def test_at_most_two_results(self):
        with pytest.raises(ValueError, match="at most two results"):
            _emit(lambda a, b: fx.rocdl.mir("V_ADD_U32_e64", a, b, type=(fx.Int32, fx.Int32, fx.Int32)))

    def test_out_count(self):
        out = (reg.rocdl.VGPR32[1], reg.rocdl.VGPR32[2])
        with pytest.raises(ValueError, match=r"out names 2 register\(s\) for 1 result\(s\)"):
            _emit(lambda a, b: fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, out=out))

    def test_no_result_needs_side_effects(self):
        with pytest.raises(ValueError, match="without a result has side effects"):
            _emit(lambda a, b: fx.rocdl.mir("S_NOP", 2, side_effects=False))

    def test_type_must_be_a_type(self):
        with pytest.raises(TypeError, match="type must be a DSL type or an ir.Type"):
            _emit(lambda a, b: fx.rocdl.mir("V_BFM_B32_e64", a, b, type="i32"))

    def test_a_register_name_is_not_an_operand(self):
        with pytest.raises(TypeError, match="mir: operand 2 of V_ADD_U32_e64 is the string 'v3'"):
            _emit(lambda a, b: fx.rocdl.mir("V_ADD_U32_e64", a, "v3", type=fx.Int32))
        with pytest.raises(TypeError, match="mir: m0= of S_NOP is the string 'm0'"):
            _emit(lambda a, b: fx.rocdl.mir("S_NOP", 1, m0="m0"))
        # out= is not an operand: "vcc" stays what it is.
        text = _emit(lambda a, b: fx.rocdl.mir("S_OR_B64", a, b, type=fx.Int64, out="vcc"), ("i64", "i64"))
        assert "def1=vcc" in text


def _compile(monkeypatch, body, arch="gfx942"):
    """Compile, without launching, a kernel that stores ``body(x, tid)`` per thread."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        C[tid] = body(A[tid], tid)

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


def _select(x, tid):
    lt = fx.rocdl.mir("V_CMP_LT_I32_e64", x, tid, type=fx.Boolean)
    return fx.rocdl.mir("V_CNDMASK_B32_e64", x, tid, lt, type=fx.Int32)


#: What a kernel with a machine op is compiled with, and a kernel without one is not.
_MIR_SWITCHES = {"amdgpu-fly-machine-op": True, "amdgpu-fly-machine-op-warn": True, "amdgpu-fly-mir-fixes": True}


class _Stop(Exception):
    """Raised in place of code generation by :func:`_llvm_options`."""


def _llvm_options(monkeypatch, body):
    """The LLVM options the backend gives the kernel whose body is ``body(A, C)``, without generating code."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
    real = jit_function.MlirCompiler.prepare.__func__
    seen = {}

    def prepare(cls, module, **kwargs):
        seen["options"] = real(cls, module, **kwargs)[1].llvm_opts or {}
        raise _Stop

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        body(A, C)

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    with monkeypatch.context() as patch:
        patch.setattr(jit_function.MlirCompiler, "prepare", classmethod(prepare))
        with pytest.raises(_Stop):
            flyc.compile(launch, ptr, ptr, compile_only=True)
    return seen["options"]


def _add(A, C):
    tid = fx.thread_idx.x
    C[tid] = A[tid] + tid


def _select_by_name(A, C):
    tid = fx.thread_idx.x
    C[tid] = _select(A[tid], tid)


def _none_kernel(A, C):
    """A kernel that is one ``compiler="none"`` region."""
    with fx.region("k", mode="manual", compiler="none"):
        fx.rocdl.mir("S_ENDPGM", 0)


def _none_inside_code(A, C):
    """A ``compiler="none"`` region between compiled code."""
    fx.rocdl.s_waitcnt(vmcnt=0)
    with fx.region("mid", mode="manual", compiler="none"):
        fx.rocdl.mir("S_MOV_B32", "s80", 5)
    fx.rocdl.s_waitcnt(vmcnt=0)


class TestCompile:
    @pytest.mark.parametrize(
        "body, uses_op",
        [
            pytest.param(_add, False, id="no_machine_op"),
            pytest.param(_select_by_name, True, id="mir"),
            pytest.param(
                _none_kernel,
                True,
                id="none_region_is_the_kernel",
                marks=pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir_raw"), reason="LLVM without the raw op"),
            ),
            pytest.param(
                _none_inside_code,
                True,
                id="none_region_inside_code",
                marks=pytest.mark.skipif(
                    not hasattr(mlir_rocdl, "fly_mir_raw_region"), reason="LLVM without the raw-region ops"
                ),
            ),
        ],
    )
    def test_a_kernel_gets_the_switches_when_it_has_a_machine_op(self, monkeypatch, body, uses_op):
        options = _llvm_options(monkeypatch, body)
        assert {key: options[key] for key in _MIR_SWITCHES if key in options} == (_MIR_SWITCHES if uses_op else {})

    def test_a_symbol_or_a_string_that_holds_the_op_name_is_not_the_op(self):
        backend = RocmBackend(RocmBackend.make_target("gfx942"))
        with ir.Context(), ir.Location.unknown():
            module = ir.Module.create()
            with ir.InsertionPoint(module.body):
                f = func.FuncOp("rocdl.fly.mir", ir.FunctionType.get([], []))
                f.attributes["note"] = ir.StringAttr.get("rocdl.fly.mir.raw")
                with ir.InsertionPoint(f.add_entry_block()):
                    func.ReturnOp([])
            assert "@rocdl.fly.mir" in str(module) and '"rocdl.fly.mir.raw"' in str(module)
            assert backend.required_llvm_options(module, compile_hints={}) == {}

    def test_backend_enables_selection_only_for_a_kernel_that_uses_the_op(self):
        # The backend reads the prepared module (the signature shared with the region modes).
        backend = RocmBackend(RocmBackend.make_target("gfx942"))
        switches = {"amdgpu-fly-machine-op": True, "amdgpu-fly-machine-op-warn": True, "amdgpu-fly-mir-fixes": True}
        with ir.Context(), ir.Location.unknown():
            types = [ir.Type.parse("i32")] * 2
            for uses_op in (False, True):
                module = ir.Module.create()
                with ir.InsertionPoint(module.body):
                    f = func.FuncOp("test", ir.FunctionType.get(types, []))
                    with ir.InsertionPoint(f.add_entry_block()):
                        if uses_op:
                            fx.rocdl.mir("V_BFM_B32_e64", *f.entry_block.arguments, type=fx.Int32)
                        func.ReturnOp([])
                assert backend.required_llvm_options(module, compile_hints={}) == (switches if uses_op else {})

    def test_named_instructions_compile(self, monkeypatch):
        (blob,) = _compile(monkeypatch, _select).binaries().values()
        assert blob.startswith(b"\x7fELF")

    @pytest.mark.parametrize(
        "body, message",
        [
            (
                lambda x, tid: fx.rocdl.mir("V_BFM_B32", x, tid, type=fx.Int32),
                r"fly\.mir: unknown machine instruction 'V_BFM_B32'; the name includes the form: V_BFM_B32_e32",
            ),
            (
                lambda x, tid: fx.rocdl.mir("V_BFM_B32_e64", x, tid, tid, type=fx.Int32),
                r"fly\.mir: 'V_BFM_B32_e64' takes 2 operand\(s\), got 3",
            ),
            (
                lambda x, tid: fx.rocdl.mir("V_BFM_B32_e64", x, fx.Int64(tid), type=fx.Int32),
                r"fly\.mir: operand 2 of 'V_BFM_B32_e64' is a 32-bit register of class VS_32, got i64",
            ),
            (
                lambda x, tid: fx.rocdl.mir("V_MOV_B32_dpp", x, tid, x, 0xF, 0xF, False, type=fx.Int32),
                r"fly\.mir: operand 3 of 'V_MOV_B32_dpp' is an immediate field",
            ),
            (
                lambda x, tid: fx.rocdl.mir("DS_READ_B32_gfx9", x, 1 << 20, False, type=fx.Int32, side_effects=True),
                r"fly\.mir: operand 2 of 'DS_READ_B32_gfx9' is the 16-bit LDS offset, got 1048576",
            ),
            (
                lambda x, tid: fx.rocdl.mir("DS_READ_B32_gfx9", x, 0, False, type=fx.Int32),
                r"fly\.mir: 'DS_READ_B32_gfx9' loads, stores or has side effects",
            ),
            (
                lambda x, tid: fx.rocdl.mir("V_CVT_PK_BF16_F32_e64", 1.0, 2.0, type=fx.Int32),
                r"fly\.mir: 'V_CVT_PK_BF16_F32_e64' is not available on gfx942",
            ),
        ],
        ids=[
            "unknown_name",
            "wrong_count",
            "wrong_class",
            "immediate_from_value",
            "immediate_out_of_range",
            "needs_side_effects",
            "other_target",
        ],
    )
    def test_rejected_by_llvm_is_a_compile_error(self, monkeypatch, body, message):
        with pytest.raises(DSLCompileError, match=message):
            _compile(monkeypatch, body)

    def test_target_decides(self, monkeypatch):
        # The same op that gfx942 rejects is an instruction on gfx950.
        pack = lambda x, tid: fx.rocdl.mir("V_CVT_PK_BF16_F32_e64", 1.0, 2.0, type=fx.Int32)  # noqa: E731
        (blob,) = _compile(monkeypatch, pack, arch="gfx950").binaries().values()
        assert blob.startswith(b"\x7fELF")

    def test_compiles_after_a_rejection(self, monkeypatch):
        with pytest.raises(DSLCompileError, match=r"fly\.mir: unknown machine instruction"):
            _compile(monkeypatch, lambda x, tid: fx.rocdl.mir("V_NO_SUCH_e64", x, tid, type=fx.Int32))
        (blob,) = _compile(monkeypatch, _select).binaries().values()
        assert blob.startswith(b"\x7fELF")

    def test_kept_instructions_compile(self, monkeypatch):
        def body(x, tid):
            with kept_as_written():
                selected = _select(x, tid)
            return selected

        (blob,) = _compile(monkeypatch, body).binaries().values()
        assert blob.startswith(b"\x7fELF")

    @pytest.mark.parametrize(
        "body, message",
        [
            (
                # On gfx942 the long encoding holds inline constants only; unkept, LLVM shrinks around the literal.
                lambda x, tid: fx.rocdl.mir("V_ADD_U32_e64", x, 1234567, type=fx.Int32, keep=True),
                r"fly\.mir: operand 2 of 'V_ADD_U32_e64' is kept as written and cannot be the constant i32 1234567",
            ),
            (
                lambda x, tid: fx.rocdl.mir("V_ADD_U32_e32", x, 5, type=fx.Int32, keep=True),
                r"fly\.mir: operand 2 of 'V_ADD_U32_e32' is kept as written and cannot be the constant i32 5: "
                r"in this encoding the operand takes a register(?! or)",
            ),
            (
                lambda x, tid: [fx.rocdl.mir("V_NOT_B32_e64", x, type=fx.Int32, keep=True), x][1],
                r"fly\.mir: 'V_NOT_B32_e64' is kept as written, but no result of it is used",
            ),
        ],
        ids=["literal_in_long_encoding", "constant_in_register_operand", "unused_result"],
    )
    def test_cannot_be_kept_is_a_compile_error(self, monkeypatch, body, message):
        with pytest.raises(DSLCompileError, match=message):
            _compile(monkeypatch, body)

    @pytest.mark.parametrize("keep", [True, False])
    def test_an_instruction_with_no_result_is_in_the_code(self, monkeypatch, tmp_path, keep):
        # It only writes vcc, which no call can read: nothing uses it, and it is written for the instruction itself.
        monkeypatch.setenv("FLYDSL_DUMP_DIR", str(tmp_path / "dump"))
        monkeypatch.setenv("FLYDSL_DUMP_IR", "1")
        body = lambda x, tid: [fx.rocdl.mir("V_CMP_LT_I32_e32", x, tid, keep=keep), x][1]  # noqa: E731
        (blob,) = _compile(monkeypatch, body).binaries().values()
        assert blob.startswith(b"\x7fELF")
        (isa,) = (tmp_path / "dump").rglob("*_final_isa.s")
        assert "v_cmp_lt_i32_e32 vcc" in isa.read_text()

    def test_the_same_literal_compiles_when_not_kept(self, monkeypatch):
        # The control of literal_in_long_encoding: LLVM is free to pick the encoding that holds it.
        body = lambda x, tid: fx.rocdl.mir("V_ADD_U32_e64", x, 1234567, type=fx.Int32)  # noqa: E731
        (blob,) = _compile(monkeypatch, body).binaries().values()
        assert blob.startswith(b"\x7fELF")


def _vcc_chain_and_select(x, tid):
    """A per-lane carry chain and a compare-select in their short forms: VCC goes from one to the next."""
    lo, carry = fx.rocdl.mir("V_ADD_CO_U32_e32", x, tid, type=(fx.Int32, fx.Boolean))
    hi = fx.rocdl.mir("V_ADDC_U32_e32", x, tid, vcc=carry, type=fx.Int32)
    lt = fx.rocdl.mir("V_CMP_LT_I32_e32", lo, hi, type=fx.Boolean)
    return fx.rocdl.mir("V_CNDMASK_B32_e32", lo, hi, vcc=lt, type=fx.Int32)


def _scc_chain_and_select(x, tid):
    """The same on wave-uniform values, through SCC."""
    a, b = fx.block_idx.x, fx.block_idx.y
    lo, carry = fx.rocdl.mir("S_ADD_U32", a, b, type=(fx.Int32, fx.Boolean))
    hi = fx.rocdl.mir("S_ADDC_U32", a, b, scc=carry, type=fx.Int32)
    lt = fx.rocdl.mir("S_CMP_LT_I32", lo, hi, type=fx.Boolean)
    return x + fx.rocdl.mir("S_CSELECT_B32", lo, hi, scc=lt, type=fx.Int32)


def _resource(pointer):
    return fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(pointer))


class TestImplicitRegisters:
    def test_a_register_read_implicitly_is_passed_by_keyword(self):
        def build(a, b):
            lo, carry = fx.rocdl.mir("S_ADD_U32", a, b, type=(fx.Int32, fx.Boolean))
            fx.rocdl.mir("S_ADDC_U32", a, b, scc=carry, type=fx.Int32)

        text = _emit(build)
        assert 'rocdl.fly.mir "S_ADD_U32"(%arg0, %arg1) : (i32, i32) -> (i32, i1)' in text
        # The value follows the operands; the property says which register it is for.
        assert 'rocdl.fly.mir "S_ADDC_U32"(%arg0, %arg1, %' in text
        assert '<props = ["scc"]> : (i32, i32, i1) -> i32' in text

    def test_the_values_follow_the_operands_in_a_fixed_order(self):
        text = _emit(lambda a, b: fx.rocdl.mir("S_NOP", a, m0=b, vcc=True, scc=False))
        assert '(%arg0, %false, %true, %arg1) <props = ["scc", "vcc", "m0"]> : (i32, i1, i1, i32) -> ()' in text

    @pytest.mark.parametrize("body", [_vcc_chain_and_select, _scc_chain_and_select], ids=["vcc", "scc"])
    def test_chain_and_select_compile(self, monkeypatch, body):
        (blob,) = _compile(monkeypatch, body).binaries().values()
        assert blob.startswith(b"\x7fELF")

    def test_chain_and_select_compile_kept(self, monkeypatch):
        def body(x, tid):
            with kept_as_written():
                selected = _vcc_chain_and_select(x, tid)
            return selected

        (blob,) = _compile(monkeypatch, body).binaries().values()
        assert blob.startswith(b"\x7fELF")

    def test_m0_written_advanced_and_read(self, monkeypatch):
        # A load into LDS in two steps: M0 written once and advanced in place.
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
        monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

        @flyc.kernel
        def kernel(A: fx.Pointer, C: fx.Pointer):
            tid = fx.thread_idx.x
            rsrc = _resource(A)
            base = fx.rocdl.mir("V_READFIRSTLANE_B32", A[tid], type=fx.Int32)
            m0 = fx.rocdl.mir("S_MOV_B32", base, type=fx.Int32, side_effects=True)
            fx.rocdl.mir("BUFFER_LOAD_DWORD_LDS_OFFEN", tid * 4, rsrc, 0, 0, 0, False, False, m0=m0)
            m0 = fx.rocdl.mir("S_ADD_U32", 1024, m0, type=fx.Int32, side_effects=True)
            fx.rocdl.mir("BUFFER_LOAD_DWORD_LDS_OFFEN", tid * 4, rsrc, 0, 0, 0, False, False, m0=m0)
            C[tid] = tid

        @flyc.jit
        def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
            kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

        buf = torch.zeros(64, dtype=torch.int32)
        ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
        (blob,) = flyc.compile(launch, ptr, ptr, compile_only=True).binaries().values()
        assert blob.startswith(b"\x7fELF")

    @pytest.mark.parametrize(
        "body, message",
        [
            (
                lambda x, tid: fx.rocdl.mir("V_CNDMASK_B32_e32", x, tid, type=fx.Int32),
                r"fly\.mir: 'V_CNDMASK_B32_e32': it reads VCC implicitly: pass the value as vcc=",
            ),
            (
                # The value as one more operand: the error names the keyword.
                lambda x, tid: fx.rocdl.mir("V_CNDMASK_B32_e32", x, tid, x < tid, type=fx.Int32),
                r"fly\.mir: 'V_CNDMASK_B32_e32' takes 2 operand\(s\), got 3; its operands are \(VS_32, VGPR_32\); "
                r"it reads VCC implicitly: pass the value as vcc=",
            ),
            (
                lambda x, tid: x + fx.rocdl.mir("S_ADD_U32", 1, 2, scc=True, type=fx.Int32),
                r"fly\.mir: 'S_ADD_U32' does not read SCC implicitly, but scc= passes a value for it",
            ),
            (
                # SCC is one bit for the wave; x < tid has one per lane.
                lambda x, tid: fx.rocdl.mir("S_CSELECT_B32", 1, 2, scc=x < tid, type=fx.Int32),
                r"fly\.mir: scc= of 'S_CSELECT_B32' is the value of SCC, got a per-lane value",
            ),
            (
                lambda x, tid: fx.rocdl.mir("S_ADD_U32", 1, 2, type=(fx.Int32, fx.Int32))[0],
                r"fly\.mir: result 2 of 'S_ADD_U32' is SCC, which is one bit \(i1\), got i32",
            ),
        ],
        ids=["value_missing", "value_as_operand", "keyword_not_read", "per_lane_into_scc", "result_type"],
    )
    def test_rejected(self, monkeypatch, body, message):
        with pytest.raises(DSLCompileError, match=message):
            _compile(monkeypatch, body)

    def test_kept_needs_the_register_to_carry_the_value(self, monkeypatch):
        # SCC is written again between the add and the add with carry: it would have to be saved.
        def body(x, tid):
            a, b = fx.block_idx.x, fx.block_idx.y
            with kept_as_written():
                lo, carry = fx.rocdl.mir("S_ADD_U32", a, b, type=(fx.Int32, fx.Boolean))
                masked = fx.rocdl.mir("S_AND_B32", lo, b, type=fx.Int32)
                hi = fx.rocdl.mir("S_ADDC_U32", masked, b, scc=carry, type=fx.Int32)
            return x + hi

        message = (
            r"fly\.mir: 'S_ADDC_U32' is kept as written, but the value of SCC needs an instruction in front of it "
            r"that is not written: 'S_AND_B32' writes SCC"
        )
        with pytest.raises(DSLCompileError, match=message):
            _compile(monkeypatch, body)


def _lds_scopes(count=2):
    domain = '#llvm.alias_scope_domain<id = "test_rocdl_mir.lds">'
    return [
        ir.Attribute.parse(f'#llvm.alias_scope<id = "test_rocdl_mir.{i}", domain = {domain}>') for i in range(count)
    ]


def _compile_load_into_lds(monkeypatch, aliases):
    """Compile a kernel that writes M0 and loads into LDS; ``aliases(scopes)`` maps an instruction to its ``alias=``."""
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
    monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        tid = fx.thread_idx.x
        alias = aliases(_lds_scopes())
        base = fx.rocdl.mir("V_READFIRSTLANE_B32", A[tid], type=fx.Int32)
        m0 = fx.rocdl.mir("S_MOV_B32", base, type=fx.Int32, side_effects=True, alias=alias.get("S_MOV_B32"))
        load = "BUFFER_LOAD_DWORD_LDS_OFFEN"
        fx.rocdl.mir(load, tid * 4, _resource(A), 0, 0, 0, False, False, m0=m0, alias=alias.get(load))
        C[tid] = tid

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return flyc.compile(launch, ptr, ptr, compile_only=True)


class TestLdsAlias:
    def test_alias_is_the_scope_attributes_of_the_op(self):
        def build(a, b):
            mine, other = _lds_scopes()
            fx.rocdl.mir("DS_READ_B32_gfx9", a, 0, False, type=fx.Int32, side_effects=True, alias=([mine], [other]))
            fx.rocdl.mir("DS_WRITE_B32_gfx9", a, b, 0, False, alias=([other], None))

        text = _emit(build)
        assert "<alias_scopes = [#alias_scope], noalias_scopes = [#alias_scope1]> : (i32, i32, i1) -> i32" in text
        assert "<alias_scopes = [#alias_scope1]> : (i32, i32, i32, i1) -> ()" in text

    def test_alias_is_a_pair(self):
        with pytest.raises(ValueError, match=r"alias= takes a pair \(scopes, noalias\)"):
            _emit(lambda a, b: fx.rocdl.mir("DS_WRITE_B32_gfx9", a, b, 0, False, alias=_lds_scopes()[:1]))

    def test_alias_needs_side_effects(self):
        with pytest.raises(ValueError, match="alias= is for an instruction that reads or writes LDS"):
            _emit(lambda a, b: fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, alias=(_lds_scopes(), None)))

    def test_a_load_into_lds_with_scopes_compiles(self, monkeypatch):
        def aliases(scopes):
            return {"BUFFER_LOAD_DWORD_LDS_OFFEN": ([scopes[0]], [scopes[1]])}

        (blob,) = _compile_load_into_lds(monkeypatch, aliases).binaries().values()
        assert blob.startswith(b"\x7fELF")

    @pytest.mark.parametrize(
        "aliases, message",
        [
            (
                lambda scopes: {"S_MOV_B32": ([scopes[0]], None)},
                r"fly\.mir: 'S_MOV_B32' takes no alias scopes",
            ),
            (
                lambda scopes: {"BUFFER_LOAD_DWORD_LDS_OFFEN": (None, [scopes[1]])},
                r"fly\.mir: 'BUFFER_LOAD_DWORD_LDS_OFFEN' needs the alias scope of the LDS it writes",
            ),
        ],
        ids=["not_an_lds_instruction", "load_without_its_scope"],
    )
    def test_rejected(self, monkeypatch, aliases, message):
        with pytest.raises(DSLCompileError, match=message):
            _compile_load_into_lds(monkeypatch, aliases)


class _Registers:
    """What ``mir`` reads from an ``out=`` entry to place an unused result: the attributes of a register range.

    ``register_class[a:b]`` of ``flydsl.experimental.register_allocation`` has
    them once it is a ``RegisterRange``. The placement of a used result is not
    under test here, so calling this one returns the value as it is.
    """

    def __init__(self, register_class, start, count):
        self.register_class, self.start, self.count = register_class, start, count

    def __call__(self, value):
        return value


def _multiply_add(carry_registers):
    def body(x, tid):
        total, _ = fx.rocdl.mir(
            "V_MAD_U64_U32_e64", x, tid, fx.Int64(x), type=(fx.Int64, fx.Int64), out=(None, carry_registers)
        )
        return fx.Int32(total)

    return body


class TestUnusedResult:
    def test_out_names_the_registers_of_an_unused_result(self):
        def build(a, b):
            fx.rocdl.mir(
                "V_ADD_CO_U32_e64", a, b, type=(fx.Int32, fx.Int64), out=(None, _Registers(reg.rocdl.SGPR32, 20, 2))
            )
            fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, out=_Registers(reg.rocdl.VGPR32, 7, 1))
            # A placement that does not tell its registers adds nothing.
            fx.rocdl.mir("V_SUB_U32_e64", a, b, type=fx.Int32, out=lambda value: value)

        text = _emit(build)
        assert (
            'rocdl.fly.mir "V_ADD_CO_U32_e64"(%arg0, %arg1) <props = ["def2=s20"]> : (i32, i32) -> (i32, i64)' in text
        )
        assert 'rocdl.fly.mir "V_ADD_U32_e64"(%arg0, %arg1) <props = ["def1=v7"]> : (i32, i32) -> i32' in text
        assert 'rocdl.fly.mir "V_SUB_U32_e64"(%arg0, %arg1) : (i32, i32) -> i32' in text

    def test_an_unused_carry_compiles(self, monkeypatch):
        # v_mad_u64_u32 v[n:n+1], s[20:21], ...: the carry mask is written and never read.
        (blob,) = _compile(monkeypatch, _multiply_add(_Registers(reg.rocdl.SGPR32, 20, 2))).binaries().values()
        assert blob.startswith(b"\x7fELF")

    def test_a_register_the_result_cannot_be_in_is_a_compile_error(self, monkeypatch):
        message = r"fly\.mir: result 2 of 'V_MAD_U64_U32_e64' cannot be written to v4: no register of class SReg_64"
        with pytest.raises(DSLCompileError, match=message):
            _compile(monkeypatch, _multiply_add(_Registers(reg.rocdl.VGPR32, 4, 2)))

    @pytest.mark.parametrize("keep", [True, False], ids=["kept", "named"])
    def test_a_memory_instruction_that_names_its_register_compiles(self, monkeypatch, keep):
        # What a check region gives for every load: kept, with the registers of out=. The registers stay
        # on the instruction until it is emitted, where the memory passes read its annotation.
        def body(x, tid):
            registers = _Registers(reg.rocdl.VGPR32, 20, 1)
            with kept_as_written(keep):
                value = fx.rocdl.mir(
                    "DS_READ_B32_gfx9", tid * 4, 0, False, type=fx.Int32, side_effects=True, out=registers
                )
                fx.rocdl.mir("DS_WRITE_B32_gfx9", tid * 4, value, 64, False)
            return value

        (blob,) = _compile(monkeypatch, body).binaries().values()
        assert blob.startswith(b"\x7fELF")


class TestWideOperands:
    def test_a_buffer_resource_is_passed_as_its_pointer(self, monkeypatch):
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
        monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

        @flyc.kernel
        def kernel(A: fx.Pointer, C: fx.Pointer):
            tid = fx.thread_idx.x
            data = fx.rocdl.mir(
                "BUFFER_LOAD_DWORD_OFFEN", tid * 4, _resource(A), 0, 0, 0, False, type=fx.Int32, side_effects=True
            )
            C[tid] = data

        @flyc.jit
        def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
            kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

        buf = torch.zeros(64, dtype=torch.int32)
        ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
        (blob,) = flyc.compile(launch, ptr, ptr, compile_only=True).binaries().values()
        assert blob.startswith(b"\x7fELF")

    def test_a_mismatch_is_reported_once_per_call_site(self, monkeypatch):
        # Three identical calls from one helper: one report that counts them.
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
        monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")

        @flyc.kernel
        def kernel(A: fx.Pointer, C: fx.Pointer):
            tid = fx.thread_idx.x
            total = tid
            for _ in (0, 1, 2):
                total = total + fx.rocdl.mir("S_MOV_B32", _resource(A), type=fx.Int32, side_effects=True)
            C[tid] = total

        @flyc.jit
        def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
            kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

        buf = torch.zeros(64, dtype=torch.int32)
        ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
        with pytest.raises(DSLCompileError) as failed:
            flyc.compile(launch, ptr, ptr, compile_only=True)
        text = str(failed.value)
        mismatch = "operand 1 of 'S_MOV_B32' is a 32-bit register of class SReg_32, got ptr addrspace(8)"
        assert f"{mismatch} (3 calls)" in text
        assert len(failed.value.diagnostics) == 1

    @pytest.mark.parametrize("mask_type", [fx.Int64, fx.Vector[fx.Int32, 2]], ids=["int64", "two_words"])
    def test_a_lane_mask_is_placed_as_the_integer_it_is(self, monkeypatch, mask_type):
        # The long compare with the scalar pair s4, s5 as its destination, and the select that reads the pair.
        def body(x, tid):
            with kept_as_written():
                mask = fx.rocdl.mir("V_CMP_LT_I32_e64", x, 5, type=mask_type, out=reg.rocdl.SGPR32[4:6])
                selected = fx.rocdl.mir("V_CNDMASK_B32_e64", x, tid, mask, type=fx.Int32)
            return selected

        (blob,) = _compile(monkeypatch, body).binaries().values()
        assert blob.startswith(b"\x7fELF")

    def test_a_128_bit_result_goes_into_a_fragment(self, monkeypatch):
        # A load of four words written as the instruction, the resource as the pointer FlyDSL makes;
        # fx.memref_store_vec puts the result into register memory, which fx.copy then stores.
        monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx942")
        monkeypatch.setenv("FLYDSL_RUNTIME_ENABLE_CACHE", "0")
        rows, cols = 16, 64

        @flyc.kernel
        def kernel(A: fx.Tensor, C: fx.Tensor, tiled_copy: fx.TiledCopy):
            tid = fx.thread_idx.x
            gC = fx.flat_divide(C, tiled_copy.tile_mn)[None, None, fx.block_idx.x, fx.block_idx.y]
            thr_gC = tiled_copy.get_slice(tid).partition_D(gC)
            fragment = fx.make_fragment_like(thr_gC)
            data = fx.rocdl.mir(
                "BUFFER_LOAD_DWORDX4_OFFEN",
                tid * 16,
                _resource(fx.get_iter(A)),
                0,
                0,
                0,
                False,
                type=fx.Vector[fx.Float32, 4],
                side_effects=True,
            )
            fx.memref_store_vec(data, fragment)
            fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32), fragment, thr_gC)

        @flyc.jit
        def launch(A: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
            tiled_copy = fx.make_tiled_copy_tv(
                fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32),
                fx.make_ordered_layout((4, 16), order=(1, 0)),
                fx.make_ordered_layout((1, 4), order=(0, 1)),
            )
            tile_m, tile_n = tiled_copy.tile_mn.unpack()
            kernel(A, C, tiled_copy).launch(grid=(rows // tile_m, cols // tile_n, 1), block=(64, 1, 1), stream=stream)

        a = torch.zeros(rows, cols, dtype=torch.float32)
        c = torch.zeros(rows, cols, dtype=torch.float32)
        (blob,) = flyc.compile(launch, a, c, compile_only=True).binaries().values()
        assert blob.startswith(b"\x7fELF")


def _countdown(state, step):
    """One trip of a loop that keeps its own counter: the compare of the counter decides the next trip."""
    count = fx.rocdl.mir("S_ADD_I32", state["count"], -1, type=fx.Int32)
    total = fx.rocdl.mir("S_ADD_I32", state["total"], step, type=fx.Int32)
    more = fx.rocdl.mir("S_CMP_LG_U32", count, 0, type=fx.Boolean)
    return {"count": count, "total": total, "more": more}


@flyc.kernel
def _countdown_kernel(C: fx.Pointer, n: fx.Int32):
    state = {"count": n, "total": n - n, "more": n == n}
    # A do-while: the trip runs in the condition, and the SCC compare it ends with is the loop's test.
    while (state := _countdown(state, 3))["more"]:
        pass
    C[fx.thread_idx.x] = state["total"]


@flyc.jit
def _countdown_launch(C: fx.Pointer, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
    _countdown_kernel(C, n).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm not available")
def test_a_do_while_driven_by_an_mir_compare(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "cache"))
    out = torch.zeros(64, dtype=torch.int32, device="cuda")
    _countdown_launch(flyc.from_c_void_p(fx.Int32, out.data_ptr()), 5)
    torch.cuda.synchronize()
    assert out.tolist() == [15] * 64
