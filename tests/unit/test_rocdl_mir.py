# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.mir``: one AMDGPU machine instruction, written in manual code.

Needs an LLVM with the fly-machine-op extension (``rocdl.fly.mir``); the tests
skip without it. Compile-only (host tensors stand for the arguments): no device.
"""

import pytest

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import func
from flydsl._mlir.dialects import rocdl as mlir_rocdl
from flydsl.compiler import jit_function
from flydsl.compiler.backends.rocm import MACHINE_OP_LLVM_SWITCH
from flydsl.compiler.diagnostics import DSLCompileError
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import rocdl
from tests.unit.region_support import compile_alone

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.l1b_target_dialect,
    pytest.mark.rocm_lower,
    pytest.mark.skipif(not hasattr(mlir_rocdl, "fly_mir"), reason="LLVM built without the fly-machine-op extension"),
]

MANUAL = {"region_mode": "manual"}
REFUSED = (
    "fx.rocdl.mir('V_CMP_LT_I32_e64'): only in manual code, a mode=\"manual\" region or a kernel compiled with "
    'region_mode="manual", where the written order is kept. fix: write it inside a with fx.region(name, '
    'mode="manual") block'
)


@pytest.fixture(autouse=True)
def _compile_alone(monkeypatch, tmp_path):
    compile_alone(monkeypatch, tmp_path)


def _emit(build_fn, arg_types=("i32", "i32")):
    """The IR text of a function whose body is ``build_fn(*args)``, traced as manual code."""
    with CompilationContext.compile_hints(MANUAL), ir.Context(), ir.Location.unknown():
        types = [ir.Type.parse(t) for t in arg_types]
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            f = func.FuncOp("test", ir.FunctionType.get(types, []))
            with ir.InsertionPoint(f.add_entry_block()):
                build_fn(*f.entry_block.arguments)
                func.ReturnOp([])
        module.operation.verify()
        return str(module)


def _launcher(body):
    """A wave whose kernel is ``body(A, C)``."""

    @flyc.kernel
    def kernel(A: fx.Pointer, C: fx.Pointer):
        body(A, C)

    @flyc.jit
    def launch(A: fx.Pointer, C: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
        kernel(A, C).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _args():
    buf = torch.zeros(64, dtype=torch.int32)
    ptr = flyc.from_c_void_p(fx.Int32, buf.data_ptr())
    return ptr, ptr


def _compile(body, arch="gfx942", hints=MANUAL):
    """Compile, without launching, a kernel that stores ``body(x, tid)`` per thread."""

    def kernel_body(A, C):
        tid = fx.thread_idx.x
        C[tid] = body(A[tid], tid)

    with CompilationContext.compile_hints(hints):
        compiled = flyc.compile(_launcher(kernel_body), *_args(), compile_only=True)
    (blob,) = compiled.binaries().values()
    return blob


class _Stop(Exception):
    """Raised in place of code generation by :func:`_llvm_options`."""


def _llvm_options(monkeypatch, body, hints=MANUAL):
    """The LLVM options the backend gives the kernel ``body(A, C)``, without generating code."""
    real = jit_function.MlirCompiler.prepare.__func__
    seen = {}

    def prepare(cls, module, **kwargs):
        seen["options"] = real(cls, module, **kwargs)[1].llvm_opts or {}
        raise _Stop

    with monkeypatch.context() as patch, CompilationContext.compile_hints(hints):
        patch.setattr(jit_function.MlirCompiler, "prepare", classmethod(prepare))
        with pytest.raises(_Stop):
            flyc.compile(_launcher(body), *_args(), compile_only=True)
    return seen["options"]


def _select(x, tid):
    lt = fx.rocdl.mir("V_CMP_LT_I32_e64", x, tid, type=fx.Boolean)
    return fx.rocdl.mir("V_CNDMASK_B32_e64", x, tid, lt, type=fx.Int32)


def _add(A, C):
    tid = fx.thread_idx.x
    C[tid] = A[tid] + tid


def _select_by_name(A, C):
    tid = fx.thread_idx.x
    C[tid] = _select(A[tid], tid)


class TestEmission:
    def test_one_result_is_a_dsl_value_of_its_type(self):
        # The LDS pair read of the flash attention form, written as there.
        seen = []

        def body(A, C):
            tid = fx.thread_idx.x
            with fx.region("r", mode="manual"):
                pair = fx.rocdl.mir(
                    "DS_READ2_B64_gfx9", tid, 0, 2, False, type=fx.Vector[fx.Int32, 4], side_effects=True
                )
                seen.append(pair)
                C[tid] = pair[0]

        with CompilationContext.compile_hints({}):
            compiled = flyc.compile(_launcher(body), *_args(), compile_only=True)
        (report,) = compiled.region_reports().values()
        listing = [(rec["asm"].split()[0], rec.get("ir")) for region in report["regions"] for rec in region["listing"]]
        assert [row for row in listing if row[0].startswith("ds_")] == [
            ("ds_read2_b64", "llvm.amdgcn.fly.mir.se.v4i32")
        ]
        assert isinstance(seen[0], fx.Vector)

    def test_a_dsl_type_gives_a_dsl_value_and_an_ir_type_an_ir_value(self):
        seen = []
        _emit(lambda a, b: seen.append(fx.rocdl.mir("V_BFM_B32_e64", a, b, type=fx.Int32)))
        _emit(lambda a, b: seen.append(fx.rocdl.mir("V_BFM_B32_e64", a, b, type=ir.IntegerType.get_signless(32))))
        assert isinstance(seen[0], fx.Int32) and not isinstance(seen[1], fx.Int32)

    def test_python_constants(self):
        # bool -> i1, int -> i32, float -> f32: what an immediate field takes.
        assert "(i32, i32, i32, i1) -> ()" in _emit(lambda a, b: fx.rocdl.mir("DS_WRITE_B32_gfx9", a, b, 4, False))
        assert "(f32, f32) -> f32" in _emit(lambda a, b: fx.rocdl.mir("V_ADD_F32_e64", 1.5, 2.5, type=fx.Float32))

    def test_no_result_has_side_effects(self):
        assert 'rocdl.fly.mir.se "S_NOP"' in _emit(lambda a, b: fx.rocdl.mir("S_NOP", 2))

    def test_keep_is_on_the_side_effect_op(self):
        text = _emit(lambda a, b: fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, keep=True))
        assert 'rocdl.fly.mir.se "V_ADD_U32_e64"(%arg0, %arg1) keep : (i32, i32) -> i32' in text
        text = _emit(lambda a, b: fx.rocdl.mir("V_ADD_U32_e64", a, b, type=fx.Int32, side_effects=True))
        assert 'rocdl.fly.mir.se "V_ADD_U32_e64"(%arg0, %arg1) : (i32, i32) -> i32' in text


class TestManualCode:
    @pytest.mark.parametrize("hints", [{}, {"region_mode": "auto"}])
    def test_outside_manual_code_is_refused(self, hints):
        with pytest.raises(ValueError) as error:
            _compile(_select, hints=hints)
        assert str(error.value).count(REFUSED) == 1

    def test_a_manual_region_switched_to_auto_still_has_the_instruction(self, monkeypatch):
        # The switch is for finding a defect in written order; the instruction is code, not order.
        def body(A, C):
            with fx.region("r", mode="manual"):
                _select_by_name(A, C)

        monkeypatch.setenv("FLYDSL_REGION_MODE", "r=auto")
        assert _llvm_options(monkeypatch, body, hints={})[MACHINE_OP_LLVM_SWITCH] is True


class TestCompile:
    @pytest.mark.parametrize("body, uses_op", [(_add, False), (_select_by_name, True)], ids=["no_mir", "mir"])
    def test_a_kernel_gets_the_switch_only_when_it_has_a_machine_op(self, monkeypatch, body, uses_op):
        options = _llvm_options(monkeypatch, body)
        assert (MACHINE_OP_LLVM_SWITCH in options) is uses_op

    def test_named_instructions_compile(self):
        assert _compile(_select).startswith(b"\x7fELF")

    def test_rejected_by_llvm_is_a_compile_error(self):
        with pytest.raises(DSLCompileError, match=r"fly\.mir: unknown machine instruction 'V_BFM_B32'"):
            _compile(lambda x, tid: fx.rocdl.mir("V_BFM_B32", x, tid, type=fx.Int32))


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


class TestImplicitRegisters:
    def test_the_values_follow_the_operands_in_a_fixed_order(self):
        text = _emit(lambda a, b: fx.rocdl.mir("S_NOP", a, vcc=True, scc=False))
        assert '(%arg0, %false, %true) <props = ["scc", "vcc"]> : (i32, i1, i1) -> ()' in text

    @pytest.mark.parametrize("body", [_vcc_chain_and_select, _scc_chain_and_select], ids=["vcc", "scc"])
    def test_chain_and_select_compile(self, body):
        assert _compile(body).startswith(b"\x7fELF")


def _lds_scopes(count=2):
    domain = '#llvm.alias_scope_domain<id = "test_rocdl_mir.lds">'
    return [
        ir.Attribute.parse(f'#llvm.alias_scope<id = "test_rocdl_mir.{i}", domain = {domain}>') for i in range(count)
    ]


class TestLdsAlias:
    def test_alias_is_the_scope_attributes_of_the_op(self):
        def build(a, b):
            mine, other = _lds_scopes()
            # Written without side_effects=True: an instruction with alias= touches LDS, so it has them.
            fx.rocdl.mir("DS_READ_B32_gfx9", a, 0, False, type=fx.Int32, alias=([mine], [other]))
            fx.rocdl.mir("DS_WRITE_B32_gfx9", a, b, 0, False, alias=([other], None))

        text = _emit(build)
        assert (
            'rocdl.fly.mir.se "DS_READ_B32_gfx9"(%arg0, %c0_i32, %false) <alias_scopes = [#alias_scope], '
            "noalias_scopes = [#alias_scope1]> : (i32, i32, i1) -> i32" in text
        )
        assert "<alias_scopes = [#alias_scope1]> : (i32, i32, i32, i1) -> ()" in text


def test_the_calls_are_not_stable_exports():
    # Experimental: importable by name, not in rocdl.__all__; the raw op builders are not reachable at all.
    assert callable(rocdl.mir) and callable(rocdl.write_m0)
    assert not {"mir", "write_m0", "fly_mir", "fly_mir_se"} & set(rocdl.__all__)
    assert not hasattr(rocdl, "fly_mir") and not hasattr(rocdl, "fly_mir_se")
