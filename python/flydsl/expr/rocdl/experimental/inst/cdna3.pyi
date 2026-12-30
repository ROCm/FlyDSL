# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

# Generated from the architecture declarations.
"""Import ScheduleMode and ScheduleRegion from flydsl.expr.rocdl.experimental.inst.
Manual selects machine implementations for all explicit calls. Use force=True to select one call.
Use this architecture's Mod for source modifiers and inst.Literal for a trailing literal word.
Data tensors and out= use register memory. With out= the call writes back and returns None.
The types below describe the logical operands before packing into machine registers."""

from collections.abc import Mapping as _Mapping
from typing import Any as _Any
from typing import Literal as _Literal
from typing import TypeVar as _TypeVar
from typing import overload as _overload

from ....._mlir import ir as _ir
from .... import numeric as _numeric
from .... import typing as _types
from . import _core, _operands

_T = _TypeVar("_T")
_Fragment = _types.Vector | _types.Tensor | _ir.Value
_Value = _numeric.Numeric | _Fragment
_Scalar = _Value | int | float
_Address = _types.Pointer | _types.Tensor | _ir.Value
_Immediate = int | _numeric.Numeric | _ir.IntegerAttr | _ir.BoolAttr
_instructions: _Mapping[str, _core.Instruction]
_catalog: _Mapping[str, _core.CatalogEntry]

class Mod:
    """CDNA3 (gfx942) source modifiers."""

    ABS = _operands.ABS
    NEG = _operands.NEG
    NEG_ABS = _operands.NEG_ABS

# fmt: off
class _ASYNCMARK(_core.Instruction):
    def __call__(self, *, force: bool = False) -> None:
        """Close the current group of async LDS transfers. This is a compiler marker.
        () -> None"""

ASYNCMARK: _ASYNCMARK

class _BUFFER_ATOMIC_ADD_F32(_core.Instruction):
    @_overload
    def __call__(self, vdata: _Scalar | _operands.SourceModifier, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fadd at srsrc + vaddr + soffset + offset. Returns the previous memory value.
        (vdata Float32, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of vdata
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True).
        vdata accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vdata before the instruction."""
    @_overload
    def __call__(self, vdata: _Scalar | _operands.SourceModifier, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_ADD_F32: _BUFFER_ATOMIC_ADD_F32

class _BUFFER_ATOMIC_ADD_F64(_core.Instruction):
    @_overload
    def __call__(self, vdata: _Scalar | _operands.SourceModifier, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fadd at srsrc + vaddr + soffset + offset. Returns the previous memory value.
        (vdata Float64, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of vdata
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True).
        vdata accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vdata before the instruction."""
    @_overload
    def __call__(self, vdata: _Scalar | _operands.SourceModifier, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_ADD_F64: _BUFFER_ATOMIC_ADD_F64

class _BUFFER_ATOMIC_CMPSWAP(_core.Instruction):
    @_overload
    def __call__(self, src: _Scalar, cmp: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Store src where memory equals cmp. Returns the previous value.
        (src Int32, cmp type of src, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of src
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, src: _Scalar, cmp: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_CMPSWAP: _BUFFER_ATOMIC_CMPSWAP

class _BUFFER_ATOMIC_CMPSWAP_X2(_core.Instruction):
    @_overload
    def __call__(self, src: _Scalar, cmp: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Store src where memory equals cmp. Returns the previous value.
        (src Int64, cmp type of src, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of src
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, src: _Scalar, cmp: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_CMPSWAP_X2: _BUFFER_ATOMIC_CMPSWAP_X2

class _BUFFER_ATOMIC_MAX_F64(_core.Instruction):
    @_overload
    def __call__(self, vdata: _Scalar | _operands.SourceModifier, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fmax at srsrc + vaddr + soffset + offset. Returns the previous memory value.
        (vdata Float64, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of vdata
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True).
        vdata accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vdata before the instruction."""
    @_overload
    def __call__(self, vdata: _Scalar | _operands.SourceModifier, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_MAX_F64: _BUFFER_ATOMIC_MAX_F64

class _BUFFER_ATOMIC_PK_ADD_F16(_core.Instruction):
    @_overload
    def __call__(self, vdata: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fadd at srsrc + vaddr + soffset + offset. Returns the previous memory value.
        (vdata Float16x2, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of vdata
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, vdata: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_PK_ADD_F16: _BUFFER_ATOMIC_PK_ADD_F16

class _BUFFER_ATOMIC_SMAX(_core.Instruction):
    @_overload
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic smax at srsrc + vaddr + soffset + offset. Returns the previous memory value.
        (vdata Int32, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of vdata
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_SMAX: _BUFFER_ATOMIC_SMAX

class _BUFFER_ATOMIC_SMAX_X2(_core.Instruction):
    @_overload
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic smax at srsrc + vaddr + soffset + offset. Returns the previous memory value.
        (vdata Int64, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of vdata
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_SMAX_X2: _BUFFER_ATOMIC_SMAX_X2

class _BUFFER_ATOMIC_UMIN(_core.Instruction):
    @_overload
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic umin at srsrc + vaddr + soffset + offset. Returns the previous memory value.
        (vdata Uint32, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of vdata
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_UMIN: _BUFFER_ATOMIC_UMIN

class _BUFFER_ATOMIC_UMIN_X2(_core.Instruction):
    @_overload
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic umin at srsrc + vaddr + soffset + offset. Returns the previous memory value.
        (vdata Uint64, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> type of vdata
        aux accepts flags sc0=1, nt=2, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_ATOMIC_UMIN_X2: _BUFFER_ATOMIC_UMIN_X2

class _BUFFER_LOAD_DWORD(_core.Instruction):
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Int32:
        """Load 4 bytes per lane from srsrc + vaddr + soffset + offset. Out-of-range lanes read 0.
        (srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> Int32, or dtype of the same width
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: type[_T], aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: _ir.Type, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_LOAD_DWORD: _BUFFER_LOAD_DWORD

class _BUFFER_LOAD_DWORDX2(_core.Instruction):
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Load 8 bytes per lane from srsrc + vaddr + soffset + offset. Out-of-range lanes read 0.
        (srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> Int32x2, or dtype of the same width
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: type[_T], aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: _ir.Type, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_LOAD_DWORDX2: _BUFFER_LOAD_DWORDX2

class _BUFFER_LOAD_DWORDX3(_core.Instruction):
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Load 12 bytes per lane from srsrc + vaddr + soffset + offset. Out-of-range lanes read 0.
        (srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> Int32x3, or dtype of the same width
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: type[_T], aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: _ir.Type, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_LOAD_DWORDX3: _BUFFER_LOAD_DWORDX3

class _BUFFER_LOAD_DWORDX4(_core.Instruction):
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Load 16 bytes per lane from srsrc + vaddr + soffset + offset. Out-of-range lanes read 0.
        (srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> Int32x4, or dtype of the same width
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: type[_T], aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: _ir.Type, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_LOAD_DWORDX4: _BUFFER_LOAD_DWORDX4

class _BUFFER_LOAD_DWORD_LDS(_core.Instruction):
    def __call__(self, srsrc: _Address, lds_ptr: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, offset: _Immediate = 0, aux: _Immediate | str = 0, force: bool = False) -> None:
        """Each lane asynchronously reads 4 bytes from srsrc + vaddr + soffset + offset and writes to lds_ptr + offset + lane * 4. Reserve 4 bytes per lane in LDS, including padding. lds_ptr must be wave-uniform. Track completion with ASYNCMARK() / WAIT_ASYNCMARK(count=n).
        (srsrc !llvm.ptr<8> (buffer), lds_ptr !llvm.ptr<3> (lds), vaddr Int32, soffset Int32) -> None
        offset accepts 0..4095.
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16."""

BUFFER_LOAD_DWORD_LDS: _BUFFER_LOAD_DWORD_LDS

class _BUFFER_LOAD_UBYTE(_core.Instruction):
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Uint8:
        """Load 1 bytes per lane from srsrc + vaddr + soffset + offset. Out-of-range lanes read 0.
        (srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> Uint8, or dtype of the same width
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: type[_T], aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: _ir.Type, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_LOAD_UBYTE: _BUFFER_LOAD_UBYTE

class _BUFFER_LOAD_UBYTE_LDS(_core.Instruction):
    def __call__(self, srsrc: _Address, lds_ptr: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, offset: _Immediate = 0, aux: _Immediate | str = 0, force: bool = False) -> None:
        """Each lane asynchronously reads 1 bytes from srsrc + vaddr + soffset + offset and writes to lds_ptr + offset + lane * 4. Reserve 4 bytes per lane in LDS, including padding. lds_ptr must be wave-uniform. Track completion with ASYNCMARK() / WAIT_ASYNCMARK(count=n).
        (srsrc !llvm.ptr<8> (buffer), lds_ptr !llvm.ptr<3> (lds), vaddr Int32, soffset Int32) -> None
        offset accepts 0..4095.
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16."""

BUFFER_LOAD_UBYTE_LDS: _BUFFER_LOAD_UBYTE_LDS

class _BUFFER_LOAD_USHORT(_core.Instruction):
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Uint16:
        """Load 2 bytes per lane from srsrc + vaddr + soffset + offset. Out-of-range lanes read 0.
        (srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> Uint16, or dtype of the same width
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: type[_T], aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: _ir.Type, aux: _Immediate | str = 0, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, dtype: None = None, aux: _Immediate | str = 0, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

BUFFER_LOAD_USHORT: _BUFFER_LOAD_USHORT

class _BUFFER_LOAD_USHORT_LDS(_core.Instruction):
    def __call__(self, srsrc: _Address, lds_ptr: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, offset: _Immediate = 0, aux: _Immediate | str = 0, force: bool = False) -> None:
        """Each lane asynchronously reads 2 bytes from srsrc + vaddr + soffset + offset and writes to lds_ptr + offset + lane * 4. Reserve 4 bytes per lane in LDS, including padding. lds_ptr must be wave-uniform. Track completion with ASYNCMARK() / WAIT_ASYNCMARK(count=n).
        (srsrc !llvm.ptr<8> (buffer), lds_ptr !llvm.ptr<3> (lds), vaddr Int32, soffset Int32) -> None
        offset accepts 0..4095.
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16."""

BUFFER_LOAD_USHORT_LDS: _BUFFER_LOAD_USHORT_LDS

class _BUFFER_STORE_BYTE(_core.Instruction):
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, force: bool = False) -> None:
        """Store vdata to srsrc + vaddr + soffset + offset. Out-of-range lanes are dropped.
        (vdata Int8, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> None
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""

BUFFER_STORE_BYTE: _BUFFER_STORE_BYTE

class _BUFFER_STORE_DWORD(_core.Instruction):
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, force: bool = False) -> None:
        """Store vdata to srsrc + vaddr + soffset + offset. Out-of-range lanes are dropped.
        (vdata Int32, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> None
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""

BUFFER_STORE_DWORD: _BUFFER_STORE_DWORD

class _BUFFER_STORE_DWORDX2(_core.Instruction):
    def __call__(self, vdata: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, force: bool = False) -> None:
        """Store vdata to srsrc + vaddr + soffset + offset. Out-of-range lanes are dropped.
        (vdata Int32x2, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> None
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""

BUFFER_STORE_DWORDX2: _BUFFER_STORE_DWORDX2

class _BUFFER_STORE_DWORDX3(_core.Instruction):
    def __call__(self, vdata: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, force: bool = False) -> None:
        """Store vdata to srsrc + vaddr + soffset + offset. Out-of-range lanes are dropped.
        (vdata Int32x3, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> None
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""

BUFFER_STORE_DWORDX3: _BUFFER_STORE_DWORDX3

class _BUFFER_STORE_DWORDX4(_core.Instruction):
    def __call__(self, vdata: _Value, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, force: bool = False) -> None:
        """Store vdata to srsrc + vaddr + soffset + offset. Out-of-range lanes are dropped.
        (vdata Int32x4, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> None
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""

BUFFER_STORE_DWORDX4: _BUFFER_STORE_DWORDX4

class _BUFFER_STORE_SHORT(_core.Instruction):
    def __call__(self, vdata: _Scalar, srsrc: _Address, vaddr: _Scalar, soffset: _Scalar = 0, *, aux: _Immediate | str = 0, offset: _Immediate = 0, force: bool = False) -> None:
        """Store vdata to srsrc + vaddr + soffset + offset. Out-of-range lanes are dropped.
        (vdata Int16, srsrc !llvm.ptr<8> (buffer), vaddr Int32, soffset Int32) -> None
        aux accepts flags sc0=1, nt=2, swz=8, sc1=16.
        offset accepts 0..4095 (implies force=True)."""

BUFFER_STORE_SHORT: _BUFFER_STORE_SHORT

class _DS_ADD_F32(_core.Instruction):
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic fadd of data0 into LDS at addr.
        (data0 Float32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""

DS_ADD_F32: _DS_ADD_F32

class _DS_ADD_F64(_core.Instruction):
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic fadd of data0 into LDS at addr.
        (data0 Float64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""

DS_ADD_F64: _DS_ADD_F64

class _DS_ADD_RTN_F32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fadd of data0 into LDS at addr. Returns the previous value.
        (data0 Float32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_ADD_RTN_F32: _DS_ADD_RTN_F32

class _DS_ADD_RTN_F64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fadd of data0 into LDS at addr. Returns the previous value.
        (data0 Float64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_ADD_RTN_F64: _DS_ADD_RTN_F64

class _DS_ADD_RTN_U32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic add of data0 into LDS at addr. Returns the previous value.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_ADD_RTN_U32: _DS_ADD_RTN_U32

class _DS_ADD_RTN_U64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic add of data0 into LDS at addr. Returns the previous value.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_ADD_RTN_U64: _DS_ADD_RTN_U64

class _DS_ADD_U32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic add of data0 into LDS at addr.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_ADD_U32: _DS_ADD_U32

class _DS_ADD_U64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic add of data0 into LDS at addr.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_ADD_U64: _DS_ADD_U64

class _DS_AND_B32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic and of data0 into LDS at addr.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_AND_B32: _DS_AND_B32

class _DS_AND_B64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic and of data0 into LDS at addr.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_AND_B64: _DS_AND_B64

class _DS_AND_RTN_B32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic and of data0 into LDS at addr. Returns the previous value.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_AND_RTN_B32: _DS_AND_RTN_B32

class _DS_AND_RTN_B64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic and of data0 into LDS at addr. Returns the previous value.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_AND_RTN_B64: _DS_AND_RTN_B64

class _DS_BPERMUTE_B32(_core.Instruction):
    @_overload
    def __call__(self, addr: _Scalar, data0: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Each lane reads data0 of lane addr / 4 (modulo the wave size).
        (addr Int32, data0 Int32) -> type of data0"""
    @_overload
    def __call__(self, addr: _Scalar, data0: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

DS_BPERMUTE_B32: _DS_BPERMUTE_B32

class _DS_CMPST_RTN_B32(_core.Instruction):
    @_overload
    def __call__(self, data1: _Scalar, data0: _Value, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """In LDS at addr store data1 if memory equals data0. Returns the previous value.
        (data1 Int32, data0 type of data1, addr !llvm.ptr<3> (lds)) -> type of data1
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data1: _Scalar, data0: _Value, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_CMPST_RTN_B32: _DS_CMPST_RTN_B32

class _DS_CMPST_RTN_B64(_core.Instruction):
    @_overload
    def __call__(self, data1: _Scalar, data0: _Value, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """In LDS at addr store data1 if memory equals data0. Returns the previous value.
        (data1 Int64, data0 type of data1, addr !llvm.ptr<3> (lds)) -> type of data1
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data1: _Scalar, data0: _Value, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_CMPST_RTN_B64: _DS_CMPST_RTN_B64

class _DS_DEC_RTN_U32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic udec_wrap of data0 into LDS at addr. Returns the previous value.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_DEC_RTN_U32: _DS_DEC_RTN_U32

class _DS_DEC_RTN_U64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic udec_wrap of data0 into LDS at addr. Returns the previous value.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_DEC_RTN_U64: _DS_DEC_RTN_U64

class _DS_DEC_U32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic udec_wrap of data0 into LDS at addr.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_DEC_U32: _DS_DEC_U32

class _DS_DEC_U64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic udec_wrap of data0 into LDS at addr.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_DEC_U64: _DS_DEC_U64

class _DS_INC_RTN_U32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic uinc_wrap of data0 into LDS at addr. Returns the previous value.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_INC_RTN_U32: _DS_INC_RTN_U32

class _DS_INC_RTN_U64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic uinc_wrap of data0 into LDS at addr. Returns the previous value.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_INC_RTN_U64: _DS_INC_RTN_U64

class _DS_INC_U32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic uinc_wrap of data0 into LDS at addr.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_INC_U32: _DS_INC_U32

class _DS_INC_U64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic uinc_wrap of data0 into LDS at addr.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_INC_U64: _DS_INC_U64

class _DS_MAX_F32(_core.Instruction):
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic fmax of data0 into LDS at addr.
        (data0 Float32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""

DS_MAX_F32: _DS_MAX_F32

class _DS_MAX_F64(_core.Instruction):
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic fmax of data0 into LDS at addr.
        (data0 Float64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""

DS_MAX_F64: _DS_MAX_F64

class _DS_MAX_I32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic max of data0 into LDS at addr.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_MAX_I32: _DS_MAX_I32

class _DS_MAX_I64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic max of data0 into LDS at addr.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_MAX_I64: _DS_MAX_I64

class _DS_MAX_RTN_F32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fmax of data0 into LDS at addr. Returns the previous value.
        (data0 Float32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MAX_RTN_F32: _DS_MAX_RTN_F32

class _DS_MAX_RTN_F64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fmax of data0 into LDS at addr. Returns the previous value.
        (data0 Float64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MAX_RTN_F64: _DS_MAX_RTN_F64

class _DS_MAX_RTN_I32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic max of data0 into LDS at addr. Returns the previous value.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MAX_RTN_I32: _DS_MAX_RTN_I32

class _DS_MAX_RTN_I64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic max of data0 into LDS at addr. Returns the previous value.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MAX_RTN_I64: _DS_MAX_RTN_I64

class _DS_MAX_RTN_U32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic umax of data0 into LDS at addr. Returns the previous value.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MAX_RTN_U32: _DS_MAX_RTN_U32

class _DS_MAX_RTN_U64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic umax of data0 into LDS at addr. Returns the previous value.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MAX_RTN_U64: _DS_MAX_RTN_U64

class _DS_MAX_U32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic umax of data0 into LDS at addr.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_MAX_U32: _DS_MAX_U32

class _DS_MAX_U64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic umax of data0 into LDS at addr.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_MAX_U64: _DS_MAX_U64

class _DS_MIN_F32(_core.Instruction):
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic fmin of data0 into LDS at addr.
        (data0 Float32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""

DS_MIN_F32: _DS_MIN_F32

class _DS_MIN_F64(_core.Instruction):
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic fmin of data0 into LDS at addr.
        (data0 Float64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""

DS_MIN_F64: _DS_MIN_F64

class _DS_MIN_I32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic min of data0 into LDS at addr.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_MIN_I32: _DS_MIN_I32

class _DS_MIN_I64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic min of data0 into LDS at addr.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_MIN_I64: _DS_MIN_I64

class _DS_MIN_RTN_F32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fmin of data0 into LDS at addr. Returns the previous value.
        (data0 Float32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MIN_RTN_F32: _DS_MIN_RTN_F32

class _DS_MIN_RTN_F64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fmin of data0 into LDS at addr. Returns the previous value.
        (data0 Float64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True).
        data0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to data0 before the instruction."""
    @_overload
    def __call__(self, data0: _Scalar | _operands.SourceModifier, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MIN_RTN_F64: _DS_MIN_RTN_F64

class _DS_MIN_RTN_I32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic min of data0 into LDS at addr. Returns the previous value.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MIN_RTN_I32: _DS_MIN_RTN_I32

class _DS_MIN_RTN_I64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic min of data0 into LDS at addr. Returns the previous value.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MIN_RTN_I64: _DS_MIN_RTN_I64

class _DS_MIN_RTN_U32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic umin of data0 into LDS at addr. Returns the previous value.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MIN_RTN_U32: _DS_MIN_RTN_U32

class _DS_MIN_RTN_U64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic umin of data0 into LDS at addr. Returns the previous value.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_MIN_RTN_U64: _DS_MIN_RTN_U64

class _DS_MIN_U32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic umin of data0 into LDS at addr.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_MIN_U32: _DS_MIN_U32

class _DS_MIN_U64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic umin of data0 into LDS at addr.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_MIN_U64: _DS_MIN_U64

class _DS_OR_B32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic or of data0 into LDS at addr.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_OR_B32: _DS_OR_B32

class _DS_OR_B64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic or of data0 into LDS at addr.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_OR_B64: _DS_OR_B64

class _DS_OR_RTN_B32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic or of data0 into LDS at addr. Returns the previous value.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_OR_RTN_B32: _DS_OR_RTN_B32

class _DS_OR_RTN_B64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic or of data0 into LDS at addr. Returns the previous value.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_OR_RTN_B64: _DS_OR_RTN_B64

class _DS_PERMUTE_B32(_core.Instruction):
    @_overload
    def __call__(self, addr: _Scalar, data0: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Each lane sends its data0 to lane addr / 4 (modulo the wave size). Lanes with no sender read 0.
        (addr Int32, data0 Int32) -> type of data0"""
    @_overload
    def __call__(self, addr: _Scalar, data0: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

DS_PERMUTE_B32: _DS_PERMUTE_B32

class _DS_PK_ADD_BF16(_core.Instruction):
    def __call__(self, data0: _Value, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic fadd of data0 into LDS at addr.
        (data0 BFloat16x2, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_PK_ADD_BF16: _DS_PK_ADD_BF16

class _DS_PK_ADD_F16(_core.Instruction):
    def __call__(self, data0: _Value, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic fadd of data0 into LDS at addr.
        (data0 Float16x2, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_PK_ADD_F16: _DS_PK_ADD_F16

class _DS_PK_ADD_RTN_BF16(_core.Instruction):
    @_overload
    def __call__(self, data0: _Value, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fadd of data0 into LDS at addr. Returns the previous value.
        (data0 BFloat16x2, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Value, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_PK_ADD_RTN_BF16: _DS_PK_ADD_RTN_BF16

class _DS_PK_ADD_RTN_F16(_core.Instruction):
    @_overload
    def __call__(self, data0: _Value, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic fadd of data0 into LDS at addr. Returns the previous value.
        (data0 Float16x2, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Value, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_PK_ADD_RTN_F16: _DS_PK_ADD_RTN_F16

class _DS_READ_B128(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Load 16 bytes per lane from LDS at addr.
        (addr !llvm.ptr<3> (lds)) -> Int32x4, or dtype of the same width
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_B128: _DS_READ_B128

class _DS_READ_B32(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Int32:
        """Load 4 bytes per lane from LDS at addr.
        (addr !llvm.ptr<3> (lds)) -> Int32, or dtype of the same width
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_B32: _DS_READ_B32

class _DS_READ_B64(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Load 8 bytes per lane from LDS at addr.
        (addr !llvm.ptr<3> (lds)) -> Int32x2, or dtype of the same width
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_B64: _DS_READ_B64

class _DS_READ_B96(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Load 12 bytes per lane from LDS at addr.
        (addr !llvm.ptr<3> (lds)) -> Int32x3, or dtype of the same width
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_B96: _DS_READ_B96

class _DS_READ_I16(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Int32:
        """Load 2 bytes per lane from LDS at addr, extended to 32 bits.
        (addr !llvm.ptr<3> (lds)) -> Int32
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_I16: _DS_READ_I16

class _DS_READ_I8(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Int32:
        """Load 1 bytes per lane from LDS at addr, extended to 32 bits.
        (addr !llvm.ptr<3> (lds)) -> Int32
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_I8: _DS_READ_I8

class _DS_READ_U16(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Load 2 bytes per lane from LDS at addr, extended to 32 bits.
        (addr !llvm.ptr<3> (lds)) -> Uint32
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_U16: _DS_READ_U16

class _DS_READ_U8(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Load 1 bytes per lane from LDS at addr, extended to 32 bits.
        (addr !llvm.ptr<3> (lds)) -> Uint32
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_READ_U8: _DS_READ_U8

class _DS_SUB_RTN_U32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic sub of data0 into LDS at addr. Returns the previous value.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_SUB_RTN_U32: _DS_SUB_RTN_U32

class _DS_SUB_RTN_U64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic sub of data0 into LDS at addr. Returns the previous value.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_SUB_RTN_U64: _DS_SUB_RTN_U64

class _DS_SUB_U32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic sub of data0 into LDS at addr.
        (data0 Uint32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_SUB_U32: _DS_SUB_U32

class _DS_SUB_U64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic sub of data0 into LDS at addr.
        (data0 Uint64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_SUB_U64: _DS_SUB_U64

class _DS_SWIZZLE_B32(_core.Instruction):
    @_overload
    def __call__(self, addr: _Scalar, offset: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Swizzle addr across lanes by the 16-bit offset pattern: with bit 15 set, a quad permute (offset[7:0]); otherwise and / or / xor lane masks within 32 lanes (offset[4:0], [9:5], [14:10]).
        (addr Int32) -> type of addr
        offset accepts 0..65535."""
    @_overload
    def __call__(self, addr: _Scalar, offset: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

DS_SWIZZLE_B32: _DS_SWIZZLE_B32

class _DS_WRITE_B128(_core.Instruction):
    def __call__(self, data0: _Value, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 16 bytes per lane (data0) to LDS at addr.
        (data0 Int32x4, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_WRITE_B128: _DS_WRITE_B128

class _DS_WRITE_B16(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 2 bytes per lane (data0) to LDS at addr.
        (data0 Int16, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_WRITE_B16: _DS_WRITE_B16

class _DS_WRITE_B32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 4 bytes per lane (data0) to LDS at addr.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_WRITE_B32: _DS_WRITE_B32

class _DS_WRITE_B64(_core.Instruction):
    def __call__(self, data0: _Value, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 8 bytes per lane (data0) to LDS at addr.
        (data0 Int32x2, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_WRITE_B64: _DS_WRITE_B64

class _DS_WRITE_B8(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 1 bytes per lane (data0) to LDS at addr.
        (data0 Int8, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_WRITE_B8: _DS_WRITE_B8

class _DS_WRITE_B96(_core.Instruction):
    def __call__(self, data0: _Value, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 12 bytes per lane (data0) to LDS at addr.
        (data0 Int32x3, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_WRITE_B96: _DS_WRITE_B96

class _DS_WRXCHG_RTN_B32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic xchg of data0 into LDS at addr. Returns the previous value.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_WRXCHG_RTN_B32: _DS_WRXCHG_RTN_B32

class _DS_WRXCHG_RTN_B64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic xchg of data0 into LDS at addr. Returns the previous value.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_WRXCHG_RTN_B64: _DS_WRXCHG_RTN_B64

class _DS_XOR_B32(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic xor of data0 into LDS at addr.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_XOR_B32: _DS_XOR_B32

class _DS_XOR_B64(_core.Instruction):
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Atomic xor of data0 into LDS at addr.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> None
        offset accepts 0..65535 (implies force=True)."""

DS_XOR_B64: _DS_XOR_B64

class _DS_XOR_RTN_B32(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic xor of data0 into LDS at addr. Returns the previous value.
        (data0 Int32, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_XOR_RTN_B32: _DS_XOR_RTN_B32

class _DS_XOR_RTN_B64(_core.Instruction):
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Atomic xor of data0 into LDS at addr. Returns the previous value.
        (data0 Int64, addr !llvm.ptr<3> (lds)) -> type of data0
        offset accepts 0..65535 (implies force=True)."""
    @_overload
    def __call__(self, data0: _Scalar, addr: _Address, *, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

DS_XOR_RTN_B64: _DS_XOR_RTN_B64

class _GLOBAL_LOAD_DWORD(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Int32:
        """Load 4 bytes at a global pointer aligned to 4 bytes. In normal mode a wave-uniform address can select a scalar load.
        (addr !llvm.ptr<1> (global)) -> Int32, or dtype of the same width
        offset accepts -4096..4095 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

GLOBAL_LOAD_DWORD: _GLOBAL_LOAD_DWORD

class _GLOBAL_LOAD_DWORDX2(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Load 8 bytes at a global pointer aligned to 4 bytes. In normal mode a wave-uniform address can select a scalar load.
        (addr !llvm.ptr<1> (global)) -> Int32x2, or dtype of the same width
        offset accepts -4096..4095 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

GLOBAL_LOAD_DWORDX2: _GLOBAL_LOAD_DWORDX2

class _GLOBAL_LOAD_DWORDX3(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Load 12 bytes at a global pointer aligned to 4 bytes. In normal mode a wave-uniform address can select a scalar load.
        (addr !llvm.ptr<1> (global)) -> Int32x3, or dtype of the same width
        offset accepts -4096..4095 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

GLOBAL_LOAD_DWORDX3: _GLOBAL_LOAD_DWORDX3

class _GLOBAL_LOAD_DWORDX4(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Load 16 bytes at a global pointer aligned to 4 bytes. In normal mode a wave-uniform address can select a scalar load.
        (addr !llvm.ptr<1> (global)) -> Int32x4, or dtype of the same width
        offset accepts -4096..4095 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

GLOBAL_LOAD_DWORDX4: _GLOBAL_LOAD_DWORDX4

class _GLOBAL_LOAD_LDS_DWORD(_core.Instruction):
    def __call__(self, addr: _Address, lds_ptr: _Address, *, offset: _Immediate = 0, aux: _Immediate | str = 0, force: bool = False) -> None:
        """Each lane asynchronously reads 4 bytes from addr + offset and writes to lds_ptr + offset + lane * 4. Reserve 4 bytes per lane in LDS, including padding. lds_ptr must be wave-uniform. Track completion with ASYNCMARK() / WAIT_ASYNCMARK(count=n).
        (addr !llvm.ptr<1> (global), lds_ptr !llvm.ptr<3> (lds)) -> None
        offset accepts -4096..4095.
        aux accepts flags sc0=1, nt=2, sc1=16."""

GLOBAL_LOAD_LDS_DWORD: _GLOBAL_LOAD_LDS_DWORD

class _GLOBAL_LOAD_LDS_UBYTE(_core.Instruction):
    def __call__(self, addr: _Address, lds_ptr: _Address, *, offset: _Immediate = 0, aux: _Immediate | str = 0, force: bool = False) -> None:
        """Each lane asynchronously reads 1 bytes from addr + offset and writes to lds_ptr + offset + lane * 4. Reserve 4 bytes per lane in LDS, including padding. lds_ptr must be wave-uniform. Track completion with ASYNCMARK() / WAIT_ASYNCMARK(count=n).
        (addr !llvm.ptr<1> (global), lds_ptr !llvm.ptr<3> (lds)) -> None
        offset accepts -4096..4095.
        aux accepts flags sc0=1, nt=2, sc1=16."""

GLOBAL_LOAD_LDS_UBYTE: _GLOBAL_LOAD_LDS_UBYTE

class _GLOBAL_LOAD_LDS_USHORT(_core.Instruction):
    def __call__(self, addr: _Address, lds_ptr: _Address, *, offset: _Immediate = 0, aux: _Immediate | str = 0, force: bool = False) -> None:
        """Each lane asynchronously reads 2 bytes from addr + offset and writes to lds_ptr + offset + lane * 4. Reserve 4 bytes per lane in LDS, including padding. lds_ptr must be wave-uniform. Track completion with ASYNCMARK() / WAIT_ASYNCMARK(count=n).
        (addr !llvm.ptr<1> (global), lds_ptr !llvm.ptr<3> (lds)) -> None
        offset accepts -4096..4095.
        aux accepts flags sc0=1, nt=2, sc1=16."""

GLOBAL_LOAD_LDS_USHORT: _GLOBAL_LOAD_LDS_USHORT

class _GLOBAL_LOAD_UBYTE(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Uint8:
        """Load 1 bytes at a global pointer aligned to 1 bytes. In normal mode a wave-uniform address can select a scalar load.
        (addr !llvm.ptr<1> (global)) -> Uint8, or dtype of the same width
        offset accepts -4096..4095 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

GLOBAL_LOAD_UBYTE: _GLOBAL_LOAD_UBYTE

class _GLOBAL_LOAD_USHORT(_core.Instruction):
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Uint16:
        """Load 2 bytes at a global pointer aligned to 2 bytes. In normal mode a wave-uniform address can select a scalar load.
        (addr !llvm.ptr<1> (global)) -> Uint16, or dtype of the same width
        offset accepts -4096..4095 (implies force=True)."""
    @_overload
    def __call__(self, addr: _Address, *, dtype: type[_T], offset: _Immediate = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: _ir.Type, offset: _Immediate = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, addr: _Address, *, dtype: None = None, offset: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

GLOBAL_LOAD_USHORT: _GLOBAL_LOAD_USHORT

class _GLOBAL_STORE_BYTE(_core.Instruction):
    def __call__(self, data: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 1 bytes at a global pointer aligned to 1 bytes.
        (data Uint8, addr !llvm.ptr<1> (global)) -> None
        offset accepts -4096..4095 (implies force=True)."""

GLOBAL_STORE_BYTE: _GLOBAL_STORE_BYTE

class _GLOBAL_STORE_DWORD(_core.Instruction):
    def __call__(self, data: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 4 bytes at a global pointer aligned to 4 bytes.
        (data Int32, addr !llvm.ptr<1> (global)) -> None
        offset accepts -4096..4095 (implies force=True)."""

GLOBAL_STORE_DWORD: _GLOBAL_STORE_DWORD

class _GLOBAL_STORE_DWORDX2(_core.Instruction):
    def __call__(self, data: _Value, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 8 bytes at a global pointer aligned to 4 bytes.
        (data Int32x2, addr !llvm.ptr<1> (global)) -> None
        offset accepts -4096..4095 (implies force=True)."""

GLOBAL_STORE_DWORDX2: _GLOBAL_STORE_DWORDX2

class _GLOBAL_STORE_DWORDX3(_core.Instruction):
    def __call__(self, data: _Value, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 12 bytes at a global pointer aligned to 4 bytes.
        (data Int32x3, addr !llvm.ptr<1> (global)) -> None
        offset accepts -4096..4095 (implies force=True)."""

GLOBAL_STORE_DWORDX3: _GLOBAL_STORE_DWORDX3

class _GLOBAL_STORE_DWORDX4(_core.Instruction):
    def __call__(self, data: _Value, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 16 bytes at a global pointer aligned to 4 bytes.
        (data Int32x4, addr !llvm.ptr<1> (global)) -> None
        offset accepts -4096..4095 (implies force=True)."""

GLOBAL_STORE_DWORDX4: _GLOBAL_STORE_DWORDX4

class _GLOBAL_STORE_SHORT(_core.Instruction):
    def __call__(self, data: _Scalar, addr: _Address, *, offset: _Immediate = 0, force: bool = False) -> None:
        """Store 2 bytes at a global pointer aligned to 2 bytes.
        (data Uint16, addr !llvm.ptr<1> (global)) -> None
        offset accepts -4096..4095 (implies force=True)."""

GLOBAL_STORE_SHORT: _GLOBAL_STORE_SHORT

class _S_ADDC_U32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, scc: _Scalar, *, return_scc: _Literal[False] = False, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Operands must be wave-uniform.
        (ssrc0 Uint32, ssrc1 Uint32, scc Boolean) -> Uint32
        return_scc=True includes scc (Boolean).
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, scc: _Scalar, *, return_scc: _Literal[False] = False, out: _types.Tensor, force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, scc: _Scalar, *, return_scc: _Literal[True], out: None = None, force: bool = False) -> tuple[_numeric.Uint32, _numeric.Boolean]: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, scc: _Scalar, *, return_scc: _Literal[True], out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, scc: _Scalar, *, return_scc: bool = False, out: None = None, force: bool = False) -> _numeric.Uint32 | tuple[_numeric.Uint32, _numeric.Boolean]: ...

S_ADDC_U32: _S_ADDC_U32

class _S_ADDK_I32(_core.Instruction):
    @_overload
    def __call__(self, sdst: _Scalar, simm16: _Immediate, *, return_scc: _Literal[False] = False, out: None = None, force: bool = False) -> _numeric.Int32:
        """Operands must be wave-uniform.
        (sdst Int32) -> Int32
        return_scc=True includes scc (Boolean).
        simm16 accepts -32768..32767."""
    @_overload
    def __call__(self, sdst: _Scalar, simm16: _Immediate, *, return_scc: _Literal[False] = False, out: _types.Tensor, force: bool = False) -> None: ...
    @_overload
    def __call__(self, sdst: _Scalar, simm16: _Immediate, *, return_scc: _Literal[True], out: None = None, force: bool = False) -> tuple[_numeric.Int32, _numeric.Boolean]: ...
    @_overload
    def __call__(self, sdst: _Scalar, simm16: _Immediate, *, return_scc: _Literal[True], out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...
    @_overload
    def __call__(self, sdst: _Scalar, simm16: _Immediate, *, return_scc: bool = False, out: None = None, force: bool = False) -> _numeric.Int32 | tuple[_numeric.Int32, _numeric.Boolean]: ...

S_ADDK_I32: _S_ADDK_I32

class _S_ADD_I32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: None = None, force: bool = False) -> _numeric.Int32:
        """Operands must be wave-uniform.
        (ssrc0 Int32, ssrc1 Int32) -> Int32
        return_scc=True includes scc (Boolean).
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: _types.Tensor, force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: None = None, force: bool = False) -> tuple[_numeric.Int32, _numeric.Boolean]: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: bool = False, out: None = None, force: bool = False) -> _numeric.Int32 | tuple[_numeric.Int32, _numeric.Boolean]: ...

S_ADD_I32: _S_ADD_I32

class _S_ADD_U32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Operands must be wave-uniform.
        (ssrc0 Uint32, ssrc1 Uint32) -> Uint32
        return_scc=True includes scc (Boolean).
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: _types.Tensor, force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: None = None, force: bool = False) -> tuple[_numeric.Uint32, _numeric.Boolean]: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: bool = False, out: None = None, force: bool = False) -> _numeric.Uint32 | tuple[_numeric.Uint32, _numeric.Boolean]: ...

S_ADD_U32: _S_ADD_U32

class _S_AND_B32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: None = None, force: bool = False) -> _numeric.Int32:
        """Operands must be wave-uniform.
        (ssrc0 Int32, ssrc1 Int32) -> Int32
        return_scc=True includes scc (Boolean).
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: _types.Tensor, force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: None = None, force: bool = False) -> tuple[_numeric.Int32, _numeric.Boolean]: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: bool = False, out: None = None, force: bool = False) -> _numeric.Int32 | tuple[_numeric.Int32, _numeric.Boolean]: ...

S_AND_B32: _S_AND_B32

class _S_BARRIER(_core.Instruction):
    def __call__(self, *, force: bool = False) -> None:
        """Synchronize the waves of a workgroup without memory fences.
        () -> None"""

S_BARRIER: _S_BARRIER

class _S_BUFFER_LOAD_DWORD(_core.Instruction):
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: None = None, aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _numeric.Int32:
        """Scalar load from sbase + soffset. Both operands must be wave-uniform. Only the sc0 cache flag has an encoding.
        (sbase !llvm.ptr<8> (buffer), soffset Int32) -> Int32, or dtype of the same width
        aux accepts flags sc0=1, nt=2, sc1=16."""
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: type[_T], aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: _ir.Type, aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: None = None, aux: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

S_BUFFER_LOAD_DWORD: _S_BUFFER_LOAD_DWORD

class _S_BUFFER_LOAD_DWORDX16(_core.Instruction):
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: None = None, aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Scalar load from sbase + soffset. Both operands must be wave-uniform. Only the sc0 cache flag has an encoding.
        (sbase !llvm.ptr<8> (buffer), soffset Int32) -> Int32x16, or dtype of the same width
        aux accepts flags sc0=1, nt=2, sc1=16."""
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: type[_T], aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: _ir.Type, aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: None = None, aux: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

S_BUFFER_LOAD_DWORDX16: _S_BUFFER_LOAD_DWORDX16

class _S_BUFFER_LOAD_DWORDX2(_core.Instruction):
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: None = None, aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Scalar load from sbase + soffset. Both operands must be wave-uniform. Only the sc0 cache flag has an encoding.
        (sbase !llvm.ptr<8> (buffer), soffset Int32) -> Int32x2, or dtype of the same width
        aux accepts flags sc0=1, nt=2, sc1=16."""
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: type[_T], aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: _ir.Type, aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: None = None, aux: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

S_BUFFER_LOAD_DWORDX2: _S_BUFFER_LOAD_DWORDX2

class _S_BUFFER_LOAD_DWORDX4(_core.Instruction):
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: None = None, aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Scalar load from sbase + soffset. Both operands must be wave-uniform. Only the sc0 cache flag has an encoding.
        (sbase !llvm.ptr<8> (buffer), soffset Int32) -> Int32x4, or dtype of the same width
        aux accepts flags sc0=1, nt=2, sc1=16."""
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: type[_T], aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: _ir.Type, aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: None = None, aux: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

S_BUFFER_LOAD_DWORDX4: _S_BUFFER_LOAD_DWORDX4

class _S_BUFFER_LOAD_DWORDX8(_core.Instruction):
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: None = None, aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Scalar load from sbase + soffset. Both operands must be wave-uniform. Only the sc0 cache flag has an encoding.
        (sbase !llvm.ptr<8> (buffer), soffset Int32) -> Int32x8, or dtype of the same width
        aux accepts flags sc0=1, nt=2, sc1=16."""
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: type[_T], aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: _ir.Type, aux: _Immediate | str = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, sbase: _Address, soffset: _Scalar, *, dtype: None = None, aux: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

S_BUFFER_LOAD_DWORDX8: _S_BUFFER_LOAD_DWORDX8

class _S_CMP_EQ_U32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Boolean:
        """Compare two wave-uniform values and return the Boolean scalar condition.
        (ssrc0 Uint32, ssrc1 Uint32) -> Boolean
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

S_CMP_EQ_U32: _S_CMP_EQ_U32

class _S_CMP_EQ_U64(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Boolean:
        """Compare two wave-uniform values and return the Boolean scalar condition.
        (ssrc0 Uint64, ssrc1 Uint64) -> Boolean
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

S_CMP_EQ_U64: _S_CMP_EQ_U64

class _S_CMP_LE_U32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Boolean:
        """Compare two wave-uniform values and return the Boolean scalar condition.
        (ssrc0 Uint32, ssrc1 Uint32) -> Boolean
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

S_CMP_LE_U32: _S_CMP_LE_U32

class _S_CMP_LT_I32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Boolean:
        """Compare two wave-uniform values and return the Boolean scalar condition.
        (ssrc0 Int32, ssrc1 Int32) -> Boolean
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

S_CMP_LT_I32: _S_CMP_LT_I32

class _S_LOAD_DWORD(_core.Instruction):
    @_overload
    def __call__(self, sbase: _Address, *, dtype: None = None, soffset: _Immediate | _Value = 0, out: None = None, force: bool = False) -> _numeric.Int32:
        """Read from a wave-uniform constant pointer with an immediate or wave-uniform register byte offset.
        (sbase !llvm.ptr<4> (constant)) -> Int32, or dtype of the same width
        soffset accepts 0..1048575 or a register of type Int32."""
    @_overload
    def __call__(self, sbase: _Address, *, dtype: type[_T], soffset: _Immediate | _Value = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, sbase: _Address, *, dtype: _ir.Type, soffset: _Immediate | _Value = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, sbase: _Address, *, dtype: None = None, soffset: _Immediate | _Value = 0, out: _types.Tensor, force: bool = False) -> None: ...

S_LOAD_DWORD: _S_LOAD_DWORD

class _S_LOAD_DWORDX2(_core.Instruction):
    @_overload
    def __call__(self, sbase: _Address, *, dtype: None = None, soffset: _Immediate | _Value = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Read from a wave-uniform constant pointer with an immediate or wave-uniform register byte offset.
        (sbase !llvm.ptr<4> (constant)) -> Int32x2, or dtype of the same width
        soffset accepts 0..1048575 or a register of type Int32."""
    @_overload
    def __call__(self, sbase: _Address, *, dtype: type[_T], soffset: _Immediate | _Value = 0, out: None = None, force: bool = False) -> _T: ...
    @_overload
    def __call__(self, sbase: _Address, *, dtype: _ir.Type, soffset: _Immediate | _Value = 0, out: None = None, force: bool = False) -> _Any: ...
    @_overload
    def __call__(self, sbase: _Address, *, dtype: None = None, soffset: _Immediate | _Value = 0, out: _types.Tensor, force: bool = False) -> None: ...

S_LOAD_DWORDX2: _S_LOAD_DWORDX2

class _S_LSHL_B32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: None = None, force: bool = False) -> _numeric.Int32:
        """Operands must be wave-uniform.
        (ssrc0 Int32, ssrc1 Int32) -> Int32
        return_scc=True includes scc (Boolean).
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: _types.Tensor, force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: None = None, force: bool = False) -> tuple[_numeric.Int32, _numeric.Boolean]: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: bool = False, out: None = None, force: bool = False) -> _numeric.Int32 | tuple[_numeric.Int32, _numeric.Boolean]: ...

S_LSHL_B32: _S_LSHL_B32

class _S_LSHR_B32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: None = None, force: bool = False) -> _numeric.Int32:
        """Operands must be wave-uniform.
        (ssrc0 Int32, ssrc1 Int32) -> Int32
        return_scc=True includes scc (Boolean).
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: _types.Tensor, force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: None = None, force: bool = False) -> tuple[_numeric.Int32, _numeric.Boolean]: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: bool = False, out: None = None, force: bool = False) -> _numeric.Int32 | tuple[_numeric.Int32, _numeric.Boolean]: ...

S_LSHR_B32: _S_LSHR_B32

class _S_MIN_U32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Operands must be wave-uniform.
        (ssrc0 Uint32, ssrc1 Uint32) -> Uint32
        return_scc=True includes scc (Boolean).
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: _types.Tensor, force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: None = None, force: bool = False) -> tuple[_numeric.Uint32, _numeric.Boolean]: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: bool = False, out: None = None, force: bool = False) -> _numeric.Uint32 | tuple[_numeric.Uint32, _numeric.Boolean]: ...

S_MIN_U32: _S_MIN_U32

class _S_MOV_B32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Operands must be wave-uniform.
        (ssrc0 Int32) -> Int32
        Use inst.Literal(value) on ssrc0."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

S_MOV_B32: _S_MOV_B32

class _S_MUL_HI_U32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Operands must be wave-uniform.
        (ssrc0 Uint32, ssrc1 Uint32) -> Uint32
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

S_MUL_HI_U32: _S_MUL_HI_U32

class _S_MUL_I32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Operands must be wave-uniform.
        (ssrc0 Int32, ssrc1 Int32) -> Int32
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

S_MUL_I32: _S_MUL_I32

class _S_NOP(_core.Instruction):
    def __call__(self, simm16: _Immediate, *, force: bool = False) -> None:
        """Issue a no-op for simm16 + 1 cycles.
        () -> None
        simm16 accepts 0..7."""

S_NOP: _S_NOP

class _S_SETPRIO(_core.Instruction):
    def __call__(self, simm16: _Immediate, *, force: bool = False) -> None:
        """Set the wave priority. This ends the current machine scheduling region.
        () -> None
        simm16 accepts 0..3."""

S_SETPRIO: _S_SETPRIO

class _S_SLEEP(_core.Instruction):
    def __call__(self, simm16: _Immediate, *, force: bool = False) -> None:
        """Suspend this wave for the duration encoded by simm16.
        () -> None
        simm16 accepts 0..127."""

S_SLEEP: _S_SLEEP

class _S_SUB_I32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: None = None, force: bool = False) -> _numeric.Int32:
        """Operands must be wave-uniform.
        (ssrc0 Int32, ssrc1 Int32) -> Int32
        return_scc=True includes scc (Boolean).
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: _types.Tensor, force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: None = None, force: bool = False) -> tuple[_numeric.Int32, _numeric.Boolean]: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: bool = False, out: None = None, force: bool = False) -> _numeric.Int32 | tuple[_numeric.Int32, _numeric.Boolean]: ...

S_SUB_I32: _S_SUB_I32

class _S_SUB_U32(_core.Instruction):
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Operands must be wave-uniform.
        (ssrc0 Uint32, ssrc1 Uint32) -> Uint32
        return_scc=True includes scc (Boolean).
        Use inst.Literal(value) on ssrc0, ssrc1."""
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[False] = False, out: _types.Tensor, force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: None = None, force: bool = False) -> tuple[_numeric.Uint32, _numeric.Boolean]: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: _Literal[True], out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...
    @_overload
    def __call__(self, ssrc0: _Scalar | _operands.Literal, ssrc1: _Scalar | _operands.Literal, *, return_scc: bool = False, out: None = None, force: bool = False) -> _numeric.Uint32 | tuple[_numeric.Uint32, _numeric.Boolean]: ...

S_SUB_U32: _S_SUB_U32

class _S_WAITCNT(_core.Instruction):
    def __call__(self, *, vmcnt: _Immediate | None = None, lgkmcnt: _Immediate | None = None, expcnt: _Immediate | None = None, force: bool = False) -> None:
        """Wait for at most vmcnt (0..63) vector memory, lgkmcnt (0..15) LDS or scalar memory, and expcnt (0..7) export operations. Omitted counters are unconstrained, so S_WAITCNT() waits for nothing.
        () -> None
        vmcnt accepts Int32.
        lgkmcnt accepts Int32.
        expcnt accepts Int32."""

S_WAITCNT: _S_WAITCNT

class _V_ADDC_CO_U32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, out: None = None, force: bool = False) -> tuple[_numeric.Uint32, _numeric.Boolean]:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Uint32, src1 Uint32, src2 Boolean) -> (Uint32, Boolean)"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...

V_ADDC_CO_U32_e64: _V_ADDC_CO_U32_e64

class _V_ADD_CO_U32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> tuple[_numeric.Uint32, _numeric.Boolean]:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Uint32, src1 Uint32) -> (Uint32, Boolean)"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: tuple[_types.Tensor, _types.Tensor], force: bool = False) -> None: ...

V_ADD_CO_U32_e64: _V_ADD_CO_U32_e64

class _V_ADD_F16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float16:
        """Compute floating-point addition per lane.
        (src0 Float16, vsrc1 Float16) -> Float16
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_ADD_F16: _V_ADD_F16

class _V_ADD_F16_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float16:
        """Select V_ADD_F16_e32 in every scheduling mode.
        (src0 Float16, vsrc1 Float16) -> Float16
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_ADD_F16_e32: _V_ADD_F16_e32

class _V_ADD_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute floating-point addition per lane. With native modifiers and no explicit literal, force=True selects V_ADD_F32_e64.
        (src0 Float32, vsrc1 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_ADD_F32: _V_ADD_F32

class _V_ADD_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_ADD_F32_e32 in every scheduling mode.
        (src0 Float32, vsrc1 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_ADD_F32_e32: _V_ADD_F32_e32

class _V_ADD_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_ADD_F32_e64 in every scheduling mode.
        (src0 Float32, src1 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_ADD_F32_e64: _V_ADD_F32_e64

class _V_ADD_F64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float64:
        """Compute floating-point addition per lane.
        (src0 Float64, src1 Float64) -> Float64
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_ADD_F64: _V_ADD_F64

class _V_ADD_F64_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float64:
        """Select V_ADD_F64_e64 in every scheduling mode.
        (src0 Float64, src1 Float64) -> Float64
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_ADD_F64_e64: _V_ADD_F64_e64

class _V_ADD_U32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Compute integer addition per lane.
        (src0 Int32, vsrc1 Int32) -> Uint32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_ADD_U32: _V_ADD_U32

class _V_ADD_U32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Select V_ADD_U32_e32 in every scheduling mode.
        (src0 Int32, vsrc1 Int32) -> Uint32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_ADD_U32_e32: _V_ADD_U32_e32

class _V_ADD_U32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Select V_ADD_U32_e64 in every scheduling mode.
        (src0 Int32, src1 Int32) -> Uint32
        clamp accepts 0..1 (implies force=True)."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_ADD_U32_e64: _V_ADD_U32_e64

class _V_AND_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Compute bitwise AND per lane.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_AND_B32: _V_AND_B32

class _V_AND_B32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_AND_B32_e32 in every scheduling mode.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_AND_B32_e32: _V_AND_B32_e32

class _V_AND_B32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_AND_B32_e64 in every scheduling mode.
        (src0 Int32, src1 Int32) -> Int32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_AND_B32_e64: _V_AND_B32_e64

class _V_ASHRREV_I32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Compute arithmetic right shift per lane.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_ASHRREV_I32: _V_ASHRREV_I32

class _V_ASHRREV_I32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_ASHRREV_I32_e32 in every scheduling mode.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_ASHRREV_I32_e32: _V_ASHRREV_I32_e32

class _V_BFE_U32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Select V_BFE_U32_e64 in every scheduling mode.
        (src0 Int32, src1 Int32, src2 Int32) -> Uint32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_BFE_U32_e64: _V_BFE_U32_e64

class _V_CMP_EQ_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Uint64:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Float32, src1 Float32) -> Uint64
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CMP_EQ_F32_e64: _V_CMP_EQ_F32_e64

class _V_CMP_EQ_U32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint64:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Uint32, src1 Uint32) -> Uint64"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CMP_EQ_U32_e64: _V_CMP_EQ_U32_e64

class _V_CMP_GE_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Uint64:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Float32, src1 Float32) -> Uint64
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CMP_GE_F32_e64: _V_CMP_GE_F32_e64

class _V_CMP_LE_U32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Boolean:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Uint32, vsrc1 Uint32) -> Boolean
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CMP_LE_U32_e32: _V_CMP_LE_U32_e32

class _V_CMP_LE_U32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint64:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Uint32, src1 Uint32) -> Uint64"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CMP_LE_U32_e64: _V_CMP_LE_U32_e64

class _V_CMP_LT_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Boolean:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Float32, vsrc1 Float32) -> Boolean
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CMP_LT_F32_e32: _V_CMP_LT_F32_e32

class _V_CMP_LT_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Uint64:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Float32, src1 Float32) -> Uint64
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CMP_LT_F32_e64: _V_CMP_LT_F32_e64

class _V_CMP_LT_I32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint64:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Int32, src1 Int32) -> Uint64"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CMP_LT_I32_e64: _V_CMP_LT_I32_e64

class _V_CMP_LT_U32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint64:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Uint32, src1 Uint32) -> Uint64"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CMP_LT_U32_e64: _V_CMP_LT_U32_e64

class _V_CNDMASK_B32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, vsrc1: _Scalar, vcc: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Int32, vsrc1 Int32, vcc Boolean) -> Int32"""
    @_overload
    def __call__(self, src0: _Scalar, vsrc1: _Scalar, vcc: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CNDMASK_B32_e32: _V_CNDMASK_B32_e32

class _V_CNDMASK_B32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """A carry instruction returns (sum, per-lane carry). Comparisons and conditional selects use a wave64 Uint64 mask with e64 and a per-lane Boolean with implicit VCC in e32.
        (src0 Int32, src1 Int32, src2 Uint64) -> Int32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CNDMASK_B32_e64: _V_CNDMASK_B32_e64

class _V_CVT_F32_BF8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, byte_sel: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """(src0 Int32) -> Float32
        byte_sel accepts 0..3."""
    @_overload
    def __call__(self, src0: _Scalar, byte_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_F32_BF8: _V_CVT_F32_BF8

class _V_CVT_F32_FP8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, byte_sel: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """(src0 Int32) -> Float32
        byte_sel accepts 0..3."""
    @_overload
    def __call__(self, src0: _Scalar, byte_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_F32_FP8: _V_CVT_F32_FP8

class _V_CVT_F32_I32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_CVT_F32_I32_e32 in every scheduling mode.
        (src0 Int32) -> Float32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_F32_I32_e32: _V_CVT_F32_I32_e32

class _V_CVT_F32_U32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_CVT_F32_U32_e32 in every scheduling mode.
        (src0 Int32) -> Float32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_F32_U32_e32: _V_CVT_F32_U32_e32

class _V_CVT_I32_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_CVT_I32_F32_e32 in every scheduling mode.
        (src0 Float32) -> Int32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_I32_F32_e32: _V_CVT_I32_F32_e32

class _V_CVT_PKNORM_U16_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float32, src1 Float32) -> Uint16x2
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_PKNORM_U16_F32: _V_CVT_PKNORM_U16_F32

class _V_CVT_PKRTZ_F16_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float32, src1 Float32) -> Float16x2
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_PKRTZ_F16_F32: _V_CVT_PKRTZ_F16_F32

class _V_CVT_PK_BF8_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, vdst: _Scalar, word_sel: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(src0 Float32, src1 Float32, vdst Int32) -> Int32
        word_sel accepts 0..1.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, vdst: _Scalar, word_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_PK_BF8_F32: _V_CVT_PK_BF8_F32

class _V_CVT_PK_F32_BF8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, word_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32) -> Float32x2
        word_sel accepts 0..1."""
    @_overload
    def __call__(self, src0: _Scalar, word_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_PK_F32_BF8: _V_CVT_PK_F32_BF8

class _V_CVT_PK_F32_FP8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, word_sel: _Immediate, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Int32) -> Float32x2
        word_sel accepts 0..1."""
    @_overload
    def __call__(self, src0: _Scalar, word_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_PK_F32_FP8: _V_CVT_PK_F32_FP8

class _V_CVT_PK_FP8_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, vdst: _Scalar, word_sel: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(src0 Float32, src1 Float32, vdst Int32) -> Int32
        word_sel accepts 0..1.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, vdst: _Scalar, word_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_PK_FP8_F32: _V_CVT_PK_FP8_F32

class _V_CVT_SR_BF8_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, vdst: _Scalar, byte_sel: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(src0 Float32, src1 Int32, vdst Int32) -> Int32
        byte_sel accepts 0..3.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, vdst: _Scalar, byte_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SR_BF8_F32: _V_CVT_SR_BF8_F32

class _V_CVT_SR_FP8_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, vdst: _Scalar, byte_sel: _Immediate, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """(src0 Float32, src1 Int32, vdst Int32) -> Int32
        byte_sel accepts 0..3.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar, vdst: _Scalar, byte_sel: _Immediate, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_SR_FP8_F32: _V_CVT_SR_FP8_F32

class _V_CVT_U32_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Select V_CVT_U32_F32_e32 in every scheduling mode.
        (src0 Float32) -> Uint32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_CVT_U32_F32_e32: _V_CVT_U32_F32_e32

class _V_DOT2_F32_F16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = False, out: None = None, force: bool = False) -> _numeric.Float32:
        """src0[0] * src1[0] + src0[1] * src1[1] + src2. clamp saturates the result.
        (src0 Float16x2, src1 Float16x2, src2 Float32) -> Float32
        clamp accepts 0..1.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = False, out: _types.Tensor, force: bool = False) -> None: ...

V_DOT2_F32_F16: _V_DOT2_F32_F16

class _V_DOT2_I32_I16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar, *, clamp: _Immediate = False, out: None = None, force: bool = False) -> _numeric.Int32:
        """Signed dot product of two i16 pairs plus src2. clamp saturates the result.
        (src0 Int16x2, src1 Int16x2, src2 Int32) -> Int32
        clamp accepts 0..1."""
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar, *, clamp: _Immediate = False, out: _types.Tensor, force: bool = False) -> None: ...

V_DOT2_I32_I16: _V_DOT2_I32_I16

class _V_DOT2_U32_U16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar, *, clamp: _Immediate = False, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Unsigned dot product of two u16 pairs plus src2. clamp saturates the result.
        (src0 Uint16x2, src1 Uint16x2, src2 Uint32) -> Uint32
        clamp accepts 0..1."""
    @_overload
    def __call__(self, src0: _Value, src1: _Value, src2: _Scalar, *, clamp: _Immediate = False, out: _types.Tensor, force: bool = False) -> None: ...

V_DOT2_U32_U16: _V_DOT2_U32_U16

class _V_DOT4_I32_I8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, clamp: _Immediate = False, out: None = None, force: bool = False) -> _numeric.Int32:
        """Signed dot product of four packed i8 plus src2. clamp saturates the result.
        (src0 Int32, src1 Int32, src2 Int32) -> Int32
        clamp accepts 0..1."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, clamp: _Immediate = False, out: _types.Tensor, force: bool = False) -> None: ...

V_DOT4_I32_I8: _V_DOT4_I32_I8

class _V_DOT4_U32_U8(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, clamp: _Immediate = False, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Unsigned dot product of four packed u8 plus src2. clamp saturates the result.
        (src0 Uint32, src1 Uint32, src2 Uint32) -> Uint32
        clamp accepts 0..1."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, clamp: _Immediate = False, out: _types.Tensor, force: bool = False) -> None: ...

V_DOT4_U32_U8: _V_DOT4_U32_U8

class _V_DOT8_I32_I4(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, clamp: _Immediate = False, out: None = None, force: bool = False) -> _numeric.Int32:
        """Signed dot product of eight packed i4 plus src2. clamp saturates the result.
        (src0 Int32, src1 Int32, src2 Int32) -> Int32
        clamp accepts 0..1."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, clamp: _Immediate = False, out: _types.Tensor, force: bool = False) -> None: ...

V_DOT8_I32_I4: _V_DOT8_I32_I4

class _V_DOT8_U32_U4(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, clamp: _Immediate = False, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Unsigned dot product of eight packed u4 plus src2. clamp saturates the result.
        (src0 Uint32, src1 Uint32, src2 Uint32) -> Uint32
        clamp accepts 0..1."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, clamp: _Immediate = False, out: _types.Tensor, force: bool = False) -> None: ...

V_DOT8_U32_U4: _V_DOT8_U32_U4

class _V_EXP_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute rocdl.exp2 per lane. With native modifiers and no explicit literal, force=True selects V_EXP_F32_e64.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_EXP_F32: _V_EXP_F32

class _V_EXP_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_EXP_F32_e32 in every scheduling mode.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_EXP_F32_e32: _V_EXP_F32_e32

class _V_EXP_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_EXP_F32_e64 in every scheduling mode.
        (src0 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_EXP_F32_e64: _V_EXP_F32_e64

class _V_FMAC_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, vdst: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute llvm.intr.fma per lane.
        (src0 Float32, vsrc1 Float32, vdst Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        vdst accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vdst before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, vdst: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_FMAC_F32: _V_FMAC_F32

class _V_FMAC_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, vdst: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_FMAC_F32_e32 in every scheduling mode.
        (src0 Float32, vsrc1 Float32, vdst Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        vdst accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vdst before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, vdst: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_FMAC_F32_e32: _V_FMAC_F32_e32

class _V_FMA_F16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float16:
        """Compute llvm.intr.fma per lane.
        (src0 Float16, src1 Float16, src2 Float16) -> Float16
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_FMA_F16: _V_FMA_F16

class _V_FMA_F16_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, op_sel: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_FMA_F16_gfx9_e64 in every scheduling mode.
        (src0 Int32, src1 Int32, src2 Int32) -> Int32
        clamp accepts 0..1 (implies force=True).
        op_sel accepts 0..15 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, op_sel: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_FMA_F16_e64: _V_FMA_F16_e64

class _V_FMA_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute llvm.intr.fma per lane.
        (src0 Float32, src1 Float32, src2 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_FMA_F32: _V_FMA_F32

class _V_FMA_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_FMA_F32_e64 in every scheduling mode.
        (src0 Float32, src1 Float32, src2 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_FMA_F32_e64: _V_FMA_F32_e64

class _V_FMA_F64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float64:
        """Compute llvm.intr.fma per lane.
        (src0 Float64, src1 Float64, src2 Float64) -> Float64
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_FMA_F64: _V_FMA_F64

class _V_FMA_F64_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float64:
        """Select V_FMA_F64_e64 in every scheduling mode.
        (src0 Float64, src1 Float64, src2 Float64) -> Float64
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_FMA_F64_e64: _V_FMA_F64_e64

class _V_LOG_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute rocdl.log per lane. With native modifiers and no explicit literal, force=True selects V_LOG_F32_e64.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_LOG_F32: _V_LOG_F32

class _V_LOG_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_LOG_F32_e32 in every scheduling mode.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_LOG_F32_e32: _V_LOG_F32_e32

class _V_LOG_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_LOG_F32_e64 in every scheduling mode.
        (src0 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_LOG_F32_e64: _V_LOG_F32_e64

class _V_LSHLREV_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Compute vsrc1 << (src0 & 31) per lane.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_LSHLREV_B32: _V_LSHLREV_B32

class _V_LSHLREV_B32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_LSHLREV_B32_e32 in every scheduling mode.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_LSHLREV_B32_e32: _V_LSHLREV_B32_e32

class _V_LSHRREV_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Compute logical right shift per lane.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_LSHRREV_B32: _V_LSHRREV_B32

class _V_LSHRREV_B32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_LSHRREV_B32_e32 in every scheduling mode.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_LSHRREV_B32_e32: _V_LSHRREV_B32_e32

class _V_MAX3_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute llvm.maxnum per lane.
        (src0 Float32, src1 Float32, src2 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MAX3_F32: _V_MAX3_F32

class _V_MAX3_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_MAX3_F32_e64 in every scheduling mode.
        (src0 Float32, src1 Float32, src2 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MAX3_F32_e64: _V_MAX3_F32_e64

class _V_MAX_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute llvm.maxnum per lane. With native modifiers and no explicit literal, force=True selects V_MAX_F32_e64.
        (src0 Float32, vsrc1 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MAX_F32: _V_MAX_F32

class _V_MAX_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_MAX_F32_e32 in every scheduling mode.
        (src0 Float32, vsrc1 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MAX_F32_e32: _V_MAX_F32_e32

class _V_MAX_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_MAX_F32_e64 in every scheduling mode.
        (src0 Float32, src1 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MAX_F32_e64: _V_MAX_F32_e64

class _V_MBCNT_HI_U32_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """src1 + the set bits of src0 below this lane among lanes 32-63. V_MBCNT_HI_U32_B32(-1, V_MBCNT_LO_U32_B32(-1, 0)) is the lane id.
        (src0 Uint32, src1 Uint32) -> Uint32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MBCNT_HI_U32_B32: _V_MBCNT_HI_U32_B32

class _V_MBCNT_LO_U32_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """src1 + the set bits of src0 below this lane among lanes 0-31.
        (src0 Uint32, src1 Uint32) -> Uint32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MBCNT_LO_U32_B32: _V_MBCNT_LO_U32_B32

class _V_MED3_F16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Median of three (clamp(src0, src1, src2) when src1 <= src2).
        (src0 Float16, src1 Float16, src2 Float16) -> type of src0
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MED3_F16: _V_MED3_F16

class _V_MED3_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Median of three (clamp(src0, src1, src2) when src1 <= src2).
        (src0 Float32, src1 Float32, src2 Float32) -> type of src0
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MED3_F32: _V_MED3_F32

class _V_MFMA_F32_16X16X16_BF16(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 BFloat16x4, src1 BFloat16x4, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X16_BF16: _V_MFMA_F32_16X16X16_BF16

class _V_MFMA_F32_16X16X16_F16(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float16x4, src1 Float16x4, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X16_F16: _V_MFMA_F32_16X16X16_F16

class _V_MFMA_F32_16X16X1_4B_F32(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float32, src1 Float32, src2 Float32x16) -> type of src2
        cbsz accepts 0..2.
        abid accepts 0..3.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X1_4B_F32: _V_MFMA_F32_16X16X1_4B_F32

class _V_MFMA_F32_16X16X32_BF8_BF8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E5M2FNUZx8, src1 Float8E5M2FNUZx8, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X32_BF8_BF8: _V_MFMA_F32_16X16X32_BF8_BF8

class _V_MFMA_F32_16X16X32_BF8_FP8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E5M2FNUZx8, src1 Float8E4M3FNUZx8, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X32_BF8_FP8: _V_MFMA_F32_16X16X32_BF8_FP8

class _V_MFMA_F32_16X16X32_FP8_BF8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E4M3FNUZx8, src1 Float8E5M2FNUZx8, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X32_FP8_BF8: _V_MFMA_F32_16X16X32_FP8_BF8

class _V_MFMA_F32_16X16X32_FP8_FP8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E4M3FNUZx8, src1 Float8E4M3FNUZx8, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X32_FP8_FP8: _V_MFMA_F32_16X16X32_FP8_FP8

class _V_MFMA_F32_16X16X4_4B_BF16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 BFloat16x4, src1 BFloat16x4, src2 Float32x16) -> type of src2
        cbsz accepts 0..2.
        abid accepts 0..3.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X4_4B_BF16: _V_MFMA_F32_16X16X4_4B_BF16

class _V_MFMA_F32_16X16X4_4B_F16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float16x4, src1 Float16x4, src2 Float32x16) -> type of src2
        cbsz accepts 0..2.
        abid accepts 0..3.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X4_4B_F16: _V_MFMA_F32_16X16X4_4B_F16

class _V_MFMA_F32_16X16X4_F32(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float32, src1 Float32, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X4_F32: _V_MFMA_F32_16X16X4_F32

class _V_MFMA_F32_16X16X8_XF32(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float32x2, src1 Float32x2, src2 Float32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_16X16X8_XF32: _V_MFMA_F32_16X16X8_XF32

class _V_MFMA_F32_32X32X16_BF8_BF8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E5M2FNUZx8, src1 Float8E5M2FNUZx8, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X16_BF8_BF8: _V_MFMA_F32_32X32X16_BF8_BF8

class _V_MFMA_F32_32X32X16_BF8_FP8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E5M2FNUZx8, src1 Float8E4M3FNUZx8, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X16_BF8_FP8: _V_MFMA_F32_32X32X16_BF8_FP8

class _V_MFMA_F32_32X32X16_FP8_BF8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E4M3FNUZx8, src1 Float8E5M2FNUZx8, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X16_FP8_BF8: _V_MFMA_F32_32X32X16_FP8_BF8

class _V_MFMA_F32_32X32X16_FP8_FP8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float8E4M3FNUZx8, src1 Float8E4M3FNUZx8, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X16_FP8_FP8: _V_MFMA_F32_32X32X16_FP8_FP8

class _V_MFMA_F32_32X32X1_2B_F32(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float32, src1 Float32, src2 Float32x32) -> type of src2
        cbsz accepts 0..1.
        abid accepts 0..1.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X1_2B_F32: _V_MFMA_F32_32X32X1_2B_F32

class _V_MFMA_F32_32X32X2_F32(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float32, src1 Float32, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X2_F32: _V_MFMA_F32_32X32X2_F32

class _V_MFMA_F32_32X32X4_2B_BF16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 BFloat16x4, src1 BFloat16x4, src2 Float32x32) -> type of src2
        cbsz accepts 0..1.
        abid accepts 0..1.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X4_2B_BF16: _V_MFMA_F32_32X32X4_2B_BF16

class _V_MFMA_F32_32X32X4_2B_F16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float16x4, src1 Float16x4, src2 Float32x32) -> type of src2
        cbsz accepts 0..1.
        abid accepts 0..1.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X4_2B_F16: _V_MFMA_F32_32X32X4_2B_F16

class _V_MFMA_F32_32X32X4_XF32(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float32x2, src1 Float32x2, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X4_XF32: _V_MFMA_F32_32X32X4_XF32

class _V_MFMA_F32_32X32X8_BF16(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 BFloat16x4, src1 BFloat16x4, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X8_BF16: _V_MFMA_F32_32X32X8_BF16

class _V_MFMA_F32_32X32X8_F16(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float16x4, src1 Float16x4, src2 Float32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_32X32X8_F16: _V_MFMA_F32_32X32X8_F16

class _V_MFMA_F32_4X4X1_16B_F32(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float32, src1 Float32, src2 Float32x4) -> type of src2
        cbsz accepts 0..4.
        abid accepts 0..15.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_4X4X1_16B_F32: _V_MFMA_F32_4X4X1_16B_F32

class _V_MFMA_F32_4X4X4_16B_BF16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 BFloat16x4, src1 BFloat16x4, src2 Float32x4) -> type of src2
        cbsz accepts 0..4.
        abid accepts 0..15.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_4X4X4_16B_BF16: _V_MFMA_F32_4X4X4_16B_BF16

class _V_MFMA_F32_4X4X4_16B_F16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float16x4, src1 Float16x4, src2 Float32x4) -> type of src2
        cbsz accepts 0..4.
        abid accepts 0..15.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F32_4X4X4_16B_F16: _V_MFMA_F32_4X4X4_16B_F16

class _V_MFMA_F64_16X16X4_F64(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float64, src1 Float64, src2 Float64x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts flags neg_a=1, neg_b=2, neg_c=4.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F64_16X16X4_F64: _V_MFMA_F64_16X16X4_F64

class _V_MFMA_F64_4X4X4_4B_F64(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Float64, src1 Float64, src2 Float64) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts flags neg_a=1, neg_b=2, neg_c=4.
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src1 before the instruction.
        src2 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src2 before the instruction."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, src2: _Scalar | _operands.SourceModifier, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_F64_4X4X4_4B_F64: _V_MFMA_F64_4X4X4_4B_F64

class _V_MFMA_I32_16X16X32_I8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Int8x8, src1 Int8x8, src2 Int32x4) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_I32_16X16X32_I8: _V_MFMA_I32_16X16X32_I8

class _V_MFMA_I32_16X16X4_4B_I8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Int8x4, src1 Int8x4, src2 Int32x16) -> type of src2
        cbsz accepts 0..2.
        abid accepts 0..3.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_I32_16X16X4_4B_I8: _V_MFMA_I32_16X16X4_4B_I8

class _V_MFMA_I32_32X32X16_I8(_core.MmaInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Int8x8, src1 Int8x8, src2 Int32x16) -> type of src2
        cbsz accepts only 0.
        abid accepts only 0.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_I32_32X32X16_I8: _V_MFMA_I32_32X32X16_I8

class _V_MFMA_I32_32X32X4_2B_I8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Int8x4, src1 Int8x4, src2 Int32x32) -> type of src2
        cbsz accepts 0..1.
        abid accepts 0..1.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_I32_32X32X4_2B_I8: _V_MFMA_I32_32X32X4_2B_I8

class _V_MFMA_I32_4X4X4_16B_I8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Compute src0 * src1 + src2 over one wave. The result has the type of src2.

        cbsz broadcasts A to groups of 1 << cbsz blocks. The source abid must be smaller than the group.
        blgp permutes the B lanes. FP64 only supports blgp for negating operands.
        (src0 Int8x4, src1 Int8x4, src2 Int32x4) -> type of src2
        cbsz accepts 0..4.
        abid accepts 0..15.
        blgp accepts none=0, bcast_first_32=1, bcast_second_32=2, rotate_16_right=3, bcast_first_16=4, bcast_second_16=5, bcast_third_16=6, bcast_fourth_16=7."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, blgp: _Immediate | str = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MFMA_I32_4X4X4_16B_I8: _V_MFMA_I32_4X4X4_16B_I8

class _V_MIN_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute llvm.minnum per lane. With native modifiers and no explicit literal, force=True selects V_MIN_F32_e64.
        (src0 Float32, vsrc1 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MIN_F32: _V_MIN_F32

class _V_MIN_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_MIN_F32_e32 in every scheduling mode.
        (src0 Float32, vsrc1 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MIN_F32_e32: _V_MIN_F32_e32

class _V_MIN_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_MIN_F32_e64 in every scheduling mode.
        (src0 Float32, src1 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MIN_F32_e64: _V_MIN_F32_e64

class _V_MOV_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Compute src0 per lane.
        (src0 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MOV_B32: _V_MOV_B32

class _V_MOV_B32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_MOV_B32_e32 in every scheduling mode.
        (src0 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MOV_B32_e32: _V_MOV_B32_e32

class _V_MOV_B64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Int64:
        """Compute src0 per lane.
        (src0 Int64) -> Int64
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MOV_B64: _V_MOV_B64

class _V_MOV_B64_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Int64:
        """Select V_MOV_B64_e32 in every scheduling mode.
        (src0 Int64) -> Int64
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MOV_B64_e32: _V_MOV_B64_e32

class _V_MUL_F16(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float16:
        """Compute floating-point multiplication per lane.
        (src0 Float16, vsrc1 Float16) -> Float16
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_F16: _V_MUL_F16

class _V_MUL_F16_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float16:
        """Select V_MUL_F16_e32 in every scheduling mode.
        (src0 Float16, vsrc1 Float16) -> Float16
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_F16_e32: _V_MUL_F16_e32

class _V_MUL_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute floating-point multiplication per lane. With native modifiers and no explicit literal, force=True selects V_MUL_F32_e64.
        (src0 Float32, vsrc1 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_F32: _V_MUL_F32

class _V_MUL_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_MUL_F32_e32 in every scheduling mode.
        (src0 Float32, vsrc1 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_F32_e32: _V_MUL_F32_e32

class _V_MUL_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_MUL_F32_e64 in every scheduling mode.
        (src0 Float32, src1 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_F32_e64: _V_MUL_F32_e64

class _V_MUL_F64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float64:
        """Compute floating-point multiplication per lane.
        (src0 Float64, src1 Float64) -> Float64
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_F64: _V_MUL_F64

class _V_MUL_F64_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float64:
        """Select V_MUL_F64_e64 in every scheduling mode.
        (src0 Float64, src1 Float64) -> Float64
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_F64_e64: _V_MUL_F64_e64

class _V_MUL_HI_U32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Select V_MUL_HI_U32_e64 in every scheduling mode.
        (src0 Int32, src1 Int32) -> Uint32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_HI_U32_e64: _V_MUL_HI_U32_e64

class _V_MUL_I32_I24_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_MUL_I32_I24_e32 in every scheduling mode.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_I32_I24_e32: _V_MUL_I32_I24_e32

class _V_MUL_LO_U32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Compute integer multiplication per lane.
        (src0 Int32, src1 Int32) -> Uint32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_LO_U32: _V_MUL_LO_U32

class _V_MUL_LO_U32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Select V_MUL_LO_U32_e64 in every scheduling mode.
        (src0 Int32, src1 Int32) -> Uint32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_MUL_LO_U32_e64: _V_MUL_LO_U32_e64

class _V_NOP(_core.Instruction):
    def __call__(self, *, force: bool = False) -> None:
        """() -> None"""

V_NOP: _V_NOP

class _V_OR_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Compute bitwise OR per lane.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_OR_B32: _V_OR_B32

class _V_OR_B32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_OR_B32_e32 in every scheduling mode.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_OR_B32_e32: _V_OR_B32_e32

class _V_OR_B32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_OR_B32_e64 in every scheduling mode.
        (src0 Int32, src1 Int32) -> Int32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_OR_B32_e64: _V_OR_B32_e64

class _V_PERM_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Byte k of the result is byte src2[k] (0-7) of the 8 bytes {src0, src1} (src0 the high word). Selector values 8 and above give constants or sign fills.
        (src0 Int32, src1 Int32, src2 Int32) -> Int32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, src2: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_PERM_B32: _V_PERM_B32

class _V_PK_MUL_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Value, src1: _Value, *, out: None = None, force: bool = False) -> _types.Vector:
        """(src0 Float32x2, src1 Float32x2) -> Float32x2"""
    @_overload
    def __call__(self, src0: _Value, src1: _Value, *, out: _types.Tensor, force: bool = False) -> None: ...

V_PK_MUL_F32: _V_PK_MUL_F32

class _V_RCP_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute rocdl.rcp per lane. With native modifiers and no explicit literal, force=True selects V_RCP_F32_e64.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_RCP_F32: _V_RCP_F32

class _V_RCP_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_RCP_F32_e32 in every scheduling mode.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_RCP_F32_e32: _V_RCP_F32_e32

class _V_RCP_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_RCP_F32_e64 in every scheduling mode.
        (src0 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_RCP_F32_e64: _V_RCP_F32_e64

class _V_RCP_IFLAG_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_RCP_IFLAG_F32_e32 in every scheduling mode.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_RCP_IFLAG_F32_e32: _V_RCP_IFLAG_F32_e32

class _V_READFIRSTLANE_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """src0 of the first active lane, as a wave-uniform value.
        (src0 Int32) -> type of src0"""
    @_overload
    def __call__(self, src0: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_READFIRSTLANE_B32: _V_READFIRSTLANE_B32

class _V_READLANE_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Numeric | _types.Vector:
        """src0 of lane src1 (wave-uniform), as a wave-uniform value.
        (src0 Int32, src1 Int32) -> type of src0"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_READLANE_B32: _V_READLANE_B32

class _V_RSQ_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute rocdl.rsq per lane. With native modifiers and no explicit literal, force=True selects V_RSQ_F32_e64.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_RSQ_F32: _V_RSQ_F32

class _V_RSQ_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_RSQ_F32_e32 in every scheduling mode.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_RSQ_F32_e32: _V_RSQ_F32_e32

class _V_RSQ_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_RSQ_F32_e64 in every scheduling mode.
        (src0 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_RSQ_F32_e64: _V_RSQ_F32_e64

class _V_SMFMAC_F32_16X16X32_BF16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 BFloat16x4, src1 BFloat16x8, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..3."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X32_BF16: _V_SMFMAC_F32_16X16X32_BF16

class _V_SMFMAC_F32_16X16X32_F16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float16x4, src1 Float16x8, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..3."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X32_F16: _V_SMFMAC_F32_16X16X32_F16

class _V_SMFMAC_F32_16X16X64_BF8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2FNUZx8, src1 Float8E5M2FNUZx16, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X64_BF8_BF8: _V_SMFMAC_F32_16X16X64_BF8_BF8

class _V_SMFMAC_F32_16X16X64_BF8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2FNUZx8, src1 Float8E4M3FNUZx16, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X64_BF8_FP8: _V_SMFMAC_F32_16X16X64_BF8_FP8

class _V_SMFMAC_F32_16X16X64_FP8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNUZx8, src1 Float8E5M2FNUZx16, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X64_FP8_BF8: _V_SMFMAC_F32_16X16X64_FP8_BF8

class _V_SMFMAC_F32_16X16X64_FP8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNUZx8, src1 Float8E4M3FNUZx16, src2 Int32, vdst Float32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_16X16X64_FP8_FP8: _V_SMFMAC_F32_16X16X64_FP8_FP8

class _V_SMFMAC_F32_32X32X16_BF16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 BFloat16x4, src1 BFloat16x8, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..3."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X16_BF16: _V_SMFMAC_F32_32X32X16_BF16

class _V_SMFMAC_F32_32X32X16_F16(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float16x4, src1 Float16x8, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..3."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X16_F16: _V_SMFMAC_F32_32X32X16_F16

class _V_SMFMAC_F32_32X32X32_BF8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2FNUZx8, src1 Float8E5M2FNUZx16, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X32_BF8_BF8: _V_SMFMAC_F32_32X32X32_BF8_BF8

class _V_SMFMAC_F32_32X32X32_BF8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E5M2FNUZx8, src1 Float8E4M3FNUZx16, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X32_BF8_FP8: _V_SMFMAC_F32_32X32X32_BF8_FP8

class _V_SMFMAC_F32_32X32X32_FP8_BF8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNUZx8, src1 Float8E5M2FNUZx16, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X32_FP8_BF8: _V_SMFMAC_F32_32X32X32_FP8_BF8

class _V_SMFMAC_F32_32X32X32_FP8_FP8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Float8E4M3FNUZx8, src1 Float8E4M3FNUZx16, src2 Int32, vdst Float32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_F32_32X32X32_FP8_FP8: _V_SMFMAC_F32_32X32X32_FP8_FP8

class _V_SMFMAC_I32_16X16X64_I8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Int8x8, src1 Int8x16, src2 Int32, vdst Int32x4) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_I32_16X16X64_I8: _V_SMFMAC_I32_16X16X64_I8

class _V_SMFMAC_I32_32X32X32_I8(_core.MatrixInstruction):
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: None = None, force: bool = False) -> _types.Vector:
        """Sparse matrix multiply-add with 2:4 compressed src0, dense src1 and per-lane sparsity metadata src2.
        The hardware updates the registers holding vdst. The out tensor receives the result.
        Use vdst=acc, out=acc for an in-place update. Keeping the old value live may require a copy.
        With cbsz=0, abid selects the sparse index set. Nonzero cbsz uses the first set and requires abid=0.
        (src0 Int8x8, src1 Int8x16, src2 Int32, vdst Int32x16) -> type of vdst
        cbsz accepts 0..3.
        abid accepts 0..1."""
    @_overload
    def __call__(self, src0: _Fragment, src1: _Fragment, src2: _Scalar, vdst: _Fragment, *, cbsz: _Immediate = 0, abid: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SMFMAC_I32_32X32X32_I8: _V_SMFMAC_I32_32X32X32_I8

class _V_SQRT_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute rocdl.sqrt per lane. With native modifiers and no explicit literal, force=True selects V_SQRT_F32_e64.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_SQRT_F32: _V_SQRT_F32

class _V_SQRT_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_SQRT_F32_e32 in every scheduling mode.
        (src0 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, *, out: _types.Tensor, force: bool = False) -> None: ...

V_SQRT_F32_e32: _V_SQRT_F32_e32

class _V_SQRT_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_SQRT_F32_e64 in every scheduling mode.
        (src0 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SQRT_F32_e64: _V_SQRT_F32_e64

class _V_SUBREV_U32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Compute vsrc1 - src0 per lane.
        (src0 Int32, vsrc1 Int32) -> Uint32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_SUBREV_U32: _V_SUBREV_U32

class _V_SUBREV_U32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Select V_SUBREV_U32_e32 in every scheduling mode.
        (src0 Int32, vsrc1 Int32) -> Uint32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_SUBREV_U32_e32: _V_SUBREV_U32_e32

class _V_SUB_F32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Compute floating-point subtraction per lane. With native modifiers and no explicit literal, force=True selects V_SUB_F32_e64.
        (src0 Float32, vsrc1 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_SUB_F32: _V_SUB_F32

class _V_SUB_F32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_SUB_F32_e32 in every scheduling mode.
        (src0 Float32, vsrc1 Float32) -> Float32
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to src0 before the instruction.
        vsrc1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        Forced selection warns and applies the modifier to vsrc1 before the instruction.
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier | _operands.Literal, vsrc1: _Scalar | _operands.SourceModifier, *, out: _types.Tensor, force: bool = False) -> None: ...

V_SUB_F32_e32: _V_SUB_F32_e32

class _V_SUB_F32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Float32:
        """Select V_SUB_F32_e64 in every scheduling mode.
        (src0 Float32, src1 Float32) -> Float32
        clamp accepts 0..1 (implies force=True).
        src0 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS.
        src1 accepts Mod.ABS, Mod.NEG, Mod.NEG_ABS."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.SourceModifier, src1: _Scalar | _operands.SourceModifier, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SUB_F32_e64: _V_SUB_F32_e64

class _V_SUB_I32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_SUB_I32_e64 in every scheduling mode.
        (src0 Int32, src1 Int32) -> Int32
        clamp accepts 0..1 (implies force=True)."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SUB_I32_e64: _V_SUB_I32_e64

class _V_SUB_U32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Compute integer subtraction per lane.
        (src0 Int32, vsrc1 Int32) -> Uint32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_SUB_U32: _V_SUB_U32

class _V_SUB_U32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Select V_SUB_U32_e32 in every scheduling mode.
        (src0 Int32, vsrc1 Int32) -> Uint32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_SUB_U32_e32: _V_SUB_U32_e32

class _V_SUB_U32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, clamp: _Immediate = 0, out: None = None, force: bool = False) -> _numeric.Uint32:
        """Select V_SUB_U32_e64 in every scheduling mode.
        (src0 Int32, src1 Int32) -> Uint32
        clamp accepts 0..1 (implies force=True)."""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, clamp: _Immediate = 0, out: _types.Tensor, force: bool = False) -> None: ...

V_SUB_U32_e64: _V_SUB_U32_e64

class _V_XOR_B32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Compute bitwise XOR per lane.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_XOR_B32: _V_XOR_B32

class _V_XOR_B32_e32(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_XOR_B32_e32 in every scheduling mode.
        (src0 Int32, vsrc1 Int32) -> Int32
        Use inst.Literal(value) on src0."""
    @_overload
    def __call__(self, src0: _Scalar | _operands.Literal, vsrc1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_XOR_B32_e32: _V_XOR_B32_e32

class _V_XOR_B32_e64(_core.Instruction):
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: None = None, force: bool = False) -> _numeric.Int32:
        """Select V_XOR_B32_e64 in every scheduling mode.
        (src0 Int32, src1 Int32) -> Int32"""
    @_overload
    def __call__(self, src0: _Scalar, src1: _Scalar, *, out: _types.Tensor, force: bool = False) -> None: ...

V_XOR_B32_e64: _V_XOR_B32_e64

class _WAIT_ASYNCMARK(_core.Instruction):
    def __call__(self, *, count: _Immediate = 0, force: bool = False) -> None:
        """Wait for all but the last count groups closed by ASYNCMARK.
        () -> None
        count accepts 0..65535."""

WAIT_ASYNCMARK: _WAIT_ASYNCMARK
