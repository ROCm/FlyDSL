# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

from ..._mlir import ir
from ..._mlir._mlir_libs._mlirDialectsFlyROCDL import (
    MmaOpGFX11_WMMAType,
    MmaOpGFX120X_WMMAType,
    MmaOpGFX1250_WMMAType,
)
from ..._mlir.dialects import fly_rocdl
from ..._mlir.dialects import rocdl as mlir_rocdl
from ..._mlir.dialects.fly import AtomicOp, PointerType
from ..._mlir.dialects.fly_rocdl import (
    CopyOpCDNA3BufferAtomicType,
    CopyOpCDNA3BufferCopyLDSType,
    CopyOpCDNA3BufferCopyType,
    MmaOpCDNA3_MFMAType,
    MmaOpCDNA3_SMFMACType,
    TargetAddressSpace,
)
from ..._mlir.extras import types as T
from ...runtime.device import get_rocm_arch
from ..meta import dsl_loc_tracing
from ..numeric import Integer, Numeric
from ..primitive import cosize, get_iter, get_layout, get_scalar, make_ptr, make_view
from ..typing import (
    AddressSpace,
    Int16,
    Int32,
    Int64,
    Pointer,
    Tensor,
    Vector,
    as_ir_value,
    is_generic_address_space,
    is_target_address_space,
)
from .utils import normalize_s_waitcnt_field, require_lds_dma_support


@dsl_loc_tracing
def s_waitcnt(bitfield=None, *, vmcnt=None, lgkmcnt=None, expcnt=None):
    """Wait for named counters, or emit a legacy raw wait-counter bitfield."""
    if bitfield is not None:
        if vmcnt is not None or lgkmcnt is not None or expcnt is not None:
            raise TypeError("legacy raw s_waitcnt bitfield cannot be combined with non-None keyword arguments")
        return mlir_rocdl.s_waitcnt(normalize_s_waitcnt_field("bitfield", bitfield, 0xFFFF))

    # The architecture modules import this module, so import them here rather than at module scope.
    from . import cdna3, rdna3, rdna4

    arch = get_rocm_arch()
    if arch.startswith(("gfx942", "gfx950")):
        return cdna3.s_waitcnt(vmcnt=vmcnt, lgkmcnt=lgkmcnt, expcnt=expcnt)
    if arch.startswith("gfx11"):
        return rdna3.s_waitcnt(vmcnt=vmcnt, lgkmcnt=lgkmcnt, expcnt=expcnt)
    if arch.startswith("gfx120"):
        return rdna4.s_waitcnt(vmcnt=vmcnt, lgkmcnt=lgkmcnt, expcnt=expcnt)
    raise ValueError(
        f"s_waitcnt is not supported on target arch {arch!r}; supported: gfx942 (CDNA3), gfx950 (CDNA4), gfx11xx (RDNA3 / RDNA3.5), and gfx120x (RDNA4). "
    )


@dsl_loc_tracing
def asyncmark():
    """Close the current group of async operations (``rocdl.asyncmark``).

    Async LDS DMA copies (the ``*LoadAsyncLDS`` atoms, gfx1250 TDM / async global loads) are not
    tracked by the compiler's automatic wait insertion. Group them with this and drain them with
    :func:`wait_asyncmark`.
    """
    return mlir_rocdl.asyncmark()


@dsl_loc_tracing
def wait_asyncmark(count=0):
    """Wait until at most ``count`` async groups remain outstanding.

    ``count`` must be a compile time value: a Python ``int`` or a static DSL integer. ``count=0``
    drains every outstanding group; ``None`` maps to the maximum, which waits for nothing.
    """
    n = normalize_s_waitcnt_field("count", count, 0xFFFF)
    return mlir_rocdl.wait_asyncmark(ir.IntegerAttr.get(ir.IntegerType.get_signless(16), n))


def BufferCopy(bit_size, cache_modifier=0):
    """Create a CDNA3 buffer copy atom (cache_modifier: 0=cached, 2=nt).

    Current atom state:
    - `soffset` (`i32`), default zero
    """
    return CopyOpCDNA3BufferCopyType.get(bit_size, cache_modifier)


BufferCopy8b = lambda cache_modifier=0: CopyOpCDNA3BufferCopyType.get(8, cache_modifier)
BufferCopy16b = lambda cache_modifier=0: CopyOpCDNA3BufferCopyType.get(16, cache_modifier)
BufferCopy32b = lambda cache_modifier=0: CopyOpCDNA3BufferCopyType.get(32, cache_modifier)
BufferCopy64b = lambda cache_modifier=0: CopyOpCDNA3BufferCopyType.get(64, cache_modifier)
BufferCopy128b = lambda cache_modifier=0: CopyOpCDNA3BufferCopyType.get(128, cache_modifier)


def BufferCopyLDS(bit_size):
    """Create a CDNA3 buffer-to-LDS copy atom.

    ``bit_size`` must be 32 or 128. Only supports BufferDesc -> Shared address space direction.

    This atom is synchronous in the sense that the compiler inserts the ``vmcnt`` wait for you
    before the staged LDS data is read. If you want to insert ``vmcnt``, use the async counterparts
    instead: :func:`flydsl.expr.rocdl.cdna4.BufferLoadAsyncLDS` (same direction and state) or
    :func:`flydsl.expr.rocdl.cdna4.GlobalLoadAsyncLDS` (Global -> Shared). Those require explicit
    ``fx.rocdl.asyncmark()`` / ``fx.rocdl.wait_asyncmark(n)`` tracking.

    Current atom state:
    - `soffset` (`i32`), default zero
    - `imm_offset` (`i32`), default zero
    """
    require_lds_dma_support(f"BufferCopyLDS({bit_size})")
    return CopyOpCDNA3BufferCopyLDSType.get(bit_size)


BufferCopyLDS32b = lambda: BufferCopyLDS(32)
BufferCopyLDS128b = lambda: BufferCopyLDS(128)


def BufferCopyLDS64b():
    """Create a 64-bit CDNA3 buffer-to-LDS copy atom.

    .. deprecated::
        There is no 8-byte LDS DMA instruction on any AMD target: the transfer
        widths are 1/2/4 bytes, plus 12/16 bytes on gfx950. This entry point
        previously produced an atom that passed verification and then silently
        failed instruction selection, so the copy never happened. It now raises.

        Use :func:`BufferCopyLDS32b` or :func:`BufferCopyLDS128b` (gfx950)
        instead. Kept as a named export for one deprecation window; see
        ``docs/api_stability.md`` section 3.
    """
    raise ValueError(
        "BufferCopyLDS64b is deprecated and unsupported: there is no 8-byte LDS DMA "
        "instruction on any AMD target (widths are 1/2/4 bytes, plus 12/16 bytes on "
        "gfx950). It previously verified but silently failed instruction selection. "
        "Use BufferCopyLDS32b, or BufferCopyLDS128b on gfx950."
    )


def BufferAtomic(atomic_op, val_type):
    """Create a CDNA3 buffer atomic copy atom.

    Current atom state:
    - `soffset` (`i32`), default zero
    """
    ty = val_type.ir_type if hasattr(val_type, "ir_type") else val_type
    return CopyOpCDNA3BufferAtomicType.get(int(atomic_op), ty)


BufferAtomicAdd = lambda val_type: BufferAtomic(AtomicOp.Add, val_type)
BufferAtomicMax = lambda val_type: BufferAtomic(AtomicOp.Max, val_type)
BufferAtomicMin = lambda val_type: BufferAtomic(AtomicOp.Min, val_type)
BufferAtomicPkAdd = lambda val_type: BufferAtomic(AtomicOp.Add, T.vector(2, val_type.ir_type))


def MFMA(m, n, k, elem_ty_ab, elem_ty_b_or_acc=None, elem_ty_acc=None):
    """Create a CDNA3 MFMA atom. ``MFMA(m, n, k, ab, acc)`` gives A and B one element type, ``MFMA(m, n, k, a, b,
    acc)`` gives B its own; the accumulator defaults to f32."""
    if elem_ty_acc is None:
        elem_ty_b, elem_ty_acc = elem_ty_ab, elem_ty_b_or_acc
    else:
        elem_ty_b = elem_ty_ab if elem_ty_b_or_acc is None else elem_ty_b_or_acc
    ty_a = elem_ty_ab.ir_type if hasattr(elem_ty_ab, "ir_type") else elem_ty_ab
    ty_b = elem_ty_b.ir_type if hasattr(elem_ty_b, "ir_type") else elem_ty_b
    if elem_ty_acc is None:
        # default to f32
        ty_acc = T.f32()
    else:
        ty_acc = elem_ty_acc.ir_type if hasattr(elem_ty_acc, "ir_type") else elem_ty_acc
    return MmaOpCDNA3_MFMAType.get(m, n, k, ty_a, ty_b, ty_acc)


def _reject_unsigned_smfmac_type(ty: object) -> None:
    if isinstance(ty, type) and issubclass(ty, Integer) and not ty.signed:
        raise ValueError(
            f"CDNA3/CDNA4 SMFMAC integer instructions are signed i8 -> i32; unsigned type {ty.__name__} is unsupported"
        )


def _coerce_smfmac_numeric_for_shape_check(ty: type[Numeric] | ir.Type) -> type[Numeric] | None:
    if isinstance(ty, type) and issubclass(ty, Numeric):
        return ty
    try:
        return Numeric.from_ir_type(ty) if isinstance(ty, ir.Type) else None
    except (TypeError, ValueError):
        return None


def _build_smfmac_type(
    m: int,
    n: int,
    k: int,
    elem_ty_ab: type[Numeric] | ir.Type,
    elem_ty_b_or_acc: type[Numeric] | ir.Type | None = None,
    elem_ty_acc: type[Numeric] | ir.Type | None = None,
    *,
    abid: int = 0,
    what: str | None = None,
    shapes: dict | None = None,
) -> MmaOpCDNA3_SMFMACType:
    from .utils import _check_mfma_shape

    if isinstance(abid, bool) or not isinstance(abid, int):
        raise TypeError(f"SMFMAC abid must be an int, got {type(abid).__name__}")
    if elem_ty_acc is None:
        elem_ty_b, elem_ty_acc = elem_ty_ab, elem_ty_b_or_acc
    else:
        elem_ty_b = elem_ty_ab if elem_ty_b_or_acc is None else elem_ty_b_or_acc

    _reject_unsigned_smfmac_type(elem_ty_ab)
    _reject_unsigned_smfmac_type(elem_ty_b)
    if elem_ty_acc is not None:
        _reject_unsigned_smfmac_type(elem_ty_acc)

    if what is not None and shapes is not None:
        cls_a = _coerce_smfmac_numeric_for_shape_check(elem_ty_ab)
        cls_b = _coerce_smfmac_numeric_for_shape_check(elem_ty_b)
        if cls_a is not None and cls_b is not None:
            _check_mfma_shape(what, shapes, m, n, k, cls_a, cls_b)

    ty_a = elem_ty_ab.ir_type if hasattr(elem_ty_ab, "ir_type") else elem_ty_ab
    ty_b = elem_ty_b.ir_type if hasattr(elem_ty_b, "ir_type") else elem_ty_b
    if elem_ty_acc is None:
        ty_acc = T.i32() if (isinstance(ty_a, ir.IntegerType) and ty_a.width == 8) else T.f32()
    else:
        ty_acc = elem_ty_acc.ir_type if hasattr(elem_ty_acc, "ir_type") else elem_ty_acc
    return MmaOpCDNA3_SMFMACType.get(m, n, k, ty_a, ty_b, ty_acc, abid=abid)


def SMFMAC(
    m: int,
    n: int,
    k: int,
    elem_ty_ab: type[Numeric] | ir.Type,
    elem_ty_b_or_acc: type[Numeric] | ir.Type | None = None,
    elem_ty_acc: type[Numeric] | ir.Type | None = None,
    *,
    abid: int = 0,
) -> MmaOpCDNA3_SMFMACType:
    """Create a CDNA3/CDNA4 wave64 2:4 sparse SMFMAC atom type for ``(m, n, k)`` and ``elem_ty_ab``.

    Follows :func:`MFMA`'s 1/2/3-type positional convention (accumulator defaults to ``i32`` for
    signed ``Int8`` and ``f32`` otherwise) and dispatches to :func:`flydsl.expr.rocdl.cdna3.SMFMAC`
    on ``gfx942`` or :func:`flydsl.expr.rocdl.cdna4.SMFMAC` on ``gfx95*`` (or directly to the type
    verifier when no target arch is active). Operand A uses ``!fly.sparse_elem<2, elem_ty_a>`` and
    metadata E uses ``!fly.sparse_elem<8, i8>``; pass A to ``fx.gemm`` as ``[frag_a, frag_e]`` (or
    an explicit per-lane ``i32`` selector).

    Args:
        elem_ty_ab: Physical A element type (and B in 1/2-type forms); integer forms take signed ``Int8``.
        elem_ty_b_or_acc: Accumulator type in the 2-type form, or B element type in the 3-type form.
        elem_ty_acc: Accumulator type in the 3-type form.
        abid: Selector slice index within a packed 32-bit index VGPR (``0..32 // k_per_lane - 1``).

    Returns:
        The verified ``MmaOpCDNA3_SMFMACType`` for :func:`flydsl.expr.make_mma_atom`.
    """
    from . import cdna3, cdna4

    arch = get_rocm_arch() or ""
    if arch.startswith("gfx942"):
        return cdna3.SMFMAC(m, n, k, elem_ty_ab, elem_ty_b_or_acc, elem_ty_acc, abid=abid)
    if arch.startswith("gfx95"):
        return cdna4.SMFMAC(m, n, k, elem_ty_ab, elem_ty_b_or_acc, elem_ty_acc, abid=abid)
    if arch == "":
        return _build_smfmac_type(m, n, k, elem_ty_ab, elem_ty_b_or_acc, elem_ty_acc, abid=abid)
    raise ValueError(f"SMFMAC is not available on target arch {arch!r}; supported: gfx942 (CDNA3) and gfx95x (CDNA4).")


def WMMA(m, n, k, elem_ty_ab, elem_ty_acc=None, **kwargs):
    """Create an arch-appropriate WMMA atom.

    Supported kwargs:
        elem_ty_b: optional B operand type for mixed-type instructions; defaults
            to ``elem_ty_ab``. RDNA4 accepts every FP8(E4M3FN)/BF8(E5M2)
            combination.
        sign_a  (bool, default False): treat A operand as signed (iu8/iu4 only).
        sign_b  (bool, default False): treat B operand as signed (iu8/iu4 only).
        clamp   (bool, default False): saturate integer accumulator (iu8/iu4 only).
        mod_c   (int,  default 0):     I16 C-operand modifier (gfx1250 only).
    Forwarded to the arch-specific WMMA atom (MmaOpGFX11_WMMAType on gfx11,
    MmaOpGFX120X_WMMAType on gfx120x, MmaOpGFX1250_WMMAType on gfx1250).
    ``verify()`` still rejects sign_a/sign_b/clamp on floating-point paths
    (fp16/bf16/fp8), where the intrinsic has no such operands. On gfx120,
    integer forms are IU4 16x16x16 and 16x16x32, and IU8 16x16x16, all with
    i32 accumulator. Future WMMA ops for new architectures should extend
    kwargs here rather than growing the positional signature.
    """
    ty_a = elem_ty_ab.ir_type if hasattr(elem_ty_ab, "ir_type") else elem_ty_ab
    elem_ty_b = kwargs.pop("elem_ty_b", None)
    ty_b = ty_a if elem_ty_b is None else (elem_ty_b.ir_type if hasattr(elem_ty_b, "ir_type") else elem_ty_b)
    if elem_ty_acc is None:
        ty_acc = ir.F32Type.get()
    else:
        ty_acc = elem_ty_acc.ir_type if hasattr(elem_ty_acc, "ir_type") else elem_ty_acc

    # Arch-aware dispatch:
    #   * RDNA3 / RDNA3.5 (gfx1100..gfx1152) use the legacy v16-operand WMMA ABI.
    #   * RDNA4 (gfx1200 / gfx1201) and gfx1250 share the v8-operand ABI but not
    #     the instruction shapes: RDNA4 has the gfx11 16x16x16 forms, gfx1250 has
    #     16x16x32 (plus fp8 K=64/128) with mods/reuse operands. They therefore
    #     get separate atoms, matched on the disjoint gfx120x / gfx1250 prefixes
    #     rather than on a shared gfx12 one.

    arch = get_rocm_arch() or ""
    if arch.startswith("gfx11"):
        return MmaOpGFX11_WMMAType.get(m, n, k, ty_a, ty_b, ty_acc, **kwargs)
    if arch.startswith("gfx1250"):
        return MmaOpGFX1250_WMMAType.get(
            m,
            n,
            k,
            ty_a,
            ty_b,
            ty_acc,
            sign_a=bool(kwargs.get("sign_a", False)),
            sign_b=bool(kwargs.get("sign_b", False)),
            clamp=bool(kwargs.get("clamp", False)),
            mod_c=int(kwargs.get("mod_c", 0)),
        )
    if arch.startswith("gfx120"):
        return MmaOpGFX120X_WMMAType.get(
            m,
            n,
            k,
            ty_a,
            ty_b,
            ty_acc,
            sign_a=bool(kwargs.get("sign_a", False)),
            sign_b=bool(kwargs.get("sign_b", False)),
            clamp=bool(kwargs.get("clamp", False)),
        )
    raise ValueError(
        f"WMMA is not available on target arch {arch!r}; supported: gfx11xx (RDNA3 / RDNA3.5), gfx120x (RDNA4), and gfx1250. "
    )


def make_buffer_ptr(ptr: Pointer, num_records_bytes=None):
    """Construct a new buffer-resource (``BufferDesc``) pointer from a global
    pointer, for hardware OOB-checked loads / stores.

    ``num_records_bytes`` is the descriptor byte count. When supplied, RDNA
    selects descriptor ``OOB_SELECT=3`` so a raw buffer access outside that
    bound is suppressed. When ``None`` (default), the descriptor uses the max
    size ``0xFFFFFFFF`` and preserves the historical unchecked
    ``OOB_SELECT=2`` behavior.
    """
    if not is_generic_address_space(ptr.address_space, AddressSpace.Global):
        raise ValueError(f"make_buffer_ptr requires a global-address-space pointer, got {ptr.address_space}")

    elem_ty = ptr.element_type

    check_bounds = num_records_bytes is not None
    if num_records_bytes is None:
        num_records_bytes = Int64(0xFFFFFFFF)
    elif not isinstance(num_records_bytes, Int64):
        # Coerce to i64: ROCDL make.buffer.rsrc requires an i64 num_records operand.
        num_records_bytes = Int64(num_records_bytes)

    from ...runtime.device import is_rdna_arch

    arch = get_rocm_arch()
    flags = (7 << 12) | (4 << 15)
    if is_rdna_arch(arch):
        flags |= 1 << 24  # reserved bit, must be 1 on RDNA
        flags |= (3 if check_bounds else 2) << 28

    buf_ptr_ty = PointerType.get(
        elem_ty=elem_ty.ir_type,
        address_space=TargetAddressSpace.BufferDesc,
        alignment=ptr.alignment,
        swizzle=ptr.type.swizzle,
    )
    return make_ptr(
        buf_ptr_ty,
        [
            ptr,
            Int16(0).ir_value(),
            num_records_bytes.ir_value(),
            Int32(flags).ir_value(),
        ],
    )


def make_buffer_tensor(
    tensor: Tensor,
    max_size: bool = True,
    *,
    num_records_bytes=None,
) -> Tensor:
    """Construct a new buffer-resource-backed tensor from a global-pointer
    tensor, for hardware OOB-checked loads / stores and buffer_copy atoms
    (CDNA buffer copy); layout is unchanged. For the gfx1250 TDM DMA use
    :func:`flydsl.expr.rocdl.cdna5.make_tiled_tdm_atom` instead — TDM needs a raw
    VA, not a buffer resource.

    ``max_size=True`` (default) leaves RDNA bounds checking disabled and sets
    the descriptor size to ``0xFFFFFFFF``. Pass ``num_records_bytes`` to enable
    checking against an explicit byte count. Otherwise, with
    ``max_size=False``, the byte count is derived at runtime from
    ``cosize(layout) * elem_bytes`` and checking is enabled.
    """
    elem_ty = tensor.element_type

    ptr = get_iter(tensor)
    layout = get_layout(tensor)

    if num_records_bytes is None and not max_size:
        # Derive the byte count in Int64 from the physical layout footprint so
        # large tensors do not overflow 32-bit cosize * raw_bits arithmetic.
        raw_bits = getattr(elem_ty, "raw_width", elem_ty.width)
        sparsity = getattr(elem_ty, "sparsity", 1)
        den_bits = 8 * sparsity
        cosize_elems = Int64(get_scalar(cosize(layout)))
        if raw_bits % den_bits == 0:
            num_records_bytes = cosize_elems * (raw_bits // den_bits)
        else:
            num_records_bytes = (cosize_elems * raw_bits + (den_bits - 1)) // den_bits

    buf_ptr = make_buffer_ptr(ptr, num_records_bytes=num_records_bytes)
    return make_view(buf_ptr, layout)


@dsl_loc_tracing
def get_buffer_rsrc(ptr: Pointer):
    """Extract the raw ROCDL buffer resource (``!llvm.ptr<8>``) from a
    buffer-descriptor pointer.

    ``ptr`` must be a buffer-descriptor pointer, e.g. the value produced by
    :func:`make_buffer_ptr` or the iterator of a :func:`make_buffer_tensor`
    result.
    """
    if not is_target_address_space(ptr.address_space, TargetAddressSpace.BufferDesc):
        raise ValueError(f"get_buffer_rsrc requires a buffer-descriptor pointer, got {ptr.address_space}")

    return fly_rocdl.get_buffer_rsrc(ptr)


_S_BUFFER_LOAD_COUNTS = (1, 2, 4, 8, 16)


@dsl_loc_tracing
def s_buffer_load(
    ptr: Pointer,
    offset,
    *,
    count: int = 1,
    cache_modifier: int = 0,
) -> Int32 | Vector:
    """Load wave-uniform i32 data through an AMD buffer descriptor.

    ``offset`` is measured in i32 elements; the intrinsic receives its byte
    offset after multiplying by four. ``count`` is the number of i32 words:
    1 gives an ``i32`` result, 2, 4, 8 or 16 a ``vector<count x i32>``
    (``s_buffer_load_dword`` .. ``s_buffer_load_dwordx16``). The address must
    be uniform across the wave so the load can use scalar memory (SMEM).

    The load is emitted as ``rocdl.ptr.s.buffer.load``
    (``llvm.amdgcn.ptr.s.buffer.load`` on the ``ptr addrspace(8)`` resource,
    marked ``!invariant.load``). Its memory operand is in the buffer-resource
    address space, so the backend does not treat it as a possible LDS read
    and does not wait (``vmcnt``) on in-flight LDS DMA before it, as it does
    for the legacy ``<4 x i32>`` ``llvm.amdgcn.s.buffer.load``. The data must
    not be written while the kernel runs.

    Args:
        ptr: Buffer-descriptor pointer from :func:`make_buffer_ptr`, or the
            iterator of a :func:`make_buffer_tensor`.
        offset: i32 element offset from the descriptor base.
        count: Number of i32 words to load (1, 2, 4, 8 or 16).
        cache_modifier: AMD cache-policy operand (0 by default).

    Returns:
        ``fx.Int32`` for one word, else an ``fx.Vector`` of ``count``
        ``fx.Int32`` words.

    Raises:
        TypeError: If ``ptr`` is not an ``fx.Pointer``.
        ValueError: If ``ptr`` is not a buffer descriptor or ``count`` is unsupported.
    """
    if not isinstance(count, int) or isinstance(count, bool) or count not in _S_BUFFER_LOAD_COUNTS:
        raise ValueError(f"s_buffer_load count must be one of {_S_BUFFER_LOAD_COUNTS}, got {count}")
    if not isinstance(ptr, Pointer):
        raise TypeError(f"s_buffer_load requires a buffer-descriptor pointer, got {type(ptr).__name__}")

    rsrc = get_buffer_rsrc(ptr)
    i32 = ir.IntegerType.get_signless(32)
    result_type = i32 if count == 1 else ir.VectorType.get([count], i32)
    byte_offset = (Int32(offset) * Int32(4)).ir_value()
    result = mlir_rocdl.ptr_s_buffer_load(
        result_type,
        rsrc,
        byte_offset,
        aux=ir.IntegerAttr.get(i32, cache_modifier),
    )
    return Int32(result) if count == 1 else Vector(result, dtype=Int32)


@dsl_loc_tracing
def cvt_pk_bf16_f32(src_a_f32, src_b_f32):
    """gfx950: v_cvt_pk_bf16_f32 vdst, vsrc0, vsrc1.

    Pack two f32 values into 2xbf16 in i32.
    dst[15:0] = bf16(src_a), dst[31:16] = bf16(src_b).

    A truncation of the pair, not inline asm: LLVM selects it as the one
    instruction on gfx950 and inserts the wait states it needs next to an MFMA,
    which its hazard recognizer does not do for inline asm.
    """
    from ..._mlir.dialects import vector
    from ..utils.arith import fp_to_fp

    pair = vector.from_elements(
        ir.VectorType.get([2], ir.F32Type.get()), [as_ir_value(src_a_f32), as_ir_value(src_b_f32)]
    )
    packed = vector.bitcast(ir.VectorType.get([1], ir.IntegerType.get_signless(32)), fp_to_fp(pair, ir.BF16Type.get()))
    return vector.extract(packed, static_position=[0], dynamic_position=[])
