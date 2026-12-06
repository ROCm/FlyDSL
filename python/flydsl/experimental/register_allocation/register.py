# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Implementation of :mod:`flydsl.experimental.register_allocation`."""

import json
import weakref
from dataclasses import asdict, dataclass, field
from math import prod
from typing import List, Optional

from ...expr.meta import dsl_loc_tracing
from ...expr.struct import Arena, Storage

__all__ = [
    "RegisterClass",
    "RegisterRange",
    "RegisterAllocator",
    "register_place",
    "register_value",
    "anchor",
    "RegisterGroup",
    "RegisterCap",
    "RegisterPlan",
    "register_plan",
    "share",
    "separate",
    "ring",
    "cap",
    "kernel_caps",
]

# Width of a resource pointer that register_value places: an AMD buffer
# resource, the only one lowering accepts, is four 32-bit registers.
_RESOURCE_BITS = 128


@dataclass(frozen=True)
class RegisterClass:
    """Symbolic reference to an LLVM register class, resolved during lowering.

    Only the target and TableGen class names and the member width are stored,
    never LLVM's numeric class IDs, which vary across LLVM versions. Placement
    numbers index the ordered members of the class. Creating a descriptor does
    not imply that the backend supports placement in it; lowering checks the
    class and its width.

    Attributes:
        target: LLVM target architecture name, such as ``"amdgcn"``.
        name: LLVM TableGen register class name, such as ``"VGPR_32"``.
        register_bits: Width in bits of one class member, such as ``32``.
    """

    target: str
    name: str
    register_bits: int

    def __post_init__(self):
        for value in (self.target, self.name):
            if (
                not isinstance(value, str)
                or not value
                or not value.isascii()
                or any(ord(c) < 32 or ord(c) >= 127 for c in value)
            ):
                raise ValueError("register class target and name must be nonempty printable ASCII strings")

    def ir_attr(self):
        from ..._mlir import ir

        return ir.Attribute.parse(f'#fly.register_class<"{self.target}", "{self.name}", {self.register_bits}>')

    def __getitem__(self, registers):
        """Selects registers of the class for ``register_value``.

        ``cls[a:b](value)`` is ``register_value(value, cls, start_idx=a)`` for
        a value that fits in registers ``a`` to ``b - 1``; ``cls[n]`` is
        ``cls[n:n + 1]``::

            bias = reg.rocdl.SGPR32[40](bias)  # s40, at most 32 bits
            acc = reg.rocdl.VGPR32[64:68](acc)  # v64-v67, at most 128 bits
            gA = reg.rocdl.SGPR32[36:40](gA)  # buffer resource of gA in s36-s39

        Args:
            registers: A register, or a range of registers with a start and a
                stop and no step.

        Returns:
            A ``RegisterRange``: called with a value, it places the value and
            returns the placed value.
        """
        if not isinstance(registers, slice):
            registers = slice(registers, registers + 1)
        if registers.start is None or registers.stop is None or registers.step is not None:
            raise ValueError(
                "a register range takes a start and a stop, and no step. fix: write the range as [start:stop]"
            )
        return RegisterRange(self, registers.start, registers.stop - registers.start)


@dataclass(frozen=True)
class RegisterRange:
    """Registers ``start`` to ``start + count - 1`` of a register class.

    ``register_class[a:b]`` makes one. Calling it with a value places the
    value there, as ``register_value`` does, after checking that the value
    fits. Code that takes a range as an argument, such as an ``out=``
    parameter, reads the class and the registers from the attributes.

    Attributes:
        register_class: The register class.
        start: Class member index of the first register.
        count: Number of registers.
    """

    register_class: RegisterClass
    start: int
    count: int

    @property
    def stop(self) -> int:
        """Class member index after the last register."""
        return self.start + self.count

    def __call__(self, value):
        from ..._mlir import ir
        from ...expr.typing import as_ir_value

        ty = as_ir_value(value).type
        if hasattr(ty, "address_space"):
            bits = _RESOURCE_BITS  # register_value rejects every other pointer
        else:
            bits = ty.element_type.width * prod(ty.shape) if isinstance(ty, ir.VectorType) else ty.width
        capacity = self.count * self.register_class.register_bits
        if bits > capacity:
            name = self.register_class.name
            needed = -(-bits // self.register_class.register_bits)
            raise ValueError(
                f"{name}[{self.start}:{self.stop}] holds {capacity} bits, but the value has {bits}. "
                f"fix: write a range of at least {needed} registers, {name}[{self.start}:{self.start + needed}]"
            )
        return register_value(value, self.register_class, start_idx=self.start)


class RegisterAllocator(Arena):
    """Allocator of register-memory ``Storage[T]`` placed in one register class.

    The allocator has the ``allocate(T)`` / ``Storage[T]`` interface of
    ``SharedAllocator``, with sizes and alignments in bytes. Each ``allocate``
    call creates independent register memory, so there is no common base
    pointer and no ``free``.

    Attributes:
        register_class: The ``RegisterClass`` of every allocation.
        start_idx: The class member index where numbering starts.
    """

    def __init__(self, register_class: RegisterClass, start_idx: int):
        """Initializes the allocator.

        Args:
            register_class: Register class of every allocation.
            start_idx: Class member index of the first allocation.
        """
        if not isinstance(register_class, RegisterClass):
            raise TypeError("register_class must be a RegisterClass descriptor")
        if isinstance(start_idx, bool) or not isinstance(start_idx, int) or not start_idx >= 0:
            raise ValueError("start_idx must be a nonnegative signed register class index")

        bits = register_class.register_bits
        if bits % 8:
            raise ValueError(
                "RegisterAllocator requires byte-addressable register class members. "
                "fix: use a register class whose registers are a whole number of bytes, such as VGPR32"
            )
        self.register_class = register_class
        self.start_idx = start_idx
        self._register_bytes = bits // 8
        super().__init__(base_alignment=self._register_bytes)

    @property
    def base_ptr(self):
        """Not available: each allocation has its own pointer."""
        raise RuntimeError(
            "RegisterAllocator creates an independent pointer for each allocation. "
            "fix: use the storage that allocate() returns for the allocation"
        )

    @dsl_loc_tracing
    def allocate(self, storable_or_int, alignment=None):
        """Allocates register memory for one Storable value.

        The allocation starts at the first class member index, at or after
        ``start_idx`` plus the space already allocated, that satisfies its
        alignment. An allocation with a nonzero size is placed through
        ``register_place``.

        Args:
            storable_or_int: A Storable type ``T``, or a positive byte count
                (an ``int`` or a compile-time ``Numeric``) that allocates
                ``Array[Uint8, n]``.
            alignment: Minimum alignment in bytes, a power of two. The
                allocation uses the larger of this and ``dsl_align_of(T)``,
                which is the class member size for a byte count.

        Returns:
            ``Storage[T]`` over the new register memory.
        """
        from math import lcm

        from ..._mlir import ir
        from ...compiler.protocol import dsl_align_of, dsl_size_of
        from ...expr.numeric import Numeric, Uint8
        from ...expr.primitive import make_ptr
        from ...expr.typing import AddressSpace, Array, PointerType

        if isinstance(storable_or_int, Numeric) and not isinstance(storable_or_int.value, ir.Value):
            storable_or_int = int(storable_or_int.value)
        if isinstance(storable_or_int, bool):
            raise TypeError("allocation size must not be bool")

        raw = isinstance(storable_or_int, int)
        if raw and storable_or_int <= 0:
            raise ValueError("allocation size must be positive")

        storable = Array[Uint8, storable_or_int] if raw else storable_or_int
        nbytes = dsl_size_of(storable)
        natural = self._base_alignment if raw else dsl_align_of(storable)

        for value in (natural, alignment if alignment is not None else natural):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value & (value - 1):
                raise ValueError("alignment must be a positive power of two in bytes")
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
            raise ValueError("Storable size must be a nonnegative integer in bytes")

        align = max(natural, alignment or natural)
        unit = self._register_bytes
        placement_align = lcm(align, unit)
        origin = self.start_idx * unit
        absolute = origin + self._offset
        begin = (absolute + placement_align - 1) // placement_align * placement_align
        size = (nbytes + unit - 1) // unit * unit
        start = begin // unit

        ptr_ty = PointerType.get(elem_ty=Uint8.ir_type, address_space=AddressSpace.Register, alignment=align)
        attrs = ir.DictAttr.get({"allocSize": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), size)})
        ptr = make_ptr(ptr_ty, [], dict_attrs=attrs)
        if size:
            register_place(ptr, self.register_class, start_idx=start)
        self._offset = begin + size - origin
        return Storage[storable](ptr)


@dsl_loc_tracing
def register_place(
    storage,
    register_class: RegisterClass,
    *,
    start_idx: int,
):
    """Places existing register memory at fixed numbers of a register class.

    Use this for register memory that ``RegisterAllocator.allocate`` did not
    create, such as MMA fragments. Call it on the allocation base, in the
    block of the allocation; the declaration covers the entire allocation.
    Target support is checked during lowering.

    Args:
        storage: Register-memory pointer or tensor to place.
        register_class: Register class of the placement.
        start_idx: Class member index of the first register.
    """
    from ..._mlir.dialects import fly
    from ...expr.typing import as_ir_value, is_generic_address_space

    if not isinstance(register_class, RegisterClass):
        raise TypeError("register_class must be a RegisterClass descriptor")
    if isinstance(start_idx, bool) or not isinstance(start_idx, int) or not 0 <= start_idx < 2**31:
        raise ValueError("start_idx must be a nonnegative int32 register class index")

    value = as_ir_value(storage)
    if not hasattr(value.type, "address_space") or not is_generic_address_space(
        value.type.address_space, fly.AddressSpace.Register
    ):
        raise ValueError(
            "register_place requires a register-memory pointer or tensor. "
            "fix: pass register memory, such as a fragment or the storage that RegisterAllocator.allocate returns"
        )
    fly.register_place(value, register_class=register_class.ir_attr(), start_idx=start_idx)


@dsl_loc_tracing
def register_value(
    value,
    register_class: RegisterClass,
    *,
    start_idx: int,
):
    """Places an SSA value at fixed numbers of a register class.

    The value counterpart of ``register_place``: it takes a value, such as a
    ``Numeric`` or a ``Vector``, instead of register memory, and returns the
    value with the placement. Only the returned value is placed; keep using it
    instead of ``value``. The value occupies ``start_idx`` and the registers
    after it. Target support is checked during lowering.

    A buffer resource is placed the same way: pass the buffer-descriptor
    pointer, or a tensor on one such as the result of
    ``fx.rocdl.make_buffer_tensor``, and use the returned pointer or tensor
    for every load and store. The resource takes four 32-bit scalar registers
    that start at a multiple of 4.

    Args:
        value: The value, buffer-descriptor pointer or buffer tensor to place.
        register_class: Register class of the placement.
        start_idx: Class member index of the first register.

    Returns:
        The placed value, of the type of ``value``.
    """
    from ..._mlir import ir
    from ..._mlir.dialects import fly
    from ...expr.typing import AddressSpace, address_space_from_attr, as_dsl_value, as_ir_value

    if isinstance(start_idx, bool) or not isinstance(start_idx, int) or not 0 <= start_idx < 2**31:
        raise ValueError("start_idx must be a nonnegative int32 register class index")

    ir_value = as_ir_value(value)
    if not hasattr(ir_value.type, "address_space"):
        result = fly.register_value(
            ir_value, register_class=register_class.ir_attr(), start_idx=start_idx, bit_offset=0
        )
        return result if isinstance(value, ir.Value) else as_dsl_value(result, value)

    # A target address space is a resource held in registers, such as an AMD
    # buffer descriptor; the generic ones are memory.
    if isinstance(address_space_from_attr(ir_value.type.address_space), AddressSpace):
        raise ValueError(
            "register_value requires an SSA value or a buffer resource; place register memory with register_place"
        )
    is_tensor = isinstance(ir_value.type, fly.MemRefType)
    pointer = fly.get_iter(ir_value) if is_tensor else ir_value
    result = fly.register_value(pointer, register_class=register_class.ir_attr(), start_idx=start_idx, bit_offset=0)
    if is_tensor:
        result = fly.make_view(result, fly.get_layout(ir_value))
    return result if isinstance(value, ir.Value) else as_dsl_value(result, value)


@dsl_loc_tracing
def anchor(values, register_class: RegisterClass):
    """Keeps a value in a register of ``register_class`` at this point of the source, at no number.

    Returns the value, of its type, or a list of the values for a list or a
    tuple. Keep using what it returns: the code in front of this point
    computes the value, the code behind reads it from the register, and the
    compiler neither moves the computation across this point nor folds it
    into what reads it. No register number is chosen: it is not a placement,
    and the register plan does not list it.

    In ``auto`` and ``assist`` code it is an empty inline asm whose output is
    tied to its input (all values of a list in one). In a ``compiler="check"``
    region, where inline asm is refused, it is a register class hint on each
    32-bit word, which adds no instruction; there the value must already have
    its register (it enters the region, or is made with ``out=``), and the
    value without the anchor must not be read behind it.

    Args:
        values: A value, such as a ``Numeric`` or a ``Vector``, or a list or tuple of them.
        register_class: ``rocdl.VGPR32``.
    """
    from ..._mlir import ir
    from ..._mlir.dialects import llvm
    from ...expr.region import _open_regions, _user_position
    from ...expr.typing import as_dsl_value, as_ir_value
    from . import rocdl as classes

    if register_class is not classes.VGPR32:
        raise ValueError(f"anchor takes rocdl.VGPR32, got {register_class!r}")
    many = isinstance(values, (list, tuple))
    given = list(values) if many else [values]
    if not given:
        raise ValueError("anchor of an empty list")
    irs = [as_ir_value(v) for v in given]
    stack = _open_regions()
    if stack and stack[-1].compiler == "check":
        out = [_pin_words(v) for v in irs]
        # The region refuses a read of a value without its anchor behind the anchor's last op when it ends.
        last = out[-1].owner.operation
        stack[-1]._anchored.extend((v, last, _user_position()) for v in irs)
    elif len(irs) == 1:
        out = [llvm.inline_asm(irs[0].type, irs, "", "=v,0", has_side_effects=True)]
    else:
        struct = llvm.StructType.get_literal([v.type for v in irs])
        constraints = ",".join(["=v"] * len(irs) + [str(i) for i in range(len(irs))])
        ret = llvm.inline_asm(struct, irs, "", constraints, has_side_effects=True)
        out = [llvm.extractvalue(v.type, ret, [i]) for i, v in enumerate(irs)]
    out = [o if isinstance(v, ir.Value) else as_dsl_value(o, v) for o, v in zip(out, given)]
    return out if many else out[0]


def _pin_words(value):
    """``value`` with a VGPR class hint on each of its 32-bit words: no number, no instruction."""
    from ..._mlir import ir
    from ..._mlir.dialects import llvm, vector
    from ..._mlir.dialects import rocdl as rocdl_ops

    i32 = ir.IntegerType.get_signless(32)
    try:
        vt = ir.VectorType(value.type)
    except ValueError:
        vt = None
    bits = vt.element_type.width * vt.shape[0] if vt is not None else getattr(value.type, "width", None)
    if bits is None or bits % 32:
        raise ValueError(
            f'an anchor in a compiler="check" region takes whole 32-bit words, got {value.type}. '
            "fix: anchor a value of 32, 64, 96 ... bits, such as an Int32 or a vector of 32-bit words"
        )
    if bits == 32 and vt is None:
        return rocdl_ops.sched_vgpr(value.type, value)
    words = ir.VectorType.get([bits // 32], i32)
    whole = llvm.bitcast(words, value)
    pinned = [rocdl_ops.sched_vgpr(i32, vector.extract(whole, [], [i])) for i in range(bits // 32)]
    return llvm.bitcast(value.type, vector.from_elements(words, pinned))


# Register groups and caps
#
# A member of a group carries a tag, one i32: the kind in bits 31-28, the group
# number in bits 27-12 and the member index in bits 11-0. ``fly.register_tag``
# declares it for register memory, and promotion gives it to every value read
# from or written to that memory; ``fly.register_tag_value`` carries it for an
# SSA value. Lowering turns both into ``rocdl.fly.reg.tag``, which LLVM reads
# (extension patch ``fly-regplan``, switch ``-amdgpu-fly-regplan``). The names
# stay here, in the plan of the compilation.
#
# A cap is a string attribute of the kernel's ``gpu.func``, so it is part of
# the traced module and of the JIT cache key.

_TAG_KINDS = {"share": 1, "separate": 2, "ring": 3}
_MAX_GROUPS = 1 << 16
_MAX_MEMBERS = 1 << 12
CAPS_ATTR = "fly.register_caps"


@dataclass(frozen=True)
class RegisterGroup:
    """One ``share``, ``separate`` or ``ring`` group of a compilation.

    Attributes:
        kind: ``"share"``, ``"separate"`` or ``"ring"``.
        number: Group number, unique in the compilation; part of every tag.
        name: The name given by the kernel author, or ``None``.
        tags: The tag of each member, in the order the values were given.
    """

    kind: str
    number: int
    name: Optional[str]
    tags: tuple


@dataclass(frozen=True)
class RegisterCap:
    """A bound on the registers one region may use.

    Attributes:
        region: Name of the region.
        vgprs: Number of VGPRs the region may use (it stays below ``v<vgprs>``), or ``None``.
        agprs: Number of AGPRs the region may use, or ``None``.
    """

    region: str
    vgprs: Optional[int]
    agprs: Optional[int]


@dataclass
class RegisterPlan:
    """Groups and caps declared while one ``@flyc.jit`` function is traced.

    A report about registers names values by tag; ``describe_tag`` maps a tag
    back to the group and member the kernel author wrote.

    Attributes:
        groups: The groups, in declaration order.
        caps: The caps, in declaration order.
    """

    groups: List[RegisterGroup] = field(default_factory=list)
    caps: List[RegisterCap] = field(default_factory=list)

    def describe_tag(self, tag: int) -> str:
        """Returns ``"<kind> '<name>' member <i>"`` for a tag of this plan."""
        kind, number, member = unpack_tag(tag)
        for group in self.groups:
            if group.kind == kind and group.number == number:
                label = f"{kind} {group.name!r}" if group.name is not None else f"{kind} group {number}"
                return f"{label} member {member}"
        raise KeyError(f"tag {tag:#x} is not in this register plan")


_PLANS = weakref.WeakKeyDictionary()


def register_plan() -> RegisterPlan:
    """Returns the register plan of the ``@flyc.jit`` function being traced."""
    from ...compiler.kernel_function import CompilationContext

    ctx = CompilationContext.get_current()
    if ctx is None:
        raise RuntimeError("register groups and caps are declared inside a kernel that is being compiled")
    plan = _PLANS.get(ctx)
    if plan is None:
        plan = _PLANS[ctx] = RegisterPlan()
    return plan


def pack_tag(kind: str, number: int, member: int) -> int:
    """Packs the kind, group number and member index of a tagged value."""
    return (_TAG_KINDS[kind] << 28) | (number << 12) | member


def unpack_tag(tag: int):
    """Returns ``(kind, group number, member index)`` of a tag."""
    kinds = {code: name for name, code in _TAG_KINDS.items()}
    return kinds[tag >> 28], (tag >> 12) & (_MAX_GROUPS - 1), tag & (_MAX_MEMBERS - 1)


def _tag_group(kind, name, members):
    from ..._mlir import ir
    from ..._mlir.dialects import fly
    from ...expr.typing import as_dsl_value, as_ir_value, is_generic_address_space

    if name is not None and (not isinstance(name, str) or not name):
        raise ValueError(
            f"the name of a {kind} group is a nonempty string. fix: pass a nonempty string as name=, or leave it out"
        )
    members = list(members)
    if len(members) < 2:
        raise ValueError(f"reg.{kind} takes at least two members. fix: pass two or more values, or leave the group out")
    if len(members) > _MAX_MEMBERS:
        raise ValueError(f"reg.{kind} takes at most {_MAX_MEMBERS} members. fix: split the members into more groups")

    # Check every member before anything is emitted.
    ir_values = []
    for member in members:
        ir_value = as_ir_value(member)
        ty = ir_value.type
        if hasattr(ty, "address_space"):
            if not is_generic_address_space(ty.address_space, fly.AddressSpace.Register):
                raise ValueError(
                    f"reg.{kind} takes register memory or SSA values, not other memory. "
                    "fix: pass register memory, such as a fragment, or the values read from the other memory"
                )
        else:
            bits = ty.element_type.width * prod(ty.shape) if isinstance(ty, ir.VectorType) else ty.width
            if bits % 32:
                raise ValueError(
                    f"reg.{kind} takes values of whole 32-bit registers, but a value has {bits} bits. "
                    "fix: pass values of 32, 64, 96 ... bits, such as an Int32 or a vector of 32-bit words"
                )
        ir_values.append(ir_value)

    plan = register_plan()
    number = len(plan.groups) + 1
    if number >= _MAX_GROUPS:
        raise ValueError(
            f"a kernel has at most {_MAX_GROUPS - 1} register groups. fix: declare fewer groups in the kernel"
        )
    tags = tuple(pack_tag(kind, number, index) for index in range(len(members)))
    plan.groups.append(RegisterGroup(kind, number, name, tags))

    results = []
    for member, ir_value, tag in zip(members, ir_values, tags):
        if hasattr(ir_value.type, "address_space"):
            fly.register_tag(ir_value, tag=tag)
            results.append(member)
        else:
            result = fly.register_tag_value(ir_value, tag=tag)
            results.append(result if isinstance(member, ir.Value) else as_dsl_value(result, member))
    return results


@dsl_loc_tracing
def share(members, *, name: Optional[str] = None):
    """Asks the register allocator to give the members one register.

    A hint: values that are live at the same time cannot share a register, and
    a member placed with ``register_value`` or ``register_place`` keeps its
    place. Whether the members share a register is reported, not enforced.
    Target support is checked during lowering.

    Args:
        members: Two or more members. A member is register memory, such as an
            MMA fragment or storage from ``RegisterAllocator``, given as for
            ``register_place``; or an SSA value of whole 32-bit registers.
        name: A name for the group in reports.

    Returns:
        The members, in order. Register memory is returned as given: every
        value read from or written to it carries the group. For an SSA value
        only the returned value carries it; use that instead of the argument.
    """
    return _tag_group("share", name, members)


@dsl_loc_tracing
def separate(members, *, name: Optional[str] = None):
    """Asks the register allocator to keep the members in different registers.

    Also for members that are never live at the same time, which would
    otherwise reuse one register. The allocator is steered for vector
    registers, not forced; scalar members are only checked. Two
    members that end up in one register are a violation of the register plan,
    and placing the members with ``register_place`` or ``register_value``
    settles it. Target support is checked during lowering.

    Args:
        members: Two or more members. A member is register memory, such as an
            MMA fragment or storage from ``RegisterAllocator``, given as for
            ``register_place``; or an SSA value of whole 32-bit registers.
        name: A name for the group in reports.

    Returns:
        The members, in order. Register memory is returned as given: every
        value read from or written to it carries the group. For an SSA value
        only the returned value carries it; use that instead of the argument.
    """
    return _tag_group("separate", name, members)


@dsl_loc_tracing
def ring(name: str, members):
    """Declares a named set of buffers that never share a register.

    The members are kept apart as with ``separate``, and the registers of each
    member are reported under ``name``: a rotating set of buffers, such as the
    stages of a software pipeline.

    Args:
        name: Name of the ring.
        members: Two or more members. A member is register memory, such as an
            MMA fragment or storage from ``RegisterAllocator``, given as for
            ``register_place``; or an SSA value of whole 32-bit registers.

    Returns:
        The members, in order. Register memory is returned as given: every
        value read from or written to it carries the group. For an SSA value
        only the returned value carries it; use that instead of the argument.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("the name of a ring is a nonempty string")
    return _tag_group("ring", name, members)


def _enclosing_kernel():
    from ..._mlir import ir

    op = ir.InsertionPoint.current.block.owner.operation
    while op is not None:
        if op.name == "gpu.func":
            return op
        op = op.parent
    raise ValueError("reg.cap is declared inside a @flyc.kernel")


def kernel_caps(func_op) -> List[RegisterCap]:
    """Returns the caps recorded on a kernel's ``gpu.func``, in declaration order."""
    from ..._mlir import ir

    if CAPS_ATTR not in func_op.attributes:
        return []
    return [RegisterCap(**entry) for entry in json.loads(ir.StringAttr(func_op.attributes[CAPS_ATTR]).value)]


def cap(region: str, *, vgprs: Optional[int] = None, agprs: Optional[int] = None):
    """Bounds the registers a region of the kernel may use.

    A cap does not steer the allocator, which already prefers low registers.
    It is recorded on the kernel, as the attribute ``fly.register_caps`` of its
    ``gpu.func``, for the check after allocation that knows the regions: an
    instruction of the region that uses ``v<vgprs>`` or above, or ``a<agprs>``
    or above, is a violation. Being part of the kernel, the cap is part of the
    JIT cache key.

    Args:
        region: Name of the region.
        vgprs: Number of VGPRs the region may use.
        agprs: Number of AGPRs the region may use.
    """
    from ..._mlir import ir

    if not isinstance(region, str) or not region:
        raise ValueError("the region of a cap is a nonempty region name")
    if vgprs is None and agprs is None:
        raise ValueError("a cap bounds vgprs, agprs or both")
    for label, count in (("vgprs", vgprs), ("agprs", agprs)):
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
            raise ValueError(f"{label} is a positive number of registers")
    plan = register_plan()
    func = _enclosing_kernel()
    caps = kernel_caps(func)
    if any(existing.region == region for existing in caps):
        raise ValueError(
            f"region {region!r} already has a cap. fix: write one reg.cap for the region, with vgprs= and agprs= "
            "in the same call"
        )
    caps.append(RegisterCap(region, vgprs, agprs))
    func.attributes[CAPS_ATTR] = ir.StringAttr.get(json.dumps([asdict(entry) for entry in caps], sort_keys=True))
    plan.caps.append(caps[-1])
