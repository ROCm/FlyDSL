# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Run-time glue of a kernel written by tools/asm2kernel.py: the register file between lifted regions, and the
control lines (compares, lane masks, EXEC) as FlyDSL code.

asm2kernel.py copies this file next to the kernel. The register file is a dict {registers: value}, {"v[2:5]":
value, "s12": value}: a region takes its live-ins from it (a slice of a wider value, or words of several put
together) and puts its live-outs back. Besides registers it holds "scc" (an fx.Boolean), "vcc" (a lane mask),
"exec" (the Boolean "this lane is on", relative to the FlyDSL `if` the code runs in: True unless the kernel wrote
EXEC in a way no FlyDSL form took), and the loop and dispatch state "_go", "_state". A lane mask in an SGPR pair
is an fx.Boolean per lane while it stays in one block; at a join it is carried as its two words (the ballot), so
that every path of a FlyDSL `if` or loop has the same types (conform).

The interfaces used: fx.rocdl.kernarg_segment_ptr(), fx.rocdl.lane_in_mask(),
the compile hints static_lds_size / keep_hidden_args / the float mode. Their names are provisional.
"""

import re
import sys

import flydsl.expr as fx
from flydsl.experimental import register_allocation as reg

V, SG, AG = reg.rocdl.VGPR32, reg.rocdl.SGPR32, reg.rocdl.AGPR32

_R = re.compile(r"^([vsa])(?:(\d+)|\[(\d+):(\d+)\])$")
SPECIAL = ("scc", "vcc", "exec", "m0", "_go", "_state", "_skip")  # by name: flags (fx.Boolean), m0, _state (fx.Int32)
_FLAGS = ("scc", "vcc", "exec", "_go", "_skip")
MISSING = set()  # words a region read that no code wrote on this path (made up as undef)


def parse(regs):
    """("v", 4, 2) for "v[4:5]"; (name, 0, 1) for a flag or a state entry."""
    if regs in SPECIAL:
        return regs, 0, 1
    m = _R.match(regs)
    if not m:
        raise ValueError(f"asm2kernel_glue: not a register: {regs!r}")
    if m.group(2) is not None:
        return m.group(1), int(m.group(2)), 1
    return m.group(1), int(m.group(3)), int(m.group(4)) - int(m.group(3)) + 1


def words(regs):
    f, lo, n = parse(regs)
    return [f] if f in SPECIAL else [f"{f}{lo + i}" for i in range(n)]


def _is_mask(v):
    return isinstance(v, fx.Boolean)


def _word(env, key, i):
    return env[key] if len(words(key)) == 1 else env[key][i]


def _words2(x):
    """An fx.Int64 as the two words of a register pair (low word first)."""
    return fx.Vector.from_elements([x.to(fx.Int32), (x >> 32).to(fx.Int32)], fx.Int32)


def _int64(v):
    """Two words, an Int64 or a lane mask as one Int64."""
    if _is_mask(v):
        return ballot(v)
    if isinstance(v, fx.Int64):
        return v
    # the pair as it is in the registers (a bitcast): built with shifts and an or, InstCombine rewrites a compare of
    # it (`s_cmp_eq_u64 <pair>, 0` became an or of the words and a sign extension)
    return fx.Vector.from_elements([fx.Int32(v[0]), fx.Int32(v[1])], fx.Int32).bitcast(fx.Int64)[0]


def get(env, regs):
    """The value in these registers: the value itself, a slice of a wider one, or words of several put together.
    A lane mask held in a register pair that is read in part is read as its words."""
    if regs in SPECIAL:
        if regs not in env:
            return fx.Boolean(True) if regs == "exec" else _missing(env, regs)
        return env[regs]
    ws = words(regs)
    for key in [k for k in env if k not in SPECIAL and k != regs and _is_mask(env[k]) and set(words(k)) & set(ws)]:
        env[key] = _words2(ballot(env[key]))
    where = {w: (key, i) for key in env if key not in SPECIAL for i, w in enumerate(words(key))}
    found = []
    for w in ws:
        if w not in where:
            _missing(env, w)
            where[w] = (w, 0)
        found.append(where[w])
    key, i0 = found[0]
    if all(k == key and i == i0 + j for j, (k, i) in enumerate(found)):
        if i0 == 0 and len(ws) == len(words(key)):
            return env[key]
        return env[key][i0] if len(ws) == 1 else env[key][i0 : i0 + len(ws)]
    return fx.Vector.from_elements([_word(env, k, i) for k, i in found], fx.Int32)


def _missing(env, w):
    """A word no code wrote on this path, read: made up as undef (it is dead there). A special register (a flag,
    M0) read with no value is an error: the layout that should have carried it dropped it, and undef there gives
    wrong code with no message."""
    if w in SPECIAL:
        raise ValueError(
            f"asm2kernel_glue: {w} is read here, but no code on this path wrote it: a layout between the regions "
            f"dropped it (asm2kernel.py layouts / _layout_of)"
        )
    if w not in MISSING:
        sys.stderr.write(f"[asm2kernel_glue] {w} has no value here: made up as undef\n")
    MISSING.add(w)
    env[w] = fx.Boolean(False) if w in _FLAGS else _undef()
    return env[w]


def ints(env, regs):
    """The registers as words (a lane mask as the ballot of its lanes)."""
    v = get(env, regs)
    if _is_mask(v) and regs not in SPECIAL:
        return _words2(ballot(v))
    if isinstance(v, fx.Int64):
        return _words2(v)
    return v


def mask(env, regs):
    """The registers as a lane mask: an fx.Boolean, this lane's bit."""
    v = get(env, regs)
    return v if _is_mask(v) else lanes(_int64(v))


def put(env, regs, value):
    """Write a value into its registers; what is left of a wider value it partly overwrites stays, word by word."""
    if regs in SPECIAL:
        env[regs] = value
        return
    ws = set(words(regs))
    for key in [k for k in env if k not in SPECIAL and set(words(k)) & ws]:
        if _is_mask(env[key]) and not set(words(key)) <= ws:
            env[key] = _words2(ballot(env[key]))
        for i, w in enumerate(words(key)):
            if w not in ws:
                env[w] = _word(env, key, i)
        del env[key]
    env[regs] = value


def place(regs, value):
    f, lo, n = parse(regs)
    cls = {"v": V, "s": SG, "a": AG}[f]
    return (cls[lo] if n == 1 else cls[lo : lo + n])(value)


def entry(values):
    """The register file at the kernel entry: {registers: value}, each value placed where the hardware puts it;
    EXEC is every lane of the launch."""
    env = {"exec": fx.Boolean(True)}
    for regs, value in values.items():
        put(env, regs, place(regs, value))
    return env


def run(env, module):
    """Call a lifted region with its live-ins from env; return env with its live-outs."""
    name = module.__name__.rsplit(".", 1)[-1][: -len("_region")]
    fn = getattr(module, name)
    masks = getattr(module, "MASKS", set())
    args = {p: (mask(env, regs) if p in masks else ints(env, regs)) for p, regs, _n in module.LIVE_IN}
    out = fn(**args)
    env = dict(env)
    for key, regs, _n, inside in module.LIVE_OUT:
        put(env, regs, out[key])
        if not inside and regs not in SPECIAL:
            keep(out[key])
    return env


def keep(value):
    """A use that emits nothing (llvm.fake.use) right behind the region. A live-out read only behind a loop or a
    branch has no other use in the region's block, and LLVM's middle end sinks its placement to the reader before
    the region anchor makes it convergent (region check: "moved"). Workaround until the anchor runs earlier."""
    from flydsl._mlir.dialects import llvm as _llvm

    _llvm.call_intrinsic(None, "llvm.fake.use", [value.ir_value() if hasattr(value, "ir_value") else value], [], [])


def conform(env, layout, state=None, kill=()):
    """What is live at a join, a loop head or a dispatch arm, in its layout ([registers], the same on every path
    of a FlyDSL `if` or loop): registers as words, flags and EXEC as Booleans; a word no code wrote on this path is
    made up as undef (it is dead there). state: the dispatch state to start with. kill: words dead on every way
    on from here, carried as dead values (see goto)."""
    env = dict(env)
    for w in kill:
        put(env, w, _dead(w))
    out = {}
    for regs in layout:
        if regs.endswith(":mask"):  # a lane mask carried as one (per lane, as FlyDSL has it)
            regs = regs[: -len(":mask")]
            known = all(any(w in words(k) for k in env if k not in SPECIAL) for w in words(regs))
            out[regs] = mask(env, regs) if known else fx.Boolean(False)
        elif regs in ("scc", "_go", "_skip"):
            out[regs] = env[regs] if regs in env else fx.Boolean(regs == "_go")
        elif regs in ("vcc", "exec"):
            out[regs] = mask(env, regs) if regs in env else fx.Boolean(regs == "exec")
        elif regs == "_state":
            out[regs] = fx.Int32(state) if state is not None else env["_state"]
        elif regs == "m0":
            out[regs] = env["m0"] if "m0" in env else _undef()  # no code wrote M0 on this path: dead there
        else:
            known = [w for w in words(regs) if any(w in words(k) for k in env if k not in SPECIAL)]
            c = env.get(regs)
            if regs[0] == "s" and len(words(regs)) == 2 and _is_mask(c) and c.is_static():
                # a pair set to all / no lanes (s_mov_b64 X, -1 / 0) as the instruction: one 64-bit value. As the
                # words of a constant, two phis took one s_mov_b32 and a copy, -1 EXEC's halves
                out[regs] = _words2(fx.rocdl.mir("S_MOV_B64", fx.Int64(-1 if c.value else 0), type=fx.Int64))
            elif known:
                out[regs] = ints(env, regs)
            else:  # dead on this path
                n = len(words(regs))
                out[regs] = _undef() if n == 1 else fx.Vector.from_elements([_undef() for _ in range(n)], fx.Int32)
    return out


def merge(full, part):
    """part over full: an arm of an `if` reads what it does not carry from before the if."""
    out = dict(full)
    for regs, value in part.items():
        put(out, regs, value)
    return out


def goto(env, state, layout, kill=()):
    """The next block of a dispatch loop. kill: the words the block overwrote that are dead behind it, carried as
    dead values (_dead), not as the value the loop came in with: that one would stay live through this
    arm, beside the value the arm placed in the same register ("overlap")."""
    env = dict(env)
    env["_state"] = fx.Int32(state) if isinstance(state, int) else state
    for w in kill:
        put(env, w, _dead(w))
    return conform(env, layout)


def _undef():
    """A word no code wrote on this path (dead there): undef, no instruction. Not a 0: LLVM shares one zero
    among neighbouring words, and a placed 32-bit value that flows from it is then part of a wider register
    ("bad-start")."""
    from flydsl._mlir.dialects import llvm as _llvm
    from flydsl.expr.typing import T

    return fx.Int32(_llvm.mlir_undef(T.i32))


def unwritten():
    """A register the kernel reads before any line writes it, which the hardware does not set at the entry (the
    old operand of a DPP move whose lanes are all written, a lane nothing reads): undef, placed by G.entry in
    that register, so no instruction makes it. Unplaced, LLVM may give the undef a scalar register or a
    constant, which such an operand cannot take."""
    return _undef()


def _dead(w):
    """A dead word: undef placed in its own register, no instruction. Not freeze(poison): InstCombine makes that
    a 0 (`v_mov_b32 vN, 0` on the exit edge); not a plain undef: LLVM folds it into the value on the other
    way in (that one then stays live beside the value placed in the register, "overlap"); not one constant per
    SGPR: LLVM merges equal dead words into one 64-bit register ("bad-start")."""
    return place(w, _undef())


def cndmask(env, dst, a, b, cond):
    """v_cndmask_b32 dst, a, b, cond with cond written in an earlier block: b on the lanes cond has, a on the
    others. A select, so the compiler picks the encoding (VOP3 with an SGPR pair where the original had VOP2 and
    VCC). Runs on the lanes of the FlyDSL `if` around it, as the original runs on the lanes of EXEC."""

    def word(x):
        if isinstance(x, float):
            return fx.Float32(x).bitcast(fx.Int32)
        return fx.Int32(_signed(x, 32)) if isinstance(x, int) else fx.Int32(ints(env, x))

    value = mask(env, cond).select(word(b), word(a))
    if any(dst in words(k) for k in env if k not in SPECIAL):  # the lanes EXEC has off keep dst (EXEC as data)
        value = mask(env, "exec").select(value, fx.Int32(ints(env, dst)))
    env = dict(env)
    # placed where the listing has it: a region behind reads dst there (an unplaced value is moved in, or the
    # region reads the register LLVM gave it)
    put(env, dst, place(dst, value))
    return env


def pin(env, regs):
    """The value in regs placed there now (a lane mask as its words; read as a mask again it
    is fx.rocdl.lane_in_mask, no instruction). For a mask FlyDSL computes in front of a region that writes its
    operands: computed there, and in the listing's pair while the region runs (unplaced, the xor's
    mask went to s[0:1], which a compare in the region writes)."""
    v = get(env, regs)
    env = dict(env)
    put(env, regs, place(regs, _words2(ballot(v)) if _is_mask(v) else v))
    return env


def cselect(env, dst, a, b):
    """s_cselect_b32 dst, a, b reading the SCC of a control line in front of it (the glue's
    SCC): a where SCC is set, else b; placed where the listing has it. The instruction itself: as a
    select, LLVM folds one whose two operands are the same (s_cselect_b32 s5, 0, 0 -> s_mov_b32)."""

    def word(x):
        return _signed(x, 32) if isinstance(x, int) else fx.Int32(ints(env, x))

    env = dict(env)
    r = fx.rocdl.mir("S_CSELECT_B32", word(a), word(b), scc=get(env, "scc"), type=fx.Int32)
    put(env, dst, place(dst, r))
    return env


def pick(cond, if_taken, if_not):
    """The block a conditional branch goes to."""
    return cond.select(fx.Int32(if_taken), fx.Int32(if_not))


# --------------------------------------------------------------------------------------------------
# Lane masks and EXEC
# --------------------------------------------------------------------------------------------------


def ballot(c):
    """The lanes (of those on) for which c holds, as an Int64."""
    from flydsl.expr.typing import T

    return fx.Int64(fx.rocdl.ballot(T.i64, c))


def lanes(x):
    """This lane's bit of a 64-bit lane mask (fx.rocdl.lane_in_mask; provisional name)."""
    return fx.rocdl.lane_in_mask(x)


def any_lane(c):
    return ballot(c) != 0


def taken(env, cond):
    """Whether the branch s_cbranch_<cond> is taken (a uniform Boolean)."""
    if cond in ("scc1", "scc0"):
        c = get(env, "scc")
        return c if cond == "scc1" else ~c
    flag = {"vccz": "vcc", "vccnz": "vcc", "execz": "exec", "execnz": "exec"}[cond]
    some = any_lane(mask(env, flag))
    return some if cond.endswith("nz") else ~some


def _operand(env, op, typ):
    """An operand of a compare as a value of the compare's type."""
    kind, bits = typ[0], int(typ[1:])
    ity = {16: fx.Int16, 32: fx.Int32, 64: fx.Int64}[bits]
    if isinstance(op, float):
        return {16: fx.Float16, 32: fx.Float32, 64: fx.Float64}[bits](op)
    if isinstance(op, int):
        v = ity(_signed(op, bits))
    else:
        w = ints(env, op)
        v = _int64(w) if bits == 64 else fx.Int32(w) if bits == 32 else fx.Int32(w).to(fx.Int16)
    if kind == "u":
        return v.bitcast({16: fx.Uint16, 32: fx.Uint32, 64: fx.Uint64}[bits])
    if kind == "f":
        return v.bitcast({16: fx.Float16, 32: fx.Float32, 64: fx.Float64}[bits])
    return v


def _signed(value, bits):
    """A constant as the signed value of its low `bits` bits (0xffffffff -> -1 for 32 bits)."""
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def _compare(cond, a, b, is_float):
    if cond in ("f", "t", "tru"):
        return fx.Boolean(cond != "f")
    if not is_float or cond in ("eq", "lt", "le", "gt", "ge"):
        if cond in ("ne", "lg") and not is_float:
            return a != b
        return {"eq": lambda: a == b, "lt": lambda: a < b, "le": lambda: a <= b, "gt": lambda: a > b,
                "ge": lambda: a >= b}[cond]()  # fmt: skip
    ordered = (a == a) & (b == b)
    out = {"o": lambda: ordered, "u": lambda: ~ordered, "lg": lambda: (a < b) | (a > b),
           "neq": lambda: ~(a == b), "nlg": lambda: ~((a < b) | (a > b)), "nge": lambda: ~(a >= b),
           "ngt": lambda: ~(a > b), "nle": lambda: ~(a <= b), "nlt": lambda: ~(a < b)}  # fmt: skip
    return out[cond]()


def vcmp(env, dst, cond, typ, a, b, x=False, opaque=False):
    """v_cmp[x]_<cond>_<typ> dst, a, b: a lane mask (0 for the lanes EXEC has off); v_cmpx also writes EXEC.
    opaque (eq / ne on 32 bits): the instruction itself. As an icmp, GVN takes a == b on the way where it holds
    and puts one for the other there (a phi then read the word of a ds_read2 the listing keeps in
    another register, "two-places"); a freeze of the operands does not stop it (InstCombine gives every use of a
    value its freeze). The price: LLVM cannot invert the condition or sink the compare, and a mask operation on
    the result goes through a VGPR (`v_cndmask_b32` 0 / 1, `v_cmp_ne_u32`)."""
    if opaque:
        ops = [_signed(o, 32) if isinstance(o, int) else fx.Int32(ints(env, o)) for o in (a, b)]
        c = fx.rocdl.mir(f"V_CMP_{cond.upper()}_{typ.upper()}_e{32 if dst == 'vcc' else 64}", *ops, type=fx.Boolean)
        env = dict(env)
        put(env, dst, c)
        return env
    c = _compare(cond, _operand(env, a, typ), _operand(env, b, typ), typ[0] == "f") & mask(env, "exec")
    env = dict(env)
    put(env, dst, c)
    if x:
        env["exec"] = c
    return env


def scmp(env, cond, typ, a, b, opaque=False):
    """s_cmp_<cond>_<typ> a, b: SCC. opaque (32 bits): the instruction itself. As an icmp, GVN puts an equal
    compare in front of it (in a block on every way here) in its place, whose result then lives on to here as a
    lane mask (the latch's compare and the entry block's, the mask spilled)."""
    env = dict(env)
    if opaque:
        ops = [_signed(o, 32) if isinstance(o, int) else fx.Int32(ints(env, o)) for o in (a, b)]
        env["scc"] = fx.rocdl.mir(f"S_CMP_{cond.upper()}_{typ.upper()}", *ops, type=fx.Boolean)
        return env
    env["scc"] = _compare("ne" if cond == "lg" else cond, _operand(env, a, typ), _operand(env, b, typ), False)
    return env


def bitcmp(env, one, bits, a, b):
    """s_bitcmp<one>_b<bits> a, b: SCC = bit b of a is <one>."""
    v = _int64(ints(env, a)) if bits == 64 and isinstance(a, str) else ints(env, a) if isinstance(a, str) else a
    v = fx.Int64(v) if bits == 64 else fx.Int32(v)
    n = (fx.Int32(ints(env, b)) if isinstance(b, str) else fx.Int32(b)) & (bits - 1)
    bit = (v >> (n.to(fx.Int64) if bits == 64 else n)) & 1
    env = dict(env)
    env["scc"] = bit != 0 if one else bit == 0
    return env


def bit_clear(env, sreg, bit):
    """Bit `bit` (a number or a register's low 5 bits) of sreg is 0: the vector lines an s_setvskip skips run."""
    n = (fx.Int32(ints(env, bit)) & 31) if isinstance(bit, str) else fx.Int32(bit)
    return ((fx.Int32(ints(env, sreg)) >> n) & 1) == 0


def _mop_value(env, op):
    """An operand of a mask operation: -1 / 0 as all / no lanes, another constant as an Int64."""
    if isinstance(op, int):
        return fx.Boolean(True) if op == -1 else fx.Boolean(False) if op == 0 else fx.Int64(_signed(op, 64))
    return get(env, op)


_MOPS = {
    "and": lambda a, b: a & b, "or": lambda a, b: a | b, "xor": lambda a, b: a ^ b, "andn2": lambda a, b: a & ~b,
    "orn2": lambda a, b: a | ~b, "nand": lambda a, b: ~(a & b), "nor": lambda a, b: ~(a | b),
    "xnor": lambda a, b: ~(a ^ b), "not": lambda a: ~a, "mov": lambda a: a,
}  # fmt: skip


def mop(env, op, dst, *srcs):
    """A 64-bit lane-mask operation s_<op>_b64 dst, srcs (dst may be EXEC). On lane masks (and -1 / 0) it is the
    same operation on each lane's bit; otherwise on the 64-bit values. SCC = result != 0 (not for mov, cselect, bfm).
    bfm: the bit field ((1 << S0[5:0]) - 1) << S1[5:0] of two 32-bit operands."""
    env = dict(env)
    if op == "bfm":
        # the instruction itself: LLVM has no pattern that selects S_BFM_B64 (SIInstructions.td, FIXME), and the
        # shifts become s_lshl_b64 -1 and s_not_b64
        width, at = (fx.Int32(ints(env, s)) if isinstance(s, str) else s for s in srcs)
        r = fx.rocdl.mir("S_BFM_B64", width, at, type=fx.Int64)
    elif op == "cselect":
        a, b = (_mop_value(env, s) for s in srcs)
        scc = get(env, "scc")
        if _is_mask(a) and _is_mask(b):
            r = (scc & a) | (~scc & b)
        else:
            r = scc.select(_int64(a), _int64(b))
    else:
        vals = [_mop_value(env, s) for s in srcs]
        if all(_is_mask(v) for v in vals):
            r = _MOPS[op](*vals)
            if op != "mov":
                env["scc"] = any_lane(r)
        else:
            r = _MOPS[op](*[_int64(v) for v in vals])
            if op != "mov":
                env["scc"] = r != 0
    if dst in ("exec", "vcc"):
        env[dst] = r if _is_mask(r) else lanes(r)
    else:
        put(env, dst, r if _is_mask(r) else _words2(r))
    return env


def saveexec(env, op, dst, src):
    """s_<op>_saveexec_b64 dst, src: dst = EXEC, EXEC = src <op> EXEC, SCC = EXEC != 0."""
    env = dict(env)
    old = mask(env, "exec")
    new = _MOPS[op](mask(env, src) if isinstance(src, str) else _mop_value(env, src), old)
    put(env, dst, old)
    env["exec"] = new
    env["scc"] = any_lane(new)
    return env


class rel:
    """The VGPRs vN.. that an index in M0 makes relative (s_set_gpr_idx_on .. off, the lifter's rewrite): element i
    is read and written with a select per register (i uniform), not as one fx.Vector with a dynamic index. LLVM
    holds such a vector in one register tuple, which on gfx942 starts at an even VGPR, and the regions around pin
    its elements one by one ("bad-start" when the tuple starts at an odd VGPR, "overlap" of two windows' tuples).
    An index past the last register (or past `reach` of them, asm2kernel --vgpr-index-reach) reads the first and
    writes none (the hardware reaches further)."""

    def __init__(self, words, _type=None, reach=None):
        self.words, self.reach = list(words), len(words) if reach is None else min(reach, len(words))

    def __getitem__(self, i):
        if isinstance(i, int):
            return self.words[i]
        v = self.words[0]
        for k in range(1, self.reach):
            v = (i == k).select(self.words[k], v)
        return v

    def insert(self, word, i):
        if isinstance(i, int):
            new = [word if k == i else w for k, w in enumerate(self.words)]
        else:
            new = [(i == k).select(word, w) if k < self.reach else w for k, w in enumerate(self.words)]
        return rel(new, reach=self.reach)


def unmask(full, env, module):
    """Behind a region that ran under `if env["exec"]:`: a lane mask it wrote is 0 on the lanes that were off; a
    scalar value it wrote is the one of a lane that ran (FlyDSL made it per lane at the join)."""
    from flydsl._mlir.dialects import math as _math
    from flydsl.expr.typing import T

    on = mask(full, "exec")
    lead = (fx.Int64(_math.cttz(ballot(on).ir_value())) & 63).to(fx.Int32)
    env = dict(env)
    for _key, regs, _n, _inside in module.LIVE_OUT:
        if regs in SPECIAL or regs[0] != "s" or not all(any(w in words(k) for k in env) for w in words(regs)):
            continue
        v = get(env, regs)
        if _is_mask(v):
            put(env, regs, v & on)
            continue
        ws = [v] if len(words(regs)) == 1 else [v[i] for i in range(len(words(regs)))]
        ws = [fx.Int32(fx.rocdl.readlane(T.i32, w, lead)) for w in ws]
        put(env, regs, ws[0] if len(ws) == 1 else fx.Vector.from_elements(ws, fx.Int32))
    return env


def TODO(what):
    """A place the listing does not determine: the grid. Replace the call."""
    raise NotImplementedError(f"asm2kernel skeleton: TODO: {what}")


def hand(env, asm):
    """A line no one could write (see the block's report): replace the call by code that puts its results into env."""
    raise NotImplementedError(f"asm2kernel skeleton: write this line by hand: {asm}")


# --------------------------------------------------------------------------------------------------
# Kernel entry (provisional names)
# --------------------------------------------------------------------------------------------------


def kernarg_segment_ptr_words():
    """The kernarg segment pointer, as two words (s[0:1] at entry): fx.rocdl.kernarg_segment_ptr()."""
    kp = fx.rocdl.kernarg_segment_ptr()
    return fx.Vector.from_elements([kp.to(fx.Int32), (kp >> 32).to(fx.Int32)], fx.Int32)


def dispatch_ptr_words():
    """The dispatch packet pointer, as two words (a user SGPR pair at entry when the descriptor enables it)."""
    return _words2(fx.rocdl.dispatch_ptr())


def kernarg_words(arg, typ):
    """A kernel argument as the words the hardware preloads into user SGPRs (kernarg preload); typ: its
    parameter type, "fx.Int32" (one word), "fx.Int64" or "fx.Pointer" (two)."""
    if typ == "fx.Int32":
        return arg
    return _words2(arg if typ == "fx.Int64" else fx.Int64(fx.ptrtoint(arg)))


def entry_hints(launch, lds_bytes, hidden=False, fp_mode=None, piece_mode=None, preload=0):
    """Compile hints of the launcher: the static LDS size of the original, the hidden arguments kept, its float
    mode (denormals, IEEE, DX10 clamp), the kernel arguments LLVM preloads into user SGPRs as the original's
    descriptor does (preload: how many, LLVM's amdgpu-kernarg-preload-count). A region error of its compile ends
    with what to lift again with (`piece_mode_hint`; piece_mode: the --piece-mode of this lift)."""
    if preload:
        launch.compile_hints.setdefault("llvm_options", {})["amdgpu-kernarg-preload-count"] = preload
    if lds_bytes:
        launch.compile_hints["static_lds_size"] = lds_bytes
    if hidden:
        launch.compile_hints["keep_hidden_args"] = True
    for key, value in (fp_mode or {}).items():
        launch.compile_hints[key] = value
    from flydsl.compiler.region_report import RegionError

    compile_or_execute = launch._compile_or_execute  # what every call and compile of the launcher goes through

    def checked(*args, **kwargs):
        try:
            return compile_or_execute(*args, **kwargs)
        except RegionError as e:
            hint = piece_mode_hint(str(e), piece_mode or {})
            if hint:
                e.args = (f"{e}\n{hint}",)
            raise

    launch._compile_or_execute = checked
    return launch


def piece_mode_hint(message, piece_mode):
    """The lines a region error gets for whoever lifted the kernel: check regions that hold instructions
    the compiler added (register copies: its own SGPRs took placed ones) are lifted again as manual regions with
    every instruction kept as written (asm2kernel.py lift --piece-mode); a placed register the compiler's COPY
    wrote (pin-not-met) is not changed by that."""
    names, region = [], None
    for line in message.splitlines():
        # The line of the region's with can stand between the name and the level: the level is the last parenthesis.
        m = re.match(r'^region "([^"]+?)(?:\.\d+)?" (?:\([^()]*:\d+\) )?\((\w+)', line)
        if m or not line.startswith(" "):
            region = m.group(1) if m and m.group(2) == "check" else None
        elif region is not None and "(added by the compiler)" in line and region not in names:
            names.append(region)
    out = []
    if names:
        modes = dict(piece_mode, **{n: "assist" for n in names})
        out.append(
            f"asm2kernel: the check region(s) {', '.join(names)} hold instructions the compiler added: lift again "
            f"with --piece-mode {','.join(f'{k}={v}' for k, v in modes.items())} (manual regions, every instruction "
            "kept as written; the copies stay in them and the listing differs by them)"
        )
    if re.search(r"pin-not-met: .* is written by '[^']*COPY", message):
        out.append(
            "asm2kernel: pin-not-met on a register a compiler COPY wrote (an EXEC save, a moved value): no "
            "--piece-mode changes it; the compiler's own registers take placed ones (an LLVM gap)"
        )
    return "\n".join(out)
