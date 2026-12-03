# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""The control flow of a lifted kernel: what asm2kernel.py writes in FlyDSL in place of branches and EXEC writes.

Three parts:

1. Control lines as FlyDSL code. A compare, a lane-mask operation, a save-exec or an EXEC write that FlyDSL writes
   again runs where it stood, as one call into the glue on the register file (`G.vcmp`, `G.scmp`, `G.bitcmp`,
   `G.mop`, `G.saveexec`): a lane mask is an fx.Boolean per lane, SCC an fx.Boolean, EXEC the Boolean "this lane
   is on" (relative to the FlyDSL `if` the code runs in). A branch reads them through `G.taken`.
2. Structure (`Structure`): the blocks in layout order as FlyDSL forms. Uniform: if, if/else, a loop with one exit
   target (do-while on the latch, exits after any part of the body), an if whose arms each decide whether a tail
   behind them runs (the decision carried to one `if` around the tail). Per lane (the compiler's idioms): a save-exec
   arm up to the EXEC restore (with or without its `s_cbranch_execz`), and a loop whose latch takes the broken lanes
   out of EXEC (`s_andn2_b64 exec, exec, S` / `s_cbranch_execnz`). Whatever does not fit (a branch into a loop,
   several exit targets, irreducible parts, an early `s_endpgm`) becomes the smallest single-entry single-exit span
   around it, run by a dispatch loop: `while state != exit:` with one `if state == k:` arm per block.
3. EXEC as data (`exec_state`): an EXEC write that no recognised form takes (an EXEC from a mask the kernel
   computed, an EXEC write in a dispatch span) changes `env["exec"]`, and the regions behind it run under
   `if env["exec"]:`; their scalar results are taken from a lane that ran (`G.unmask`).
"""

import re

import asm2region as A

BRANCH = re.compile(r"^(s_cbranch_\w+|s_branch)$")
ENDS = ("s_endpgm", "s_setpc_b64", "s_swappc_b64")


def is_branch(x):
    return bool(BRANCH.match(x.asm.split()[0]))


def writes_exec(asm):
    # a compare (SOPC: s_cmp*, s_bitcmp*) only reads its first operand (`s_bitcmp1_b32 exec_hi, 0`)
    if re.match(r"^s_(cmpk?|bitcmp[01])_\w+ ", asm):
        return False
    return bool(re.match(r"^(s_\w+_saveexec_b(32|64)|v_cmpx_\w+|s_\w+ exec(_lo|_hi)?,)", asm))


def restores_exec(asm):
    return bool(re.match(r"^s_(or|mov)_b(32|64) exec(_lo)?, ", asm))


def real(ins, blk):
    return [x for x in ins[blk.lo : blk.hi] if not x.pad]


def terminator(ins, blk):
    body = real(ins, blk)
    last = body[-1] if body else None
    if last is not None and (is_branch(last) or last.asm.split()[0] in ENDS):
        return last
    return None


def units_of(text):
    r = A.parse_operand(text)
    return set(r.units()) if isinstance(r, A.Reg) else set()


# --------------------------------------------------------------------------------------------------
# 1. Control lines as FlyDSL code
# --------------------------------------------------------------------------------------------------

_VCMP = re.compile(r"^v_cmp(x?)_([a-z]+)_([iuf](?:16|32|64))(?:_e32|_e64)?$")
_SCMP = re.compile(r"^s_cmp_(eq|lg|gt|ge|lt|le)_([iu](?:32|64))$")
_BITCMP = re.compile(r"^s_bitcmp([01])_b(32|64)$")
_MOP = re.compile(r"^s_(and|or|xor|andn2|orn2|nand|nor|xnor|not|mov|cselect|bfm)_b64$")
_SAVEEXEC = re.compile(r"^s_(and|or|xor|andn2|orn2|nand|nor|xnor)_saveexec_b64$")
_CONDS = {"eq", "ne", "lg", "lt", "le", "gt", "ge", "f", "t", "o", "u", "nge", "nlg", "ngt", "nle", "neq", "nlt", "tru"}


def _operand(tok):
    """A control line's operand as Python source: a register in quotes, or a number."""
    t = tok.strip()
    if t in ("vcc", "exec", "scc") or re.match(r"^[vs](\d+|\[\d+:\d+\])$", t):
        return f'"{t}"'
    try:
        return repr(int(t, 0))
    except ValueError:
        pass
    try:
        return repr(float(t))
    except ValueError:
        return None


def carry_code(asm):
    """The glue line for a v_cndmask_b32 whose mask (VCC or an SGPR pair) was written in an earlier block, or an
    s_cselect_b32 on the SCC of a control line in front of it (the lifter's "register-carry": a region cannot take
    VCC or SCC as a live-in): a select on the mask or flag in env; None if the line is another one."""
    m = re.match(r"^s_cselect_b32 (s\d+), (\S+), (\S+)$", asm)
    if m:  # (the SCC of a control line in front of it)
        dst, a, b = m.groups()
        a, b = _operand(a), _operand(b)
        return None if a is None or b is None else f'env = G.cselect(env, "{dst}", {a}, {b})  # {asm}'
    m = re.match(r"^v_cndmask_b32_e(?:32|64) (v\d+), (\S+), (\S+), (vcc|s\[\d+:\d+\])$", asm)
    if m is None:
        return None
    dst, a, b, cond = m.groups()
    a, b = _operand(a), _operand(b)
    if a is None or b is None:
        return None
    return f'env = G.cndmask(env, "{dst}", {a}, {b}, "{cond}")  # {asm}'


def rewrite_lines(fn, rewrites):
    """Lines the lifter left out, as its rewrite of them (FlyDSL code on the register file R, the env), where they
    stand: one local function, so that the names a rewrite binds (R, w0, ...) are not carried through a FlyDSL
    `if` around it. rewrites: [(asm, rewrite)]; the lines of the kernel body."""
    out = [f"def {fn}(R):", f'    """{"; ".join(asm for asm, _ in rewrites)}: the lifter\'s rewrite."""']
    out += ["    " + line for _asm, rw in rewrites for line in rw.splitlines()]
    return out + ["    return R", f"env = {fn}(dict(env))"]


def usable_rewrite(rw, masked):
    """rw, the lifter's rewrite of a line, if it has nothing left to write (no TODO in it), and reads no EXEC in a
    block whose EXEC no FlyDSL form computes (masked: the hardware's EXEC is not the kernel's there); else None."""
    return rw if rw and "TODO" not in rw and not (masked and "exec_mask()" in rw) else None


def lifter_rewrite(x, masked):
    """usable_rewrite of the lifter's rewrite of line x (a line the lifter leaves out), else None."""
    return usable_rewrite(getattr(x.inst, "rewrite", None), masked) if x.inst and x.inst.kind == "gap" else None


def _kept_value(x):
    """What control line x leaves for a later line (a compare's mask or SCC, a mask operation's
    result; not EXEC), the value a G.keep holds where x stands; None for other lines."""
    mnemonic, ops, _mods = A.split_asm(x.asm)
    m = _VCMP.match(mnemonic)
    if m and not m.group(1) and ops:
        return ops[0]
    if _SCMP.match(mnemonic) or _BITCMP.match(mnemonic):
        return "scc"
    if _MOP.match(mnemonic) and ops and ops[0] != "exec":
        return ops[0]
    return None


def ctl_code(x, opaque=False, again=False):
    """The FlyDSL line (one call into the glue) that does to the register file what control line x does, or None
    when there is none (the line is then written by hand). opaque: an eq / ne vector compare of two 32-bit
    registers is the instruction itself (see the glue's vcmp). again: a 32-bit scalar compare that repeats an
    earlier one of the same values is the instruction itself (the glue's scmp)."""
    mnemonic, ops, mods = A.split_asm(x.asm)
    if mods:
        return None
    args = [_operand(o) for o in ops]
    if None in args:
        return None
    m = _VCMP.match(mnemonic)
    if m and m.group(2) in _CONDS and len(args) == 3:
        cmpx = ", x=True" if m.group(1) else ""
        # of two registers (GVN puts one for the other; a constant for a register moves no register)
        two_regs = all(a.startswith('"') for a in args[1:])
        if opaque and not m.group(1) and m.group(2) in ("eq", "ne") and m.group(3) in ("i32", "u32") and two_regs:
            cmpx = ", opaque=True"
        return f'env = G.vcmp(env, {args[0]}, "{m.group(2)}", "{m.group(3)}", {args[1]}, {args[2]}{cmpx})'
    m = _SCMP.match(mnemonic)
    if m and len(args) == 2:
        mi = ", opaque=True" if again and m.group(2).endswith("32") else ""
        return f'env = G.scmp(env, "{m.group(1)}", "{m.group(2)}", {args[0]}, {args[1]}{mi})'
    m = _BITCMP.match(mnemonic)
    if m and len(args) == 2:
        return f"env = G.bitcmp(env, {m.group(1)}, {m.group(2)}, {args[0]}, {args[1]})"
    m = _MOP.match(mnemonic)
    if m and len(args) == (2 if m.group(1) in ("not", "mov") else 3):
        return f'env = G.mop(env, "{m.group(1)}", {", ".join(args)})'
    m = _SAVEEXEC.match(mnemonic)
    if m and len(args) == 2:
        return f'env = G.saveexec(env, "{m.group(1)}", {args[0]}, {args[1]})'
    return None


# --------------------------------------------------------------------------------------------------
# 2. Structure
# --------------------------------------------------------------------------------------------------


class Unstructured(Exception):
    """Blocks lo..hi-1 do not fit a FlyDSL form: the dispatch span has to cover them."""


class Structure:
    """The blocks as a tree of FlyDSL forms (see the module docstring). Nodes:

    ("block", b)
    ("uif", b, then, else or None, join)               b ends in a uniform branch; then runs when it is not taken
    ("lif", b, arm, mask, saved, join)                 b ends in s_and_saveexec_b64 saved, mask
    ("loop", h, end, segments[, x])                    segments [(nodes, x, how)]: how "exit" (x leaves on taken),
                                                       "back" (x == end goes round on taken), None (s_branch back);
                                                       it leaves to end + 1, or to x (the join of a "jif")
    ("xloop", h, end, segments, [(nodes, t)], j)       a loop as "loop" that leaves to several blocks t: the exit
                                                       taken is carried in `_state`, then the code of that exit
                                                       (t up to the next one) runs; all go on at j
    ("lloop", h, end, nodes, saved)                    per-lane loop: the lanes of `saved` leave
    ("rloop", t, e, nodes, x)                          a rotated loop: the latch t on top, entered at t + 1; one
                                                       trip is nodes (t+1..e) then t, whose branch leaves to x
    ("tif", b, then, else or None, t, tail, e)         an if whose arms each end in a branch that decides whether
                                                       the tail t..e-1 runs (a `decider`; without an else arm, b's
                                                       branch goes straight to t): the decision is carried in
                                                       `_go` to one `if` around the tail, as "skip it": an arm
                                                       that always runs it gives False, which LLVM folds where the
                                                       branch is tail-duplicated (True ands EXEC, unknown)
    ("eloop", b, then, [loop], h, t)                   a loop entered at two blocks: b falls through then (b+1..h-1)
                                                       into its head h, b's branch goes to t inside it; the loop
                                                       ("loop" / "xloop") starts with ("first", h, t, nodes), the
                                                       head part h..t-1, which the first trip skips when b's branch
                                                       was taken (`_skip`)
    ("jif", b, then, else, j, e)                       an if / else whose join j is laid out between the arms: the
                                                       then arm falls into j, the else arm goes back to it, and j
                                                       ends in `s_branch e` over the else arm
    ("dispatch", lo, hi)                               blocks lo..hi-1, one arm each

    A sequence lo..hi goes on to `cont`, hi unless the blocks behind it in the listing are not where its code
    goes (the then arm of an if whose tail LLVM laid out behind the else arm, the trip of a rotated loop).
    A per-lane if may end where its sequence ends with the EXEC restore at the top of the block it goes on to,
    a restore other arms reach as well (both arms of an if, the latch of a rotated loop): such a restore is taken
    only when every way into its block comes out of such an if (`claims`, checked when the tree is built).
    """

    def __init__(self, ins, blocks):
        self.ins, self.blocks, self.n = ins, blocks, len(blocks)
        # successors with the end of the function as block n (s_endpgm, falling off the last block)
        self.succ = []
        for b in blocks:
            t = terminator(ins, b)
            if not hasattr(b, "succ0"):  # the edges as cut; this structure removes some from b.succ
                b.succ0 = list(b.succ)
            b.succ = list(b.succ0)
            self.succ.append(list(b.succ) if b.succ or (t is not None and t.asm.split()[0] != "s_endpgm") else [])
            if not self.succ[-1]:
                self.succ[-1] = [self.n]
        self.preds = [[] for _ in range(self.n + 1)]
        for b in blocks:
            for s in self.succ[b.id]:
                self.preds[s].append(b.id)
        self.spans = []
        self.why = {}  # dispatch span -> the block that did not fit
        self.exec_const = {}  # line -> (64-bit EXEC, note): see exec_state
        self.known = {}  # block -> its one successor, for a branch whose outcome is known
        self._known_flag_branches()
        self._vcc_exec_branches()
        self.dead = self._tail_duplicates()
        self.ool = self._out_of_line()
        # blocks not written where they stand in the layout
        self.gone = {y for arm in self.ool_arm.values() for y in arm} | self.dead

    def live_next(self, b):
        """The block behind b in the layout, past the blocks written elsewhere or not at all."""
        y = b + 1
        while y < self.n and y in self.gone:
            y += 1
        return y

    _POS = {
        "s_cbranch_execz": "s_cbranch_execnz",
        "s_cbranch_vccz": "s_cbranch_vccnz",
        "s_cbranch_scc0": "s_cbranch_scc1",
    }

    def _walk_code(self, q, strict, limit=64):
        """The straight code from block q, as [(blocks, lines, end)] after each block: end ("to", z) when
        the block goes on to z only, ("if", branch, where it goes when the condition holds, where else) at the first
        conditional branch (a block that is only `s_branch` behind it followed, the polarity normalised), where the
        walk stops; it stops at s_endpgm too, and (strict) in front of a block entered from elsewhere as well."""
        out, blocks, lines, y = [], [], [], q
        while y < self.n and len(blocks) < limit and y not in blocks:
            if strict and y != q and self.preds[y] != [blocks[-1]]:
                break
            blocks.append(y)
            t = self.term(y)
            lines += [x.asm for x in real(self.ins, self.blocks[y]) if x is not t]
            g = self.goes(y)
            if g is None:
                op = t.asm.split()[0]
                if len(self.succ[y]) != 2:
                    break
                fall, tgt = self.succ[y]
                if self.only(fall) == ["s_branch"] and self.preds[fall] == [y]:
                    blocks.append(fall)
                    fall = self.succ[fall][0]
                if op in self._POS:
                    op, fall, tgt = self._POS[op], tgt, fall
                out.append((list(blocks), tuple(lines), ("if", op, tgt, fall)))
                break
            if len(self.succ[y]) != 1 or self.succ[y] == [self.n]:
                break
            y = self.succ[y][0]
            out.append((list(blocks), tuple(lines), ("to", y)))
        return out

    def _tail_duplicates(self):
        """LLVM's tail duplication copies a join (and the header of the next if) into the
        predecessors (the same lines, the same branch with the polarity flipped). A copy: straight code entered at
        its first block only, starting with an EXEC restore, whose lines and way out are those of the code from
        another block (the original, which may be entered in the middle as well). The ways into the copy go to the
        original; the copy is not written. Both run the same lines and go to the same place, so nothing changes;
        LLVM may duplicate the tail again (its choice). When both are such copies of each other, the one entered by
        falling into it is taken as the copy."""
        self.retarget = {}
        starts = {}
        for q in range(self.n):
            body = real(self.ins, self.blocks[q])
            if body and restores_exec(body[0].asm) and self.preds[q]:
                starts.setdefault(body[0].asm, []).append(q)
        dead = set()

        def copy_of(c, o):
            """The blocks of copy c if it is a copy of the code from o, else None."""
            walk = self._walk_code(c, strict=True)
            if not walk:
                return None
            cb, cl, cend = walk[-1]
            if cend[0] == "to" and self.preds[cend[1]] == [cb[-1]]:
                return None  # (strict stopped at the end of the code, not at a join)
            for ob, ol, oend in self._walk_code(o, strict=False):
                if set(ob) & set(cb):
                    return None
                if ol == cl and oend == cend:
                    return cb
                if len(ol) > len(cl):
                    return None
            return None

        def fell(q):
            return len(self.preds[q]) == 1 and self.preds[q][0] == q - 1 and self.goes(q - 1) == []

        for qs in starts.values():
            for i, a in enumerate(qs):
                for c in qs[i + 1 :]:
                    if a in dead or c in dead:
                        continue
                    ca, cc = copy_of(a, c), copy_of(c, a)  # a as a copy of c, c as a copy of a
                    if ca and cc:
                        ca, cc = (
                            (ca, None)
                            if fell(a) and not fell(c)
                            else (None, cc) if fell(c) and not fell(a) else (None, None)
                        )
                    if not ca and not cc:
                        continue
                    copy, orig, cb = (a, c, ca) if ca else (c, a, cc)
                    ps = list(self.preds[copy])
                    if any(
                        self.succ[p] != [copy]
                        and not (self.is_cbranch(p) and self.target(p) == copy and self.succ[p][0] != copy)
                        for p in ps
                    ):
                        continue  # (a way in that falls into the copy from a conditional branch: not taken)
                    for p in ps:
                        self.succ[p] = [orig if s == copy else s for s in self.succ[p]]
                        self.blocks[p].succ = list(self.succ[p])
                        if self.term(p) is not None and self.term(p).target is not None:
                            self.retarget[p] = orig
                        self.preds[orig].append(p)
                    for y in cb:
                        for s in self.succ[y]:
                            self.preds[s] = [z for z in self.preds[s] if z != y]
                        self.preds[y] = []
                    dead |= set(cb)
        return dead

    def _vcc_exec_branches(self):
        """`s_mov_b64 vcc, exec; s_cbranch_execz / execnz` is LLVM's uniform branch on a true
        flag (SIPreEmitPeephole folds `vccz` / `vccnz` on `vcc = exec` into an EXEC test). Where no per-lane form is
        around it, EXEC is the kernel's and not zero: execnz always goes, execz never does. Folded here; the
        structure must then find each such block outside every per-lane form and outside a block run under a
        computed EXEC (checked after the build: `prepare`)."""
        self.folded = set()
        for b in self.blocks:
            body = real(self.ins, b)
            if b.id in self.known or len(body) < 2 or body[-2].asm != "s_mov_b64 vcc, exec":
                continue
            op = body[-1].asm.split()[0]
            if op not in ("s_cbranch_execz", "s_cbranch_execnz") or len(self.succ[b.id]) != 2:
                continue
            keep = self.succ[b.id][1] if op == "s_cbranch_execnz" else self.succ[b.id][0]
            for s in self.succ[b.id]:
                if s != keep:
                    self.preds[s] = [p for p in self.preds[s] if p != b.id]
            self.known[b.id] = keep
            self.succ[b.id] = [keep]
            b.succ = [keep]
            self.folded.add(b.id)

    def _flag_value(self, b, k, units, seen):
        """The constant the register pair `units` holds in front of line k of block b on every way
        there (`s_mov_b64 X, -1 / 0`), or None."""
        for x in reversed([y for y in self.ins[self.blocks[b].lo : k] if not y.pad]):
            if x.defs & units:
                m = re.match(r"^s_mov_b64 s\[\d+:\d+\], (-1|0)$", x.asm)
                return int(m.group(1)) if m and x.defs >= units else None
        if b in seen or not self.preds[b]:
            return None
        seen = seen | {b}
        vals = {self._flag_value(p, self.blocks[p].hi, units, seen) for p in self.preds[b]}
        return vals.pop() if len(vals) == 1 else None

    def _known_flag_branches(self):
        """StructurizeCFG's flow flags: `s_mov_b64 X, -1` on every way into
        `s_andn2_b64 vcc, exec, X; s_cbranch_vccnz/vccz` (or `0` into `s_and_b64 vcc, exec, X`) makes VCC zero, so
        the branch's outcome is known. The edge never taken is removed."""
        for b in self.blocks:
            t = terminator(self.ins, b)
            op = t.asm.split()[0] if t is not None else ""
            if op not in ("s_cbranch_vccnz", "s_cbranch_vccz") or len(self.succ[b.id]) != 2:
                continue
            body = real(self.ins, b)
            m = re.match(r"^s_(andn2|and)_b64 vcc, exec, (s\[\d+:\d+\])$", body[-2].asm) if len(body) > 1 else None
            if m is None:
                continue
            v = self._flag_value(b.id, body[-2].k, units_of(m.group(2)), frozenset())
            if v is None or v != (-1 if m.group(1) == "andn2" else 0):
                continue
            keep = self.succ[b.id][0] if op == "s_cbranch_vccnz" else self.succ[b.id][1]  # VCC is zero
            for s in self.succ[b.id]:
                if s != keep:
                    self.preds[s] = [p for p in self.preds[s] if p != b.id]
            self.known[b.id] = keep
            self.succ[b.id] = [keep]
            b.succ = [keep]

    def _out_of_line(self):
        """{t: b} for an out-of-line arm t of block
        b: reached only by b's conditional branch, laid out elsewhere (not at b + 1), ending in s_branch to y in
        front of t, behind b. For the structure, b's branch goes to y with t's code on the way: y = b + 1 is
        `if taken: t` ("oif"); y further down is an if/else whose else arm starts with t (as if t stood at y).
        t is skipped where it stands in the layout.
        The arm can be several blocks t..c, each falling into the next (laid out in front of b),
        and end without a branch where it fell into a tail-duplicated copy. self.ool_arm[t] = [t..c]."""
        ool, self.ool_arm = {}, {}
        for t in range(self.n):
            if len(self.preds[t]) != 1 or t in self.dead:
                continue
            b = self.preds[t][0]
            if not self.is_cbranch(b) or self.target(b) != t or t == b + 1:
                continue
            c = t
            while self.goes(c) == [] and self.succ[c] == [c + 1] and self.preds[c + 1] == [c] and c + 1 != b:
                c += 1
            g = self.goes(c)
            # (or a block that fell into a tail-duplicated copy: it goes to the original now)
            moved = g == [] and len(self.succ[c]) == 1 and c + 1 in self.dead
            if not moved and not g or t <= b <= c:
                continue
            y = self.succ[c][0]
            if y <= b or t <= y <= c or b < t and c < y:
                continue  # (laid out between b and y, where its block stands: an exit of a loop, an else arm)
            ool[t] = b
            self.ool_arm[t] = list(range(t, c + 1))
        for t, b in ool.items():
            c = self.ool_arm[t][-1]
            y = self.succ[c][0]
            self.preds[y] = [b if p == c else p for p in self.preds[y]]
        return ool

    def goes(self, b):
        """Where b's terminator goes: [target] for s_branch or a branch known to be taken, [] when it falls
        through only (no branch, or one known not taken), None for a conditional branch."""
        t = self.term(b)
        op = t.asm.split()[0] if t is not None else ""
        if op == "s_branch" or b in self.known and self.known[b] != b + 1:
            return [self.succ[b][0]]
        if t is None or b in self.known:
            return []
        return None

    def build(self):
        self.no_share = set()  # restores some way reaches outside a per-lane if: not shared again
        while True:
            self.absorbed, self.consumed, self.cond_blocks, self.skip = set(), set(), set(), set()
            self.claims = {}  # restore block -> its predecessors inside a per-lane if that ends there
            self.deciders = {}  # block -> True: taken runs the tail of its "tif", False: not taken runs it
            self.depth = 0  # per-lane forms around the sequence being built
            try:
                tree = self.seq(0, self.n)
            except Unstructured as e:
                self.add_dispatch(*e.args)
                continue
            bad = {r for r, ps in self.claims.items() if set(self.preds[r]) - ps}
            if not bad:
                return tree
            self.no_share |= bad

    def add_dispatch(self, lo, hi):
        start = (lo, hi)
        while True:
            nlo, nhi = lo, hi
            for x in range(lo, min(hi, self.n)):
                for s in self.succ[x]:
                    nlo, nhi = min(nlo, s), max(nhi, s)
            for x in range(lo + 1, min(hi, self.n + 1)):
                for p in self.preds[x]:
                    nlo, nhi = min(nlo, p), max(nhi, p + 1)
            for a, c in self.spans:
                if a < nhi and nlo < c:
                    nlo, nhi = min(nlo, a), max(nhi, c)
            if (nlo, nhi) == (lo, hi):
                break
            lo, hi = nlo, nhi
        hi = min(hi, self.n)
        if (lo, hi) in self.spans:  # no progress: the whole function
            lo, hi = 0, self.n
        self.spans = [(a, c) for a, c in self.spans if not (a < hi and lo < c)] + [(lo, hi)]
        self.why[(lo, hi)] = start

    def term(self, b):
        return terminator(self.ins, self.blocks[b])

    def target(self, b):
        if b in getattr(self, "retarget", {}):  # a tail-duplicated copy's way in goes to the original
            return self.retarget[b]
        t = self.term(b)
        return next(blk.id for blk in self.blocks if blk.lo == t.target)

    def lane_seq(self, *args, **kw):
        """A sequence inside a per-lane form (EXEC is some of the lanes there)."""
        self.depth += 1
        try:
            return self.seq(*args, **kw)
        finally:
            self.depth -= 1

    def seq(self, lo, hi, header=None, cont=None):
        cont = hi if cont is None else cont
        for x in range(lo + 1, hi):
            if x not in self.gone and any(not lo <= p < hi for p in self.preds[x]):
                raise Unstructured(x, x + 1)
        out, b = [], lo
        while b < hi:
            if b in self.gone:  # written at the branch that goes to it, or not at all (a copy)
                b += 1
                continue
            span = next(((a, c) for a, c in self.spans if a == b), None)
            if span is not None:
                if span[1] > hi:
                    raise Unstructured(lo, span[1])
                node, nxt, goes = ("dispatch", b, span[1]), span[1], span[1]
            else:
                back = [j for j in self.preds[b] if b <= j < hi]
                if back and b != header and b > lo and all(b < p < hi for p in self.preds[b]):
                    node, nxt, goes = self.rloop(b, max(back), hi, cont)
                elif back and b != header:
                    node, nxt = self.loop(b, max(back), hi, cont)
                    goes = node[4] if node[0] == "loop" and len(node) > 4 else nxt
                else:
                    node, nxt, goes = self.step(b, hi, cont)
            # where the code of the node goes on to has to be where the sequence does (None: its last block's
            # branch is the form around it)
            while nxt < hi and nxt in self.gone:  # an out-of-line arm is written at its branch
                nxt += 1
            if goes is not None and goes != (nxt if nxt < hi else cont):
                raise Unstructured(b, max(nxt, goes) + 1)
            out.append(node)
            b = nxt
        return out

    def step(self, b, hi, cont):
        """(node, the block behind it in the listing, the block its code goes on to or None)."""
        lie = self.lane_ifelse(b, hi, cont)
        if lie is not None:
            return lie
        body = real(self.ins, self.blocks[b])
        m = re.match(r"^s_and_b64 exec, exec, (\S+)$", body[-1].asm) if body else None
        if m and b not in self.consumed and self.only(b + 1) == ["s_cbranch_execz"] and self.target(b + 1) == hi:
            # an if nested in a per-lane arm that ends where the arm does (LLVM narrows EXEC without
            # saving it; the arm's restore ends both): `if mask: b+2..hi-1`
            first = real(self.ins, self.blocks[hi]) if hi < self.n else []
            ends = first and (restores_exec(first[0].asm) or [x.asm for x in first] == ["s_endpgm"])
            if hi == cont and ends and self.preds[b + 2] == [b + 1]:
                self.absorbed |= {body[-1].k, real(self.ins, self.blocks[b + 1])[0].k}
                self.consumed.add(b + 1)
                return ("nif", b, m.group(1), [("block", b + 1)] + self.lane_seq(b + 2, hi, cont=cont)), hi, cont
        lif = self.lane_if(b, hi, cont)
        if lif is not None:
            return lif
        t = self.term(b)
        op = t.asm.split()[0] if t is not None else ""
        if b in self.known:  # a branch with a known outcome is an s_branch, or no branch
            t, op = (t, "s_branch") if self.goes(b) else (None, "")
        if t is None or b in self.consumed:
            if self.succ[b] != [self.live_next(b)] and b not in self.consumed:
                raise Unstructured(b, b + 1)
            return ("block", b), b + 1, None if b in self.consumed else self.succ[b][0]
        if op == "s_endpgm":
            # (the code after a loop exit that ends the kernel; blocks written elsewhere may follow)
            if self.live_next(b) >= hi and self.n in (hi, cont):
                return ("block", b), b + 1, self.n
            raise Unstructured(b, b + 1)
        if op == "s_branch":
            tgt = self.succ[b][0]
            if tgt == self.live_next(b) or tgt == cont and self.live_next(b) >= hi:
                return ("block", b), b + 1, tgt
            if tgt == b + 2 and self.rotated(b + 1, hi):
                return ("block", b), b + 1, None  # into a rotated loop: it starts at b + 1, entered at b + 2
            if (
                tgt > b + 2
                and self.rotated(b + 1, hi)
                and self.only(tgt - 1) == ["s_cbranch_execz"]
                and all(self.succ[y] == [y + 1] for y in range(b + 1, tgt - 1))
            ):
                return ("block", b), b + 1, None  # into a rotated per-lane loop, its latch on top
            raise Unstructured(b, b + 1)
        if op.startswith("s_cbranch"):
            tgt, pre = self.target(b), []
            if self.ool.get(tgt) == b:  # taken runs the out-of-line arm, which goes on at y
                arm = self.ool_arm[tgt]
                tgt = self.succ[arm[-1]][0]
                self.consumed |= set(arm)
                pre = [("block", y) for y in arm]  # the else arm starts with it
                if tgt == self.live_next(b):
                    self.cond_blocks.add(b)
                    return ("oif", b, pre, tgt), b + 1, tgt
            if tgt == b + 1:
                return ("block", b), b + 1, b + 1
            if b + 1 < tgt <= hi:
                entered = self.entered_loop(b, tgt, hi)
                if entered is not None:
                    return entered
                # first: arms that each decide whether a tail runs (the then arm can end in s_branch over the else
                # arm as an if/else does, but the else arm does not go on to that block)
                tif = self.carried(b, tgt, hi, cont) if not pre else None
                if tif is not None:
                    x, t, e, deciders = tif
                    # a decider's flag is carried to the tail (a value, not a branch condition): FlyDSL computes it
                    self.consumed |= set(deciders)
                    self.cond_blocks.add(b)
                    self.deciders.update(deciders)
                    if x is None:  # no else arm: b's branch goes to the tail
                        then, els = self.seq(b + 1, t, cont=e), None
                    else:
                        then = self.seq(b + 1, tgt, cont=x) + self.seq(x, t, cont=e)
                        els = self.seq(tgt, x, cont=e)
                    end = min(e, hi)  # e == cont behind hi: the tail is the rest of the sequence
                    return ("tif", b, then, els, t, self.seq(t, end, cont=e), e), end, e
                jif = self.join_between(b, tgt, hi) if not pre else None
                if jif is not None:
                    j, e = jif
                    self.consumed.add(j)
                    self.cond_blocks.add(b)
                    then = self.seq(b + 1, j, cont=j) if j > b + 1 else []
                    return ("jif", b, then, self.seq(tgt, e, cont=j), j, e), e, e
                last = tgt - 1
                while last in self.gone and last > b + 1:  # the arm's last block written there
                    last -= 1
                lt = self.term(last)
                # if/else: the then arm ends in s_branch over the else arm, or in s_endpgm (an early exit: the
                # else arm then runs to the end of the function too)
                ends = lt is not None and (bool(self.goes(last)) or lt.asm == "s_endpgm" and hi == self.n)
                if last > b and ends and last not in self.consumed:
                    e = self.succ[last][0]
                    if tgt < e <= hi:
                        self.consumed.add(last)
                        self.cond_blocks.add(b)
                        return ("uif", b, self.seq(b + 1, tgt, cont=e), pre + self.seq(tgt, e), e), e, e
                tail = self.else_before_tail(b, tgt, hi)
                if tail is not None:
                    # the then arm goes on in blocks x..e-1, laid out behind the else arm tgt..x-1
                    x, e = tail
                    self.consumed.add(x - 1)
                    self.cond_blocks.add(b)
                    then = self.seq(b + 1, tgt, cont=x) + self.seq(x, e)
                    return ("uif", b, then, pre + self.seq(tgt, x, cont=e), e), e, e
                self.cond_blocks.add(b)
                return ("uif", b, self.seq(b + 1, tgt), pre or None, tgt), tgt, tgt
        raise Unstructured(b, b + 1)

    def join_between(self, b, tgt, hi):
        """(j, e) when the join of b's if / else is laid out between its arms: j = tgt - 1 ends the
        then arm b+1..j-1 and ends in `s_branch e` over the else arm tgt..e-1, which goes back to j (its loop
        leaves there). j runs behind either arm; None otherwise."""
        j = tgt - 1
        if j <= b or j in self.consumed or j in self.gone or self.goes(j) is None or len(self.goes(j)) != 1:
            return None
        e = self.goes(j)[0]
        if not tgt < e <= hi or any(p != b and not tgt <= p < e for p in self.preds[tgt]):  # (a loop may start it)
            return None
        ps = self.preds[j]
        if not any(tgt <= p < e for p in ps) or any(not b <= p < e for p in ps):
            return None
        return j, e

    def else_before_tail(self, b, tgt, hi):
        """(x, e) when the else arm tgt..x-1 of b's branch ends in s_branch to e and blocks x..e-1 are the rest of
        the then arm (entered from it only); None otherwise."""
        if self.preds[tgt] != [b]:
            return None
        for x in range(tgt + 1, hi):
            lt = self.term(x - 1)
            if lt is None or not self.goes(x - 1):
                continue
            e = self.succ[x - 1][0]
            if not x < e <= hi:
                continue
            if all(b < p < tgt for p in self.preds[x]) and all(
                all(lo <= p < up for p in self.preds[y]) for lo, up in ((tgt, x), (x, e)) for y in range(lo + 1, up)
            ):
                return x, e
            return None
        return None

    def carried(self, b, tgt, hi, cont=None):
        """(x, t, e, {decider: taken runs the tail}) when the arms of b's branch each end in a decision whether
        blocks t..e-1 run, and both go on at e: the then arm b+1..t-1 with b's branch going to t (x None), or the
        then arm b+1..tgt-1 going on in x..t-1 behind the else arm tgt..x-1, or the then arm b+1..tgt-1 ending in
        `s_branch t` over the else arm tgt..t-1 (x = t; that decider is None: it always runs the tail). e may be
        the block the sequence goes on to behind hi (`cont`): the tail is then the rest of the sequence. None
        otherwise."""

        def goes_on(t, e):
            return t < e <= hi or e == cont

        def decision(end, t):
            """How an arm laid out up to block end-1 ends: (block, taken runs the tail, e), from `s_cbranch e`
            falling into t, or `s_cbranch t` falling into a block that is only `s_branch e`."""
            d = end - 1
            if end == t and self.is_cbranch(d) and goes_on(t, self.target(d)) and self.succ[d] == [t, self.target(d)]:
                return d, False, self.target(d)
            only = [x.asm.split()[0] for x in real(self.ins, self.blocks[d])]
            if only == ["s_branch"] and d - 1 > b and self.is_cbranch(d - 1) and self.succ[d - 1] == [d, t]:
                e = self.succ[d][0]
                return (d - 1, True, e) if goes_on(t, e) else None
            return None

        def inside(lo, up):  # blocks lo+1..up-1 are entered only from lo..up-1
            return all(lo <= p < up for y in range(lo + 1, up) for p in self.preds[y])

        over = self.term(tgt - 1) if tgt - 1 > b else None
        if over is not None and over.asm.startswith("s_branch") and self.preds[tgt] == [b]:
            t = self.succ[tgt - 1][0]
            last = decision(t, t) if tgt < t < hi else None
            if last is not None and last[0] >= tgt and last[0] not in self.consumed and tgt - 1 not in self.consumed:
                d, run, e = last
                if sorted(self.preds[t]) == sorted([tgt - 1, d]) and inside(b + 1, tgt) and inside(tgt, t):
                    return t, t, e, {tgt - 1: None, d: run}

        for t in range(tgt, hi):
            last = decision(t, t)
            if last is None or last[0] in self.consumed:
                continue
            d, run, e = last
            if t == tgt:
                if sorted(self.preds[t]) == sorted([b, d]):
                    return None, t, e, {d: run}
                continue
            if self.preds[tgt] != [b]:
                return None
            for x in range(tgt + 1, t):
                other = decision(x, t)
                if other is None or other[2] != e or other[0] in self.consumed or other[0] < tgt:
                    continue
                ways = sorted(self.preds[t]) == sorted([d, other[0]])
                if ways and x <= d and all(b < p < tgt for p in self.preds[x]):
                    return x, t, e, {d: run, other[0]: other[1]}
        return None

    def entered_loop(self, b, tgt, hi):
        """A loop with two ways in (irreducible): b's branch goes to tgt inside the loop h..end, and b
        falls through b+1..h-1 (entered from b only) into the head h. The blocks h..tgt-1 are the head part, which
        the first trip skips when b's branch was taken: a flag (`_skip`) from b's condition, False on the trips
        behind. The loop is built as if b did not go to tgt. (node, the block behind it, the same) or None."""
        heads = [h for h in range(b + 1, tgt) if any(tgt <= p < hi for p in self.preds[h])]
        if not heads or b in self.consumed:
            return None
        h = heads[0]
        end = max(p for p in self.preds[h] if tgt <= p < hi)
        if sorted(p for p in self.preds[h] if p != end) != [h - 1] or (h - 1 != b and self.succ[h - 1] != [h]):
            return None
        if any(not b <= p < h for y in range(b + 1, h) for p in self.preds[y]):
            return None
        if any(not h <= p < tgt for y in range(h + 1, tgt) for p in self.preds[y]):
            return None
        if any(p != b and not h <= p < tgt for p in self.preds[tgt]):
            return None
        then = self.seq(b + 1, h, cont=h) if h > b + 1 else []
        saved = self.preds[tgt]
        self.preds[tgt] = [p for p in saved if p != b]
        try:
            node, nxt = self.loop(h, end, hi)
        finally:
            self.preds[tgt] = saved
        if node[0] not in ("loop", "xloop"):
            raise Unstructured(b, end + 1)
        nodes, x, how = node[3][0]
        cut = next((i for i in range(len(nodes) + 1) if _covered(nodes[:i]) == set(range(h, tgt))), None)
        if cut is None:
            raise Unstructured(b, end + 1)  # a form of the loop's first part reaches over tgt
        segments = [([("first", h, tgt, nodes[:cut])] + nodes[cut:], x, how)] + node[3][1:]
        return ("eloop", b, then, [node[:3] + (segments,) + node[4:]], h, tgt), nxt, nxt

    def is_cbranch(self, b):
        t = self.term(b)
        return t is not None and t.asm.startswith("s_cbranch") and b not in self.known

    def rotated(self, t, hi):
        """Block t is only entered from blocks behind it in the sequence: the latch of a rotated loop."""
        return t < hi and bool(self.preds[t]) and all(t < p < hi for p in self.preds[t])

    def only(self, b):
        """The mnemonics of block b's lines."""
        return [x.asm.split()[0] for x in real(self.ins, self.blocks[b])] if b < self.n else []

    def lane_rloop(self, t, e, hi):
        """The compiler's per-lane loop laid out with its latch on top, in two blocks:
        t: ... s_andn2_b64 exec, exec, S | t+1: s_cbranch_execz x | t+2..e: the body, going back to t;
        the block in front jumps over t, t+1 into t+2; x starts with the restore of S. One trip: t+2..e, then t.
        The latch may be a chain t..L: t..L-1 each start with an EXEC restore (the joins of ifs nested at the end of
        the body, innermost first) and fall into the next; L ends in the s_andn2_b64. x may be laid out elsewhere
        (an out-of-line block that goes on behind the loop): it is written behind the loop."""
        L = t
        while L < e and self.succ[L] == [L + 1] and self.preds[L + 1] and L + 1 < e:
            last = real(self.ins, self.blocks[L])
            if last and re.match(r"^s_andn2_b64 exec, exec, ", last[-1].asm):
                break
            if not last or not restores_exec(last[0].asm):
                return None
            L += 1
        last = real(self.ins, self.blocks[L])
        m = re.match(r"^s_andn2_b64 exec, exec, (\S+)$", last[-1].asm) if last else None
        h = L + 2
        if m is None or e >= hi or h > e or self.only(L + 1) != ["s_cbranch_execz"]:
            return None
        saved, x = m.group(1), self.target(L + 1)
        if self.succ[L + 1] != [h, x] or t <= x <= e or x >= self.n:
            return None
        first = real(self.ins, self.blocks[x])
        if not first or not self._restore(saved).match(first[0].asm) or self.preds[x] != [L + 1]:
            return None
        if self.preds[L + 1] != [L] or any(not h <= p <= e for p in self.preds[t]):
            return None
        for y in range(t + 1, L + 1):
            if any(not (h <= p <= e or p == y - 1) for p in self.preds[y]):
                return None
        if any(not (p < t or p == L + 1) for p in self.preds[h]):
            return None
        for y in range(h + 1, e + 1):
            if y not in self.gone and any(not t <= p <= e for p in self.preds[y]):
                return None
        for y in range(h, e + 1):
            if y not in self.gone and any(not t <= s <= e and self.ool.get(s) != y for s in self.succ[y]):
                return None  # leaves the loop from elsewhere too
        self.consumed.add(L + 1)
        nodes = self.lane_seq(h, e + 1, cont=L) + [("block", L)]
        self.absorbed |= {last[-1].k, real(self.ins, self.blocks[L + 1])[0].k, first[0].k}
        if self.ool.get(x) == L + 1:  # the exit laid out elsewhere: written behind the loop, goes on from there
            arm = self.ool_arm[x]
            return ("rlloop", t, e, nodes, saved, x, [("block", y) for y in arm], h), e + 1, self.succ[arm[-1]][0]
        return ("rlloop", t, e, nodes, saved, x, [], h), e + 1, x

    def bottom_loop(self, t, e, hi):
        """A uniform loop that leaves at its bottom e (e's branch goes round to t, falling
        through leaves), with the code that runs when it goes round, t, laid out on top (t falls into the header
        t + 1, the block in front jumps over t). One trip: t+1..e, then t if it goes round (once the entry's
        `s_mov_b64 vcc, exec; s_cbranch_execz` is known not taken)."""
        x = e + 1
        if e >= hi or t + 1 > e or self.goes(t) != [] or self.succ[t] != [t + 1] or self.preds[t] != [e]:
            return None
        if not self.is_cbranch(e) or self.target(e) != t or self.succ[e] != [x, t]:
            return None
        if any(not (p < t or p == t) for p in self.preds[t + 1]):
            return None
        for y in range(t + 2, e + 1):
            if y not in self.gone and any(not t + 1 <= p <= e for p in self.preds[y]):
                return None
        for y in range(t + 1, e):
            if y not in self.gone and any(not t <= s <= e for s in self.succ[y]):
                return None
        self.consumed.add(e)
        self.cond_blocks.add(e)
        nodes = self.seq(t + 1, e + 1, cont=t)
        return ("bloop", t, e, nodes, x), e + 1, x

    def rloop(self, t, e, hi, cont):
        """A loop LLVM laid out with its latch t on top: the block in front jumps over t into t + 1, t's branch
        leaves the loop (it falls through to t + 1 to go round). One trip: t+1..e, then t."""
        lane = self.lane_rloop(t, e, hi)
        if lane is not None:
            return lane
        bottom = self.bottom_loop(t, e, hi)
        if bottom is not None:
            return bottom
        x = self.target(t) if self.term(t) is not None and self.term(t).asm.startswith("s_cbranch") else None
        if e >= hi or x is None or t <= x <= e or self.succ[t] != [t + 1, x]:
            raise Unstructured(t, e + 1)
        for y in range(t + 2, e + 1):
            if any(not t <= p <= e for p in self.preds[y]):
                raise Unstructured(t, e + 1)
        if any(not t <= s <= e for y in range(t + 1, e + 1) for s in self.succ[y]):
            raise Unstructured(t, e + 1)  # leaves the loop from elsewhere too
        self.cond_blocks.add(t)
        nodes = self.seq(t + 1, e + 1, cont=t)
        return ("rloop", t, e, nodes, x), e + 1, x

    def _restore(self, saved):
        s = re.escape(saved)
        return re.compile(rf"^s_or_b64 exec, (exec, {s}|{s}, exec)$")

    def _writes(self, lo_block, hi_block, units):
        return any(x.defs & units for x in self.lines(lo_block, hi_block))

    def lines(self, lo_block, hi_block):
        """The lines of blocks lo_block..hi_block-1 written there (not those written elsewhere)."""
        return [
            x
            for y in range(lo_block, min(hi_block, self.n))
            if y not in self.gone
            for x in self.ins[self.blocks[y].lo : self.blocks[y].hi]
        ]

    def _chain_pred(self, at, b):
        """The block in front of `at` (an EXEC restore laid out in front of b, the top of a
        rotated per-lane loop) that falls into it and starts with an EXEC restore itself: the join of an if nested at
        the end of the arm that `at` closes. LLVM stacks such joins on top of the loop, innermost first."""
        c = at - 1 if at is not None else -1
        if not 0 <= c < b or c not in self.preds[at] or self.succ[c] != [at] or c in self.gone:
            return None
        first = real(self.ins, self.blocks[c])
        return c if first and restores_exec(first[0].asm) else None

    def lane_if(self, b, hi, cont):
        """s_and_saveexec_b64 S, M ending block b, [s_cbranch_execz J], the arm, J starting with the restore of S:
        J inside the sequence, at its end (hi), or the block it goes on to (cont)."""
        body = real(self.ins, self.blocks[b])
        m = re.match(r"^s_and_saveexec_b64 (\S+), (\S+)$", body[-1].asm) if body else None
        if m is None or b in self.consumed or self.succ[b] != [b + 1] or b + 1 >= self.n:
            return None
        saved, mask = m.groups()
        arm0, skip = b + 1, None
        nxt = real(self.ins, self.blocks[b + 1])
        xor = None
        mx = re.match(rf"^s_xor_b64 (\S+), exec, {re.escape(saved)}$", nxt[0].asm) if len(nxt) == 2 else None
        if mx and self.only(b + 1)[1:] == ["s_cbranch_execz"]:
            # SI_IF made ready for an else that is empty: S2 = exec ^ S keeps the other lanes, and the
            # restore ORs them back (S2 may be another register)
            xor, nxt, saved = nxt[0], nxt[1:], mx.group(1)
        if len(nxt) == 1 and nxt[0].asm.startswith("s_cbranch_execz"):
            arm0, skip = b + 2, b + 1
        elif xor is not None:
            return None
        restore = self._restore(saved)

        def restores(j):
            first = real(self.ins, self.blocks[j]) if j < self.n else []
            return bool(first) and bool(restore.match(first[0].asm))

        # end: where the if ends in the listing; at: the block whose first line restores EXEC (None: no restore)
        end = next((j for j in range(arm0, hi) if j not in self.gone and restores(j)), None)
        at = end
        if end is None and restores(cont):
            end, at = hi, cont
        out = self.target(skip) if skip is not None else None
        if out is not None and out != at and out <= hi and self.only(out) == ["s_endpgm"]:
            end = at = None  # the skip goes to the end: a restore of S in between is an inner if's
        if (
            end is None
            and out is not None
            and out <= hi
            and [x.asm for x in real(self.ins, self.blocks[out])] == ["s_endpgm"]
        ):
            end = out  # no restore: the arm runs on to the end of the kernel, EXEC is not needed again
        elif end is None or (skip is not None and out != at):
            return None
        if at is not None and self._writes(arm0, end, units_of(saved)):
            return None  # the saved mask is overwritten before the restore reads it (no restore: free to reuse)
        shared, inside = False, at is None or at == end < hi
        chain = None if inside else self._chain_pred(at, b)
        # with no restore, the arm runs to the end; other ways into that s_endpgm
        # block (an earlier uniform exit) do not matter
        to_end = (
            at is None and [x.asm for x in real(self.ins, self.blocks[end])] == ["s_endpgm"] if end < self.n else False
        )
        if not to_end and any(not b <= p < end and p != chain for p in self.preds[end if inside else at]):
            if inside or at in self.no_share:
                return None
            shared = True  # the restore ends other ways in as well: taken if they are all such ifs (build)
        if skip is not None and any(p != b for p in self.preds[skip]):
            return None
        if chain is not None:  # the arm ends in the join of an if nested in it, laid out on top
            arm = self.lane_seq(arm0, end, cont=chain) + [("block", chain)]
        else:
            arm = self.lane_seq(arm0, end, cont=end if at is None else at)
        lines = self.lines(arm0, end)
        if any(writes_exec(x.asm) and x.k not in self.absorbed for x in lines):
            raise Unstructured(b, end)  # the arm writes EXEC another way: EXEC as data
        self.absorbed.add(body[-1].k)
        if at is not None:
            self.absorbed.add(real(self.ins, self.blocks[at])[0].k)
        if shared:
            self.claims.setdefault(at, set()).update(p for p in self.preds[at] if b <= p < end)
        if skip is not None:
            self.absorbed.add(nxt[0].k)
            self.skip.add(skip)
        if xor is not None:
            self.absorbed.add(xor.k)
        goes = end if at is None else at
        return ("lif", b, arm, mask, saved, goes), end, goes

    def lane_ifelse(self, b, hi, cont):
        """The compiler's per-lane if / else (SILowerControlFlow SI_IF + SI_ELSE):
        b: ... s_and_saveexec_b64 S, M | b+1: s_xor_b64 S, exec, S; s_cbranch_execz f | the then arm b+2..f-1 |
        f: s_or_saveexec_b64 S, S | f+1: [copies] s_xor_b64 exec, exec, S        (older form, D = S)
        f: s_andn2_saveexec_b64 D, S                                               (newer form)
        | [s_cbranch_execz j] | the else arm | j: s_or_b64 exec, exec, D ... (j inside the sequence or `cont`).
        The copies in f+1 (LLVM's phi copies for the then arm, run with the lanes of both arms) are written at the
        end of the then arm: they write vector registers only, each of which the else arm writes again."""
        body = real(self.ins, self.blocks[b])
        m = re.match(r"^s_and_saveexec_b64 (\S+), (\S+)$", body[-1].asm) if body else None
        if m is None or b in self.consumed or self.succ[b] != [b + 1] or b + 3 >= self.n:
            return None
        old, mask = m.groups()
        nxt = real(self.ins, self.blocks[b + 1])
        # (the other lanes may go to another register: `s_xor_b64 S2, exec, S`)
        mx = re.match(rf"^s_xor_b64 (\S+), exec, {re.escape(old)}$", nxt[0].asm) if nxt else None
        if mx is None or self.only(b + 1)[1:] != ["s_cbranch_execz"]:
            return None
        saved = mx.group(1)
        f = self.target(b + 1)
        if not b + 2 < f < hi:
            return None
        fl = [x.asm for x in real(self.ins, self.blocks[f])]
        copies = []
        if fl == [f"s_or_saveexec_b64 {saved}, {saved}"]:
            g = real(self.ins, self.blocks[f + 1])
            if not g or g[-1].asm != f"s_xor_b64 exec, exec, {saved}" or self.preds[f + 1] != [f]:
                return None
            d, flow, e0, copies = saved, [f, f + 1], f + 2, g[:-1]
            absorbed = [real(self.ins, self.blocks[f])[0].k, g[-1].k]
        else:
            m2 = re.match(rf"^s_andn2_saveexec_b64 (\S+), {re.escape(saved)}$", fl[0]) if len(fl) == 1 else None
            if m2 is None:
                return None
            d, flow, e0 = m2.group(1), [f], f + 1
            absorbed = [real(self.ins, self.blocks[f])[0].k]
        skip2 = None
        if self.only(e0) == ["s_cbranch_execz"] and self.preds[e0] == [flow[-1]]:
            skip2, e0 = e0, e0 + 1
        restore = self._restore(d)

        def restores(j):
            first = real(self.ins, self.blocks[j]) if j < self.n else []
            return bool(first) and bool(restore.match(first[0].asm))

        end = next((j for j in range(e0, hi) if j not in self.gone and restores(j)), None)
        at = end
        if end is None and restores(cont):
            end, at = hi, cont
        if end is None or skip2 is not None and self.target(skip2) != at:
            return None
        if self.preds[b + 2] != [b + 1] or any(not b + 1 <= p < f for p in self.preds[f]):
            return None
        if e0 < end and any(p != (skip2 if skip2 is not None else flow[-1]) for p in self.preds[e0]):
            return None
        inside = at == end < hi
        chain = None if inside else self._chain_pred(at, b)
        if any(not b <= p < end and p != chain for p in self.preds[at]):
            return None  # (a shared restore is not handled)
        if self._writes(b + 2, f, units_of(saved)) or self._writes(e0, end, units_of(d)):
            return None
        # the copies: vector registers only, each written again by the else arm
        lines_else = self.lines(e0, end)
        again = {w for x in lines_else for w in x.defs}
        if any(not x.defs <= again or any(w[0] != "v" for w in x.defs) for x in copies):
            return None
        then = [("block", b + 1)] + self.lane_seq(b + 2, f, cont=f) + [("block", y) for y in flow]
        els = [("block", skip2)] if skip2 is not None else []
        if chain is not None:  # the else arm ends in the join of an if nested in it, laid out on top of a loop
            els += self.lane_seq(e0, end, cont=chain) + [("block", chain)]
        else:
            els += self.lane_seq(e0, end, cont=end if inside else at)
        arms = self.lines(b + 2, f) + lines_else
        self.absorbed |= {body[-1].k, nxt[0].k, nxt[1].k} | set(absorbed)
        if skip2 is not None:
            self.absorbed.add(real(self.ins, self.blocks[skip2])[0].k)
            self.consumed.add(skip2)
        self.consumed |= {b + 1} | set(flow)
        self.absorbed.add(real(self.ins, self.blocks[at])[0].k)
        if any(writes_exec(x.asm) and x.k not in self.absorbed for x in arms):
            raise Unstructured(b, end)  # an arm writes EXEC another way: EXEC as data
        return ("lie", b, then, els, mask, old, at), end, at

    def lane_loop(self, h, end, hi=None):
        """The compiler's per-lane loop: ... s_andn2_b64 exec, exec, S | s_cbranch_execnz h | s_or_b64 exec, exec, S.
        Without the restore of S when the loop ends a per-lane arm (ext = hi) whose own restore
        follows: that restore gives EXEC back (LLVM drops the loop's)."""
        last, ext = real(self.ins, self.blocks[end]), end + 1
        if end - 1 < h or ext >= self.n or len(last) != 1 or not last[0].asm.startswith("s_cbranch_execnz"):
            return None
        prev = real(self.ins, self.blocks[end - 1])
        m = re.match(r"^s_andn2_b64 exec, exec, (\S+)$", prev[-1].asm) if prev else None
        first = real(self.ins, self.blocks[ext])
        if m is None or not first:
            return None
        own = bool(self._restore(m.group(1)).match(first[0].asm))
        if not own and not (ext == hi and (restores_exec(first[0].asm) or [x.asm for x in first] == ["s_endpgm"])):
            return None
        if own and any(not h <= p <= end for p in self.preds[ext]):
            return None
        self.consumed.add(end)
        nodes = self.lane_seq(h, end + 1, header=h)
        self.absorbed |= {prev[-1].k, last[0].k} | ({first[0].k} if own else set())
        return ("lloop", h, end, nodes, m.group(1)), ext

    def loop(self, h, end, hi, cont=None):
        """A loop h..end (end goes back to h). It leaves to end + 1, or (the last thing of its sequence, ending at
        hi) to `cont`, where the sequence goes on: the node then ends with that block (the else arm of a "jif")."""
        if end >= hi:
            raise Unstructured(h, end + 1)
        ext = end + 1
        for x in range(h + 1, end + 1):
            if any(not h <= p <= end for p in self.preds[x]):
                raise Unstructured(h, ext)
        backs = sorted(j for j in self.preds[h] if h <= j <= end)

        def out_(x, s):  # an out-of-line arm of a block of the loop is inside it
            return not h <= s <= end and self.ool.get(s) != x

        exits = sorted({x for x in range(h, end + 1) for s in self.succ[x] if out_(x, s)})
        targets = sorted({s for x in exits for s in self.succ[x] if out_(x, s)})
        if backs != [end] or not exits:
            raise Unstructured(h, ext)
        if targets == [cont] and ext == hi and cont not in (ext, None) and not h <= cont <= end:
            return ("loop", h, end, self.segments(h, end, exits), cont), ext
        if targets != [ext]:
            return self.xloop(h, end, hi, exits, targets)
        lane = self.lane_loop(h, end, hi)
        if lane is not None:
            return lane
        segments = self.segments(h, end, exits)
        return ("loop", h, end, segments), ext

    def xloop(self, h, end, hi, exits, targets):
        """A loop that leaves to several blocks: each exit target t starts the code that runs after the loop when
        it leaves there (the blocks up to the next target), and all of them go on at one join j (the s_branch
        that ends the first, or the end of the function). The exit taken is carried in `_state`."""
        ext = end + 1
        if targets[0] != ext or any(not h <= p <= end for t in targets for p in self.preds[t]):
            raise Unstructured(h, ext)
        lt = self.term(targets[1] - 1)
        if lt is not None and lt.asm.startswith("s_branch"):
            j = self.succ[targets[1] - 1][0]
        elif lt is not None and lt.asm == "s_endpgm":
            j = self.n
        else:
            raise Unstructured(h, ext)
        if not targets[-1] < j <= hi:
            raise Unstructured(h, ext)
        segments = self.segments(h, end, exits)
        bounds = targets + [j]
        tails = [(self.seq(bounds[i], bounds[i + 1], cont=j), bounds[i]) for i in range(len(targets))]
        return ("xloop", h, end, segments, tails, j), j

    def segments(self, h, end, exits):
        """The body of loop h..end cut behind each exit test: [(nodes, x, how)] (see the class docstring)."""
        ext = end + 1
        tl = self.term(end)
        if tl is None:
            raise Unstructured(h, ext)
        latch = tl.asm.split()[0]
        if latch == "s_branch":
            how_end = None
        elif latch.startswith("s_cbranch") and self.target(end) == h:
            how_end = "back"
        else:
            raise Unstructured(h, ext)
        cuts = [x for x in exits if x != end]
        for x in cuts:
            tx = self.term(x)
            if tx is None or not tx.asm.startswith("s_cbranch") or h <= self.target(x) <= end:
                raise Unstructured(h, ext)
        self.consumed |= set(cuts) | {end}
        # only the latch's flag may stay a region result: an exit test's flag is carried through an if (a phi), and
        # so is the latch's behind an exit test (its segment runs under the if of that test)
        self.cond_blocks |= {end} if how_end and not cuts else set()
        bounds = [h] + [x + 1 for x in cuts] + [end + 1]
        segments = []
        for i in range(len(bounds) - 1):
            x = bounds[i + 1] - 1
            nodes = self.seq(bounds[i], bounds[i + 1], header=h if i == 0 else None)
            segments.append((nodes, x, "exit" if x != end else how_end))
        return segments


def _dominators(succ, n):
    """Block -> the blocks every path from block 0 to it runs through (itself among them). A block no path from
    block 0 reaches (code behind an s_branch, a join that is written once elsewhere) is on no path: itself alone,
    and it is no way into the blocks behind it."""
    seen = _reach(succ, n, [0])
    preds = {b: [p for p in seen if b in succ[p]] for b in range(n)}
    dom = {b: set(seen) if b in seen else {b} for b in range(n)}
    dom[0] = {0}
    changed = True
    while changed:
        changed = False
        for b in sorted(seen - {0}):
            new = {b} | set.intersection(*[dom[p] for p in preds[b]])
            if new != dom[b]:
                dom[b], changed = new, True
    return dom


def _reach(succ, n, starts, without=None):
    """The blocks a path from one of the blocks `starts` runs through (those among them), `without` left out of
    every path."""
    seen, todo = set(), [b for b in starts if b < n and b != without]
    while todo:
        b = todo.pop()
        if b not in seen:
            seen.add(b)
            todo += [s for s in succ[b] if s < n and s != without]
    return seen


def _covered(nodes):
    """The blocks a list of nodes holds."""
    out = set()
    for nd in nodes:
        kind = nd[0]
        if kind == "block":
            out.add(nd[1])
        elif kind == "uif":
            out |= {nd[1]} | _covered(nd[2]) | _covered(nd[3] or [])
        elif kind == "lif":
            out |= {nd[1]} | _covered(nd[2])
        elif kind == "tif":
            out |= {nd[1]} | _covered(nd[2]) | _covered(nd[3] or []) | _covered(nd[5])
        elif kind == "xloop":
            out |= set(range(nd[1], nd[2] + 1)).union(*(_covered(nodes) for nodes, _t in nd[4]))
        elif kind == "dispatch":
            out |= set(range(nd[1], nd[2]))
        elif kind == "eloop":
            out |= {nd[1]} | _covered(nd[2]) | _covered(nd[3])
        elif kind == "jif":
            out |= {nd[1], nd[4]} | _covered(nd[2]) | _covered(nd[3])
        elif kind == "first":
            out |= _covered(nd[3])
        elif kind == "oif":
            out |= {nd[1]} | _covered(nd[2])
        elif kind == "lie":
            out |= {nd[1]} | _covered(nd[2]) | _covered(nd[3])
        elif kind == "nif":
            out |= {nd[1]} | _covered(nd[3])
        else:  # loop, lloop, rloop: h..end
            out |= set(range(nd[1], nd[2] + 1))
    return out


def lane_blocks(tree):
    """The blocks that run with only some of the lanes of the code around them: the arm of a per-lane if, the
    body of a per-lane loop (a vector register written there keeps the value of the other lanes)."""
    out = set()

    def walk(nodes):
        nonlocal out
        for nd in nodes:
            if nd[0] == "lif":
                out |= _covered(nd[2])
            elif nd[0] == "lie":
                out |= _covered(nd[2]) | _covered(nd[3])
            elif nd[0] == "nif":
                out |= _covered(nd[3])
            elif nd[0] in ("lloop", "rlloop"):
                out |= set(range(nd[1], nd[2] + 1))
            for part in nd[2:]:
                if isinstance(part, list):
                    for sub in part:
                        walk([sub] if isinstance(sub[0], str) else sub[0])

    walk(tree)
    return out


def lane_joins(tree, succ):
    """{join: blocks of the per-lane arms that end there}: the arms of a per-lane if (lif,
    lie, nif) and the body of a per-lane loop (its exit). A value an arm writes and the join reads is per lane
    behind the join in FlyDSL (the if is on a per-lane condition), where the original has one scalar value."""
    out = {}

    def add(j, arm):
        out.setdefault(j, set()).update(arm)

    def walk(nodes):
        for nd in nodes:
            kind = nd[0]
            if kind == "lif":
                add(nd[5], _covered(nd[2]))
            elif kind == "lie":
                add(nd[6], _covered(nd[2]) | _covered(nd[3]))
            elif kind == "nif":
                add(next(s for s in succ[nd[1] + 1] if s != nd[1] + 2), _covered(nd[3]))
            elif kind == "lloop":
                add(nd[2] + 1, set(range(nd[1], nd[2] + 1)))
            elif kind == "rlloop":
                add(nd[5], set(range(nd[1], nd[2] + 1)))
            for part in nd[2:]:
                if isinstance(part, list) and part and isinstance(part[0], tuple):
                    if isinstance(part[0][0], str):
                        walk(part)
                    else:  # loop segments [(nodes, x, how)], xloop tails [(nodes, target)]
                        for sub in part:
                            walk(sub[0])

    walk(tree)
    return out


def join_heads(tree, succ):
    """{join: the blocks of a per-lane if (lif, lie, nif) that end there: its head and arms}. A lane
    mask FlyDSL computes in front of the if (or in an arm) and reads behind it, carried through the join as words,
    is a ballot placed in its listing pair while LLVM keeps the mask itself in a pair of its own choice: on a
    placed one (the eq compare in s[0:1] when the join places the ne compare there). Not a uniform
    if: its arms can hold a loop, and a mask carried as one through a loop is a lane-mask phi that LLVM merges
    with EXEC in the loop (s[16:17] through two blocks)."""
    out = {}

    def walk(nodes):
        for nd in nodes:
            kind = nd[0]
            if kind == "lif":
                out.setdefault(nd[5], set()).update({nd[1]} | _covered(nd[2]))
            elif kind == "lie":
                out.setdefault(nd[6], set()).update({nd[1]} | _covered(nd[2]) | _covered(nd[3]))
            elif kind == "nif":
                j = next(s for s in succ[nd[1] + 1] if s != nd[1] + 2)
                out.setdefault(j, set()).update({nd[1]} | _covered(nd[3]))
            for part in nd[2:]:
                if isinstance(part, list) and part and isinstance(part[0], tuple):
                    if isinstance(part[0][0], str):
                        walk(part)
                    else:
                        for sub in part:
                            walk(sub[0])

    walk(tree)
    return out


# --------------------------------------------------------------------------------------------------
# 3. EXEC as data
# --------------------------------------------------------------------------------------------------


_HALF = 0xFFFFFFFF
_ALL = (_HALF, _HALF)  # EXEC is all lanes of the FlyDSL `if` the code is in ("clean")


def _const(tok):
    try:
        return int(tok, 0)
    except ValueError:
        return None


def exec_state(ins, blocks, st):
    """{block}: blocks whose lifted lines run with an EXEC that no FlyDSL form sets (behind an EXEC write that is
    not absorbed into a per-lane if or loop): their regions run under `if env["exec"]:`. EXEC is followed as its
    two halves, each a known constant (relative to the FlyDSL `if` the code is in: all ones is all of its lanes)
    or unknown; clean means both are all ones. Saved copies of a clean EXEC (`s_mov_b64 S, exec`, a save-exec's
    S) restore it.

    Sets st.exec_const {line: (value, note)} for a constant write of one half that leaves both known: the glue
    writes the 64-bit value (`G.mop(env, "mov", "exec", value)`). value None: the next line writes the other half,
    and one 64-bit write stands for both."""
    n = len(blocks)
    out = [None] * n
    masked = set()
    changed = True
    while changed:
        changed = False
        st.exec_const = {}
        for b in blocks:
            ins_ = [out[p] for p in st.preds[b.id] if p < n and out[p] is not None]
            if b.id == 0:
                ins_.append((_ALL, frozenset()))
            if not ins_:
                continue
            half = tuple(h[0] if len(set(h)) == 1 else None for h in zip(*[v for v, _ in ins_]))
            clean = set(frozenset.intersection(*[c for _, c in ins_]))
            seen_lifted, pending = False, None
            for x in real(ins, b):
                text = x.asm
                if x.k in st.absorbed:
                    continue
                if writes_exec(text):
                    mnemonic, ops, _ = A.split_asm(text)
                    src = [o for o in ops[1:] if o != "exec"]
                    c = _const(ops[1]) if len(ops) == 2 else None
                    if mnemonic == "s_mov_b64" and ops[0] == "exec":
                        if c is not None:
                            half = (c & _HALF, c >> 32 & _HALF)
                        else:
                            half = _ALL if frozenset(units_of(ops[1])) in clean else (None, None)
                    elif mnemonic == "s_mov_b32" and ops[0] in ("exec_lo", "exec_hi"):
                        v = None if c is None else c & _HALF
                        half = (v, half[1]) if ops[0] == "exec_lo" else (half[0], v)
                        pair = pending is not None and pending[2] != ops[0] and None not in half
                        if pair:
                            st.exec_const[pending[0]] = (None, "")
                        if None not in half:
                            st.exec_const[x.k] = (half[1] << 32 | half[0], f"{pending[1]}; {text}" if pair else text)
                        pending = None if pair else (x.k, text, ops[0])
                        continue
                    elif mnemonic == "s_or_b64" and ops[0] == "exec" and "exec" in ops[1:]:
                        restored = src and frozenset(units_of(src[0])) in clean
                        half = _ALL if restored or half == _ALL else (None, None)
                    else:
                        if "saveexec" in mnemonic and half == _ALL:
                            clean.add(frozenset(units_of(ops[0])))
                        half = (None, None)
                    pending = None
                    continue
                pending = None
                if re.match(r"^s_mov_b64 (\S+), exec$", text) and half == _ALL:
                    clean = {c for c in clean if not c & x.defs} | {frozenset(units_of(A.split_asm(text)[1][0]))}
                    continue
                clean = {c for c in clean if not c & x.defs}
                if not x.control and not seen_lifted:
                    seen_lifted = True
                    if half != _ALL:
                        masked.add(b.id)
            new = (half, frozenset(clean))
            if out[b.id] != new:
                out[b.id], changed = new, True
    return masked


# --------------------------------------------------------------------------------------------------
# Emission
# --------------------------------------------------------------------------------------------------


class Emitter:
    """The kernel body from the tree: one line per region and per control line, the FlyDSL forms around them."""

    def __init__(self, ins, blocks, st, items, layout, masked, part_live):
        self.ins, self.blocks, self.st, self.items = ins, blocks, st, items
        self.layout, self.masked, self.part_live = layout, masked, part_live
        self.L, self.live_sets, self.extra, self.hands, self.todo, self.rewrites = [], {}, {}, 0, 0, 0
        self.n = len(blocks)
        self.first_trip = {}  # loop head -> the block a first trip may start at (eloop): `_skip` carried
        self.kills = []  # (kind, block, layout key, words): where this pass makes words dead (exit, latch, goto)
        self.drop = {}  # exit test (its block) -> the words write() leaves out of its kill
        self.heads = {}  # layout key of a loop -> its head (trips)

    def write(self, tree):
        """The kernel body. A dead word is a pinned undef, one pure call, so two dead values of one word are one
        value to LLVM when the first dominates the second; with a write of the word between the two, that value is
        live beside the one placed in the register there ("overlap": the AGPRs of a loop unrolled several
        times, two exit tests of one trip; two loops one behind the other). The body is written again
        with the earlier of two such exit tests carrying the word as it is (see twins)."""
        while True:
            self.nodes(tree, 1)
            twins = self.twins()
            if not twins:
                return
            for x, words in twins.items():
                self.drop.setdefault(x, set()).update(words)
            self.L, self.live_sets, self.extra, self.hands, self.todo, self.rewrites = [], {}, {}, 0, 0, 0
            self.first_trip, self.kills = {}, []

    def twins(self):
        """Exit test -> the words dead behind it that a later exit test it dominates makes dead again, where the
        one dead value, live from this test to the later one, is live beside another value of the word: on some
        way from this test to the later one a line writes the word (a way with no write of it does not matter), or
        this test's layout carries the word in a wider register (the dead value is copied into that register for
        the way out here, and goes on beside the copy; seen with a register pair and no write between). The
        earlier test then carries the word as it is, and that value must not go round the latch of its loop. It
        does not when the later test is in the same trip (every way to the latch runs through it, and its dead
        value is what the latch gets), when the word is live at this loop's head (the rest of the trip writes it
        on every way to the latch), or when the latch makes the word dead itself (a word carried for the way in
        past the head only). The latch's dead words do not count as a later dead value: a word that is dead behind
        a block's test, written, and dead at the latch, compiles (LLVM makes the dead value again at the
        latch)."""
        succ, n = self.st.succ, self.n
        dom = _dominators(succ, n)
        preds = {b: [p for p in range(n) if b in succ[p]] for b in range(n)}
        writes = [{f"{f}{k}" for z in self.ins[b.lo : b.hi] for f, k in z.defs} for b in self.blocks]
        latch = {key: set(words) for kind, _x, key, words in self.kills if kind == "latch"}
        out = {}
        sites = [(x, key, set(words)) for kind, x, key, words in self.kills if kind == "exit"]
        for x, key, words in sites:
            behind = _reach(succ, n, succ[x], x)  # what runs behind x's test before x runs again
            wide = {w for r in self.extra[key] for ws in [_words(r)] if len(ws) > 1 for w in ws}
            for y, key2, words2 in sites:
                if x == y or x not in dom[y] or y not in behind:
                    continue
                between = behind & _reach(preds, n, [y], x)  # the blocks on a way from x's test to y's
                both = words & words2 & (wide | set().union(*[writes[b] for b in between]))
                if key2 != key:
                    head = {f"{f}{k}" for f, k in self.blocks[self.heads[key]].live_in}
                    both &= head | latch.get(key, set())
                if both:
                    out.setdefault(x, set()).update(both)
        return out

    def line(self, depth, text):
        self.L.append("    " * depth + text)

    def name(self, b):
        return self.blocks[b].name if b < self.n else "END"

    def live(self, b):
        self.live_sets[b] = self._marked(self.layout.get(b, ["exec"]), [b])
        return f"LIVE[{b}]"

    def _marked(self, layout, blocks):
        """A register pair that a per-lane arm ending at one of these blocks writes as a lane
        mask is carried as one (fx.Boolean, "s[2:3]:mask"): as words it would be per lane behind the join."""
        masks = set().union(*[getattr(self.st, "join_masks", {}).get(b, set()) for b in blocks])
        out = []
        for r in layout:
            pair = next((m for m in masks if r == m or r in _words(m)), None)
            if pair is None:
                out.append(r)
            elif r == pair or r == _words(pair)[0]:  # the pair, or its first word (the pair in its place)
                out.append(pair + ":mask")
        return out

    def union(self, key, blocks, extra=()):
        lay = []
        for b in blocks:
            for r in self.layout.get(b, ["exec"]):
                if r not in lay:
                    lay.append(r)
        self.extra[key] = self._marked(_disjoint(lay), blocks) + list(extra)
        return key

    def nodes(self, nodes, depth):
        for nd in nodes:
            getattr(self, "n_" + nd[0])(nd, depth)

    def body(self, b, depth):
        """Block b without its terminator: its regions and control lines in listing order."""
        if not self.items[b]:
            self.line(depth, f"# {self.name(b)}: nothing to run")
        for kind, what in self.items[b]:
            if kind == "region":
                if b in self.masked:
                    self.masked_region(what, depth)
                else:
                    self.line(depth, f"env = G.run(env, {what}_region)")
            elif kind == "hand":
                self.hands += 1
                self.line(depth, f'env = G.hand(env, "{what}")  # TODO')
            elif kind == "glue":
                self.line(depth, what)
            elif kind == "skip_if":
                self.skip_region(what, depth, b in self.masked)
            else:
                x = what
                if x.k in self.st.absorbed:
                    self.line(depth, f"# {x.asm}   (the FlyDSL form around this block)")
                elif x.control == "branch":
                    continue
                elif x.k in self.st.exec_const:
                    v, note = self.st.exec_const[x.k]
                    if v is None:
                        self.line(depth, f"# {x.asm}   (one 64-bit EXEC write with the next line)")
                    else:
                        c = "-1" if v == (1 << 64) - 1 else f"0x{v:016X}"
                        self.line(depth, f'env = G.mop(env, "mov", "exec", {c})  # {note}')
                else:
                    # a mask its block uses up (the head of an if): one value, no phi of it to pay for
                    code = ctl_code(
                        x, opaque=not x.defs & self.blocks[b].live_out, again=x.k in getattr(self.st, "repeats", ())
                    )
                    rewrite = lifter_rewrite(x, b in self.masked) if code is None else None
                    if code is None and rewrite is None:
                        self.hands += 1
                        self.line(depth, f'env = G.hand(env, "{x.asm}")  # TODO: no FlyDSL form for this control line')
                    else:
                        if rewrite:  # (EXEC as data: the lifter's rewrite reads the mask of the FlyDSL form around)
                            self.rewrites += 1
                            for line in rewrite_lines(f"rewrite_{self.name(b)}_c{self.rewrites}", [(x.asm, rewrite)]):
                                self.line(depth, line)
                        else:
                            self.line(depth, f"{code}  # {x.asm}")
                        dst = _kept_value(x)
                        if dst and any(
                            not y.control and not y.pad and y.defs & x.uses
                            for y in self.ins[x.k + 1 : self.blocks[b].hi]
                        ):  # a use where it stands, or LLVM sinks it behind the overwrite
                            if dst in ("vcc", "scc"):
                                self.line(depth, f'G.keep(G.get(env, "{dst}"))  # a region behind writes what it reads')
                            else:  # and in its pair: LLVM's own pair for it may be one the region behind writes
                                self.line(depth, f'env = G.pin(env, "{dst}")  # a region behind writes what it reads')

    def masked_region(self, name, depth):
        key = f'PART["{name}"]'
        self.extra[key] = self.part_live[name]
        self.line(depth, f"full_{name} = env")
        self.line(depth, f"env = G.conform(env, {key})")
        self.line(depth, f'if full_{name}["exec"]:  # EXEC as the kernel computed it (no FlyDSL form took it)')
        self.line(depth + 1, f"env = G.run(G.merge(full_{name}, env), {name}_region)")
        self.line(depth + 1, f"env = G.conform(env, {key})")
        self.line(depth, f"env = G.unmask(full_{name}, env, {name}_region)")

    def skip_region(self, what, depth, masked):
        """A piece bracketed by s_setvskip sreg, bit / s_setvskip 0, 0: it runs only when that bit is clear."""
        name, sreg, bit = what
        key = f'PART["{name}"]'
        self.extra[key] = self.part_live[name]
        cond = f'G.bit_clear(full_{name}, "{sreg}", {bit!r})'
        self.line(depth, f"full_{name} = env")
        self.line(depth, f"env = G.conform(env, {key})")
        self.line(depth, f"if {cond}{' & full_' + name + '[' + chr(34) + 'exec' + chr(34) + ']' if masked else ''}:"
                  f"  # s_setvskip {sreg}, {bit}: vector lines skipped while the bit is set")  # fmt: skip
        self.line(depth + 1, f"env = G.run(G.merge(full_{name}, env), {name}_region)")
        self.line(depth + 1, f"env = G.conform(env, {key})")
        if masked:
            self.line(depth, f"env = G.unmask(full_{name}, env, {name}_region)")

    def taken(self, b):
        t = self.st.term(b)
        return f'G.taken(env, "{t.asm.split()[0][len("s_cbranch_"):]}")', t.asm

    def arms(self, depth, b, cond, then, els, join):
        """An if (/ else) on cond behind block b (or a name); both arms go on with the layout of block join (or
        the key of a table)."""
        full = f"full_{self.name(b) if isinstance(b, int) else b}"
        key = self.live(join) if isinstance(join, int) else join
        self.line(depth, f"{full} = env")
        self.line(depth, f"env = G.conform(env, {key})")
        self.line(depth, f"if {cond}:")
        self.line(depth + 1, f"env = G.merge({full}, env)")
        self.nodes(then, depth + 1)
        self.line(depth + 1, f"env = G.conform(env, {key})")
        if els is not None:
            self.line(depth, "else:")
            self.line(depth + 1, f"env = G.merge({full}, env)")
            self.nodes(els, depth + 1)
            self.line(depth + 1, f"env = G.conform(env, {key})")

    def n_block(self, nd, depth):
        self.body(nd[1], depth)
        if self.st.deciders.get(nd[1], False) is None:  # an arm that ends in s_branch to the tail
            self.line(depth, f'env["_go"] = fx.Boolean(False)  # {self.st.term(nd[1]).asm}: always runs the tail')
        elif nd[1] in self.st.deciders:  # the end of an arm of a "tif": whether it skips the tail
            cond, asm = self.taken(nd[1])
            run = self.st.deciders[nd[1]]
            self.line(depth, f'env["_go"] = {"~" + cond if run else cond}  # {asm}: {"taken" if run else "not taken"} '
                      "runs the tail")  # fmt: skip

    def n_line(self, nd, depth):
        self.line(depth, nd[1])

    def n_tif(self, nd, depth):
        _, b, then, els, t, tail, e = nd
        self.body(b, depth)
        cond, asm = self.taken(b)
        c, tn = f"c_{self.name(b)}", self.name(t)
        key = self.union(f'TAIL["{tn}"]', [t, e], ["_go"])
        self.line(depth, f"{c} = {cond}  # {asm}: taken {'runs the else arm' if els is not None else 'goes to ' + tn}")
        if els is None:  # (c itself is only the condition: a flag kept in a region is no value to carry)
            els = [("line", 'env["_go"] = fx.Boolean(False)  # taken: straight to the tail')]
        self.arms(depth, b, f"~{c}", then, els, key)
        self.line(depth, f'skip_{tn} = env["_go"]  # each way here decided whether {tn}..{self.name(e - 1)} is skipped')
        self.arms(depth, f"tail_{tn}", f"~skip_{tn}", tail, None, e)

    def n_uif(self, nd, depth):
        _, b, then, els, join = nd
        self.body(b, depth)
        cond, asm = self.taken(b)
        c = f"c_{self.name(b)}"
        self.line(depth, f"{c} = {cond}  # {asm}: taken {'skips the arm' if els is None else 'runs the else arm'}")
        self.arms(depth, b, f"~{c}", then, els, join)

    def n_lie(self, nd, depth):
        """A per-lane if / else."""
        _, b, then, els, mask, saved, join = nd
        self.body(b, depth)
        if units_of(saved) & self.blocks[b].live_out:
            self.line(depth, f'env = G.mop(env, "mov", "{saved}", "exec")  # the EXEC the save-exec keeps')
        c = f"c_{self.name(b)}"
        self.line(
            depth, f'{c} = G.mask(env, "{mask}")  # s_and_saveexec_b64 {saved}, {mask}: the lanes of the then arm'
        )
        self.arms(depth, b, c, then, els, join)

    def n_bloop(self, nd, depth):
        """A loop leaving at its bottom e, with t (laid out on top) run when it goes round."""
        _, t, e, nodes, x = nd
        name = self.name(t)
        key = self.union(f'LOOP["{name}"]', [t, t + 1, x], ["_go"])
        self.line(depth, f"def trip_{name}(env):")
        self.line(depth + 1, f'"""One trip of the loop {self.name(t + 1)}..{self.name(e)}; env["_go"]: go round again')
        self.line(depth + 1, f'(then {name} runs, the loop body of the while: LLVM put that block on top)."""')
        self.nodes(nodes, depth + 1)
        cond, asm = self.taken(e)
        # the branch is the loop's condition only: the SCC of a kept compare cannot be an ordinary value
        self.line(depth + 1, f'env["_go"] = {cond}  # {asm}: taken goes round')
        self.line(depth + 1, f"return G.conform(env, {key})")
        self.line(depth, f"env = G.conform(env, {key})")
        self.line(depth, f'while (env := trip_{name}(env))["_go"]:')
        self.nodes([("block", t)], depth + 1)
        self.line(depth + 1, f"env = G.conform(env, {key})")
        self.line(depth, f"env = G.conform(env, {self.live(x)})")

    def n_nif(self, nd, depth):
        """An if nested in a per-lane arm, ending where the arm ends (EXEC narrowed, not saved)."""
        _, b, mask, arm = nd
        self.body(b, depth)
        c = f"c_{self.name(b)}"
        self.line(depth, f'{c} = G.mask(env, "{mask}")  # s_and_b64 exec, exec, {mask}: the lanes of the arm')
        join = next(s for s in self.st.succ[b + 1] if s != b + 2)
        self.arms(depth, b, c, arm, None, join)

    def n_rlloop(self, nd, depth):
        """A per-lane loop with its latch t on top: one trip is t+2..e, then t."""
        _, t, e, nodes, saved, x, post, h = nd
        name = self.name(t)
        key = self.union(f'LOOP["{name}"]', [h, x], ["_go"])
        self.line(depth, f"def trip_{name}(env):")
        self.line(depth + 1, f'"""One trip of the per-lane loop {self.name(h)}..{self.name(e)}, {name} (LLVM put its')
        self.line(depth + 1, f'latch on top): a lane leaves when {saved} has it."""')
        self.nodes(nodes, depth + 1)
        self.line(
            depth + 1, f'env["_go"] = ~G.mask(env, "{saved}")  # s_andn2_b64 exec, exec, {saved}; s_cbranch_execz'
        )
        self.line(depth + 1, f"return G.conform(env, {key})")
        self.line(depth, f"env = G.conform(env, {key})")
        self.line(depth, f'while (env := trip_{name}(env))["_go"]:')
        self.line(depth + 1, "pass")
        self.line(depth, f"env = G.conform(env, {self.live(x)})")
        self.nodes(post, depth)

    def n_oif(self, nd, depth):
        """B's branch, when taken, runs t (laid out elsewhere, it branches back to b + 1)."""
        _, b, arm, join = nd
        self.body(b, depth)
        cond, asm = self.taken(b)
        c = f"c_{self.name(b)}"
        where = ", ".join(self.name(y) for _k, y in arm)
        self.line(depth, f"{c} = {cond}  # {asm}: taken runs {where} (laid out elsewhere, it branches back)")
        self.arms(depth, b, c, arm, None, join)

    def n_lif(self, nd, depth):
        _, b, arm, mask, saved, join = nd
        self.body(b, depth)
        if units_of(saved) & self.blocks[b].live_out:
            self.line(depth, f'env = G.mop(env, "mov", "{saved}", "exec")  # the EXEC the save-exec keeps')
        c = f"c_{self.name(b)}"
        self.line(depth, f'{c} = G.mask(env, "{mask}")  # s_and_saveexec_b64 {saved}, {mask}: the lanes of the arm')
        self.arms(depth, b, c, arm, None, join)

    def n_loop(self, nd, depth):
        _, h, end, segments = nd[:4]
        x = nd[4] if len(nd) > 4 else end + 1  # where it leaves to
        if self.top_tested(h, segments):
            self.guarded(h, end, segments, depth, x)
        else:
            self.trips(h, end, segments, [x], depth)
        self.line(depth, f"env = G.conform(env, {self.live(x)})")

    def n_jif(self, nd, depth):
        _, b, then, els, j, e = nd
        self.body(b, depth)
        cond, asm = self.taken(b)
        c = f"c_{self.name(b)}"
        self.line(depth, f"{c} = {cond}  # {asm}: taken runs the else arm; both arms go on at {self.name(j)}")
        self.arms(depth, b, f"~{c}", then, els, j)
        self.line(depth, f"# {self.name(j)}: the join, laid out between the arms (its branch goes over the else arm)")
        self.body(j, depth)

    def top_tested(self, h, segments):
        """The head of the loop only tests and leaves (no region), and its last block goes back by s_branch."""
        return (
            len(segments) == 2
            and segments[0][0] == [("block", h)]
            and segments[0][2] == "exit"
            and segments[1][2] is None
            and not any(kind == "region" for kind, _w in self.items[h])
        )

    def guarded(self, h, end, segments, depth, out=None):
        """A loop tested at the top: the test as a guard, then a do-while whose trip is the body and the test of
        the next trip. As one trip that tests first and runs the body under an if, LLVM moves the test of the next
        trip to the latch and computes it from the value in front of the body, which the body's region writes again
        in the same register ("overlap")."""
        name = self.name(h)
        key = self.union(f'LOOP["{name}"]', [h, end + 1 if out is None else out], ["_go"])
        (test, x, _how), (body, _x, _back) = segments
        cond, asm = self.taken(x)
        self.nodes(test, depth)
        self.line(depth, f'env["_go"] = ~{cond}  # {asm}: the guard')
        self.line(depth, f"full_{name} = env")
        self.line(depth, f"env = G.conform(env, {key})")
        self.line(depth, 'if env["_go"]:')
        d = depth + 1
        self.line(d, f"env = G.merge(full_{name}, env)")
        self.line(d, f"def trip_{name}(env):")
        self.line(d + 1, f'"""The body of the loop {name}..{self.name(end)}, then its test; env["_go"]: go round."""')
        self.nodes(body, d + 1)
        self.nodes(test, d + 1)
        self.line(d + 1, f'env["_go"] = ~{cond}  # {asm}')
        self.line(d + 1, f"return G.conform(env, {key})")
        self.line(d, f"env = G.conform(env, {key})")
        self.line(d, f'while (env := trip_{name}(env))["_go"]:')
        self.line(d + 1, "pass")
        self.line(d, f"env = G.conform(env, {key})")

    def n_xloop(self, nd, depth):
        _, h, end, segments, tails, j = nd
        name = self.name(h)
        self.trips(h, end, segments, [t for _nodes, t in tails], depth)
        self.line(depth, f'exit_{name} = env["_state"]  # where the loop left')
        self.n_exits(("exits", name, tails, j), depth)

    def n_exits(self, nd, depth):
        """The code after a loop exit, for the exit taken: one if / else per exit target but the last."""
        _, name, tails, j = nd
        nodes, t = tails[0]
        if len(tails) == 1:
            self.nodes(nodes, depth)
            return
        self.arms(depth, f"exit_{self.name(t)}", f"exit_{name} == {t}", nodes, [("exits", name, tails[1:], j)], j)

    def trips(self, h, end, segments, targets, depth):
        """The loop as a do-while on env["_go"]; with several exit targets, env["_state"]: the one taken."""
        name = self.name(h)
        multi = len(targets) > 1
        into = [self.first_trip[h]] if h in self.first_trip else []  # what the way past the head part carries in
        skip = ["_skip"] if into else []
        key = self.union(f'LOOP["{name}"]', [h] + into + targets, ["_go"] + skip + (["_state"] if multi else []))
        self.heads[key] = h
        back = []
        if into:  # what only the way past the head part reads is dead on the way back, where the head part runs
            _nodes, x, how = segments[-1]
            live = {f"{f}{n}" for b in [h] + [x + 1] * (how == "back") for f, n in self.blocks[b].live_in}
            back = [w for r in self.extra[key] for w in _words(r) if w not in live and re.match(r"^[vsa]\d+$", w)]
        self.line(depth, f"def trip_{name}(env):")
        self.line(depth + 1, f'"""One trip of the loop {name}..{self.name(end)}; env["_go"]: go round again."""')
        self.segment(segments, 0, depth + 1, key, multi, back)
        self.line(depth + 1, f"return G.conform(env, {key})")
        self.line(depth, f"env = G.conform(env, {key}" + (f", state={targets[0]})" if multi else ")"))
        self.line(depth, f'while (env := trip_{name}(env))["_go"]:')
        self.line(depth + 1, "pass")

    def segment(self, segments, i, depth, key, multi=False, back=()):
        nodes, x, how = segments[i]
        self.nodes(nodes, depth)
        if how is not None:
            cond, asm = self.taken(x)
            go = cond if how == "back" else f"~{cond}"
            self.line(depth, f'env["_go"] = {go}  # {asm}')
            if multi:
                t = x + 1 if how == "back" else self.st.target(x)
                self.line(depth, f'env["_state"] = fx.Int32({t})  # where the loop goes on when it leaves here')
        if back and i + 1 == len(segments):
            # the latch: a word the trip dropped would come back as undef, which LLVM folds into the value the trip
            # came in with; that one would then stay live through the trip, beside the value the trip placed there
            self.kills.append(("latch", x, key, list(back)))
            self.line(depth, f"env = G.conform(env, {key}, kill={back!r})")
        if i + 1 < len(segments):
            full = f"full_{self.name(x)}"
            # the words dead behind the exit test on both ways (the rest of the trip, the exit): carried as they
            # are, the value would stay live through the rest of the trip for the exit ("overlap"). Left out: a word
            # a later exit test makes dead again, where the two would be one dead value live beside another value of
            # the word (write, twins): it is carried as it is here
            drop = self.drop.get(x, ())
            dead = [w for w in self.dead_behind(key, x) if w not in drop]
            self.kills.append(("exit", x, key, dead))
            kill = f", kill={dead!r}" if dead else ""
            self.line(depth, f"{full} = env")
            self.line(depth, f"env = G.conform(env, {key}{kill})")
            self.line(depth, 'if env["_go"]:')
            self.line(depth + 1, f"env = G.merge({full}, env)")
            self.segment(segments, i + 1, depth + 1, key, multi, back)
            self.line(depth + 1, f"env = G.conform(env, {key})")

    def dead_behind(self, key, x):
        """The words of the layout `key` dead behind x's exit test on both ways (the rest of the trip, the exit)."""
        live = {f"{f}{n}" for b in (x + 1, self.st.target(x)) for f, n in self.blocks[b].live_in}
        return [w for r in self.extra[key] for w in _words(r) if w not in live and re.match(r"^[vsa]\d+$", w)]

    def n_lloop(self, nd, depth):
        _, h, end, nodes, saved = nd
        name = self.name(h)
        key = self.union(f'LOOP["{name}"]', [h, end + 1], ["_go"])
        self.line(depth, f"def trip_{name}(env):")
        self.line(
            depth + 1,
            f'"""One trip of the per-lane loop {name}..{self.name(end)}: a lane leaves when {saved} has it."""',
        )
        self.nodes(nodes, depth + 1)
        self.line(
            depth + 1, f'env["_go"] = ~G.mask(env, "{saved}")  # s_andn2_b64 exec, exec, {saved}; s_cbranch_execnz'
        )
        self.line(depth + 1, f"return G.conform(env, {key})")
        self.line(depth, f"env = G.conform(env, {key})")
        self.line(depth, f'while (env := trip_{name}(env))["_go"]:')
        self.line(depth + 1, "pass")
        self.line(depth, f"env = G.conform(env, {self.live(end + 1)})")

    def n_rloop(self, nd, depth):
        _, t, e, nodes, x = nd
        name = self.name(t)
        key = self.union(f'LOOP["{name}"]', [t + 1, x], ["_go"])
        self.line(depth, f"def trip_{name}(env):")
        self.line(depth + 1, f'"""One trip of the loop {self.name(t + 1)}..{self.name(e)}, {name}: LLVM put its latch')
        self.line(depth + 1, f'{name} on top (rotated), it runs last here; env["_go"]: go round again."""')
        self.nodes(nodes, depth + 1)
        self.line(depth + 1, f"# {name}")
        self.body(t, depth + 1)
        cond, asm = self.taken(t)
        self.line(depth + 1, f'env["_go"] = ~{cond}  # {asm}: taken leaves the loop')
        self.line(depth + 1, f"return G.conform(env, {key})")
        self.line(depth, f"env = G.conform(env, {key})")
        self.line(depth, f'while (env := trip_{name}(env))["_go"]:')
        self.line(depth + 1, "pass")
        self.line(depth, f"env = G.conform(env, {self.live(x)})")

    def n_eloop(self, nd, depth):
        _, b, then, loop, h, tgt = nd
        self.body(b, depth)
        cond, asm = self.taken(b)
        c, hn, last = f"c_{self.name(b)}", self.name(h), self.name(tgt - 1)
        self.line(depth, f"{c} = {cond}  # {asm}: taken goes into the loop at {self.name(tgt)}, past {hn}..{last}")
        if then:  # both ways in: what h reads, and what tgt reads on the way past the head part
            self.arms(depth, b, f"~{c}", then, None, self.union(f'LOOP["{hn}_in"]', [h, tgt]))
        self.line(depth, f'env["_skip"] = {c}  # the first trip skips {hn}..{last} when taken')
        self.first_trip[h] = tgt
        self.nodes(loop, depth)

    def n_first(self, nd, depth):
        _, h, tgt, nodes = nd
        hn = self.name(h)
        self.line(depth, f'skip_{hn} = env["_skip"]  # the first trip after a taken {hn} way in')
        self.arms(depth, f"head_{hn}", f"~skip_{hn}", nodes, None, tgt)
        self.line(depth, f'env["_skip"] = fx.Boolean(False)  # the trips behind it run {hn}..{self.name(tgt - 1)}')

    def n_dispatch(self, nd, depth):
        _, lo, hi = nd
        key = self.union(f'DISPATCH["{self.name(lo)}"]', list(range(lo, hi + 1)), ["_state"])
        why = self.st.why.get((lo, hi))
        self.line(depth, f"# {self.name(lo)}..{self.name(hi - 1)} in a dispatch loop: their control flow is no FlyDSL")
        self.line(
            depth, f"# form (it starts at {self.name(why[0]) if why else '?'}); one arm per block, `_state` the next"
        )
        first = lo
        if not any(lo <= p < hi for p in self.st.preds[lo]):
            # no block of the loop goes back to the first one: it runs once, in front of the loop (as an arm, with
            # the state known on entry, LLVM peels it out of the loop and the region check reports "moved")
            self.line(depth, f"# {self.name(lo)}")
            self.body(lo, depth)
            nxt, asm = self.next_state(lo, depth)
            self.line(depth, f"env = G.conform(env, {key}, state={nxt})" + (f"  # {asm}" if asm else ""))
            first = lo + 1
        else:
            self.line(depth, f"env = G.conform(env, {key}, state={lo})")
        self.line(depth, f'while env["_state"] != {hi}:')
        self.arm_tree(first, hi, depth + 1, key)
        self.line(depth, f"env = G.conform(env, {self.live(hi)})")

    def arm_tree(self, lo, hi, depth, key):
        """One arm per block, found by halving the state range: exactly one arm runs per trip, the nesting is
        log2 of the number of blocks deep (sequential `if state == k:` arms let LLVM thread one arm into the next,
        which keeps two values of one placed register live at once)."""
        if hi - lo == 1:
            self.line(depth, f"# {self.name(lo)}")
            self.body(lo, depth)
            nxt, asm = self.next_state(lo, depth)
            # the words this block overwrites that are dead behind it: carried on as they were, the value another
            # arm reads would stay live through this one, two values of one placed register at once ("overlap")
            succ = self.st.succ[lo] or [self.n]
            live = {w for b in succ for r in self.layout.get(b, []) for w in _words(r)}
            if self.n in succ:  # the arm ends the kernel: what the lift keeps live to the end of the kernel stays
                live |= {f"{f}{n}" for f, n in self.blocks[lo].live_out}
            lines = self.ins[self.blocks[lo].lo : self.blocks[lo].hi]
            dead = sorted({f"{f}{n}" for x in lines for f, n in x.defs if f in "vs" and f"{f}{n}" not in live})
            kill = f", kill={dead!r}" if dead else ""
            self.kills.append(("goto", lo, key, dead))
            self.line(depth, f"env = G.goto(env, {nxt}, {key}{kill})" + (f"  # {asm}" if asm else ""))
            return
        mid = (lo + hi) // 2
        self.line(depth, f'if env["_state"] < {mid}:')
        self.arm_tree(lo, mid, depth + 1, key)
        self.line(depth, "else:")
        self.arm_tree(mid, hi, depth + 1, key)

    def next_state(self, j, depth):
        """(the next state as Python source, the terminator)."""
        t = self.st.term(j)
        op = t.asm.split()[0] if t is not None else ""
        if t is None:
            return str(self.st.succ[j][0]), ""
        if op == "s_endpgm":
            return str(self.n), t.asm
        if op == "s_branch" or j in self.st.known:
            return str(self.st.succ[j][0]), t.asm + ("  (known outcome)" if j in self.st.known else "")
        if op.startswith("s_cbranch"):
            cond, _asm = self.taken(j)
            return f"G.pick({cond}, {self.st.target(j)}, {j + 1})", t.asm
        self.line(depth, f'env = G.hand(env, "{t.asm}")  # TODO: indirect control flow is not supported')
        return f'G.TODO("the block {t.asm} goes to")', t.asm


_BY_NAME = (
    "scc",
    "vcc",
    "exec",
    "m0",
    "_go",
    "_state",
    "_skip",
)  # layout keys that are values by name, not register words


def _words(r):
    """The 32-bit words of a register key ("v[2:5]" -> v2..v5); flags, EXEC and M0 as they are."""
    if r in _BY_NAME:
        return [r]
    return [f"{f}{n}" for f, n in A.parse_operand(r.removesuffix(":mask")).units()]


def _disjoint(layout):
    """The layout without ranges that share a register with one in front of them (they are read as words then)."""
    out, seen = [], set()
    for r in layout:
        if r in _BY_NAME:
            out.append(r)
            continue
        ws = set(A.parse_operand(r).units())
        if ws & seen:
            for f, n in sorted(ws - seen):
                out.append(f"{f}{n}")
            seen |= ws
            continue
        out.append(r)
        seen |= ws
    return out
