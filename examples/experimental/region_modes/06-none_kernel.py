# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""A whole kernel as one ``compiler="none"`` region: every instruction of the kernel is a line of the source.

Run: ``python3 examples/experimental/region_modes/06-none_kernel.py``

Look at:

- block 1: the compiler's assembly text of the kernel beside the source, line for line: 14 instructions with the
  written names, registers and branch targets, and the two labels where they are written (LLVM names them
  ``.LBB0_n``); ``.text`` of the code object holds the bytes the report counts for them and padding, nothing else;
- block 2, ``raw`` of the report: the registers the hardware loads at launch (the compile hint ``launch_ids``
  says which ids), no undefined read, no finding;
- block 3: the same kernel without its wait compiles with one finding, the wait the compiler would have added,
  and its code is the code of block 1 less one word: nothing was added;
- block 4: without the work-group id in ``launch_ids`` the kernel is refused at the instruction that reads it.

The report of such a region counts its instructions and lists none: the listing of block 1 is the compiler's
assembly text of the kernel (``FLYDSL_DEBUG_DUMP_ASM``, one more run of code generation), not the code object.
"""

import ast
import contextlib
import inspect
import io
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from unittest import mock

import torch

import flydsl
import flydsl.compiler as flyc
import flydsl.expr as fx

GROUPS, BLOCK, N = 4, 64, 256  # N = GROUPS * BLOCK; the shift by 6 in the kernel is written for 64 items per group
HINTS = {"launch_ids": {"workgroup": "x", "workitem": "x"}}  # the hardware loads s2 and v0 at launch


def make_launch(wait: bool = True):
    """``C[i] = i << n``. ``wait`` is a Python value when the kernel is traced: its line is in the kernel or not."""

    @flyc.kernel
    def shift_kernel(C: fx.Tensor, n: fx.Int32):
        # The arguments lay out the argument segment, and the code loads them from there: the base pointer of C
        # at offset 0 (its size at 8), n at 12. The argument pointer is in s[0:1] at launch.
        with fx.region("shift", mode="manual", compiler="none") as r:
            fx.rocdl.mir("S_LOAD_DWORDX2_IMM", "s[4:5]", "s[0:1]", 0, 0)
            fx.rocdl.mir("S_LOAD_DWORD_IMM", "s6", "s[0:1]", 12, 0)
            fx.rocdl.mir("V_LSHL_OR_B32_e64", "v1", "s2", 6, "v0")  # i = work-group id x * 64 + work-item id x
            fx.rocdl.mir("V_MOV_B32_e32", "v2", "v1")
            if wait:
                fx.rocdl.mir("S_WAITCNT", 0xC07F)  # s_waitcnt lgkmcnt(0), written as its encoded field
            fx.rocdl.mir("S_CMP_EQ_U32", "s6", 0)
            fx.rocdl.mir("S_CBRANCH_SCC1", "store")  # n == 0: nothing to shift
            r.label("again")
            fx.rocdl.mir("V_ADD_U32_e32", "v2", "v2", "v2")
            fx.rocdl.mir("S_SUB_U32", "s6", "s6", 1)
            fx.rocdl.mir("S_CMP_LG_U32", "s6", 0)
            fx.rocdl.mir("S_CBRANCH_SCC1", "again")
            r.label("store")
            fx.rocdl.mir("V_LSHLREV_B32_e32", "v1", 2, "v1")  # byte offset of C[i]
            fx.rocdl.mir("GLOBAL_STORE_DWORD_SADDR", "v1", "v2", "s[4:5]", 0, 0)
            fx.rocdl.mir("S_ENDPGM", 0)

    @flyc.jit
    def launch(C: fx.Tensor, n: fx.Int32, stream: fx.Stream = fx.Stream(None)):
        shift_kernel(C, n).launch(grid=(GROUPS, 1, 1), block=(BLOCK, 1, 1), stream=stream)

    return launch


def _text_words(blob: bytes) -> tuple:
    """The words of the section ``.text`` of an ELF64 code object."""
    (shoff,) = struct.unpack_from("<Q", blob, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 0x3A)
    headers = [struct.unpack_from("<IIQQQQ", blob, shoff + n * shentsize) for n in range(shnum)]
    names = headers[shstrndx][4]
    (text,) = [blob[h[4] : h[4] + h[5]] for h in headers if blob[names + h[0] :].startswith(b".text\0")]
    return struct.unpack(f"<{len(text) // 4}I", text)


def _compile(wait: bool = True):
    """Compile only: ``raw`` of the region report, the kernel's lines of assembly text, the words of its code."""
    c = torch.zeros(N, dtype=torch.int32)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):  # the dump prints its path
        with mock.patch.dict(os.environ, FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp):
            compiled = flyc.compile[HINTS](make_launch(wait), c, 5, compile_only=True)
        (isa,) = Path(tmp).glob("*/*_final_isa.s")
        body = isa.read_text().split(":\n", 1)[1].split(".Lfunc_end", 1)[0]  # from the kernel's symbol to its end
    (report,), (blob,) = compiled.region_reports().values(), compiled.binaries().values()
    words, count = _text_words(blob), report["raw"]["bytes"] // 4  # the report counts the bytes of the region
    assert len(set(words[count:])) == 1, "behind the bytes of the region, .text is not one padding word repeated"
    return report["raw"], [line.strip() for line in body.splitlines()], list(words[:count])


def _is_written(printed: str, statement: str, labels: dict) -> bool:
    """Whether a line of the assembly text is the source statement: the label, or the instruction whose name
    starts with the printed mnemonic, with the written registers and the printed labels of the written ones."""
    if statement.startswith("r.label("):
        return printed == labels[ast.literal_eval(statement[len("r.label") :])] + ":"
    name, *operands = ast.literal_eval(statement[len("fx.rocdl.mir") :])
    mnemonic, _, rest = printed.partition(" ")
    found = [operand for operand in rest.split(", ") if re.fullmatch(r"[sv](\d+|\[\d+:\d+\])|\.L\w+", operand)]
    return name.lower().startswith(mnemonic) and found == [labels.get(op, op) for op in operands if isinstance(op, str)]


def compile_demo() -> None:
    raw, asm, code = _compile()
    lines = [line.split("  #")[0].strip() for line in inspect.getsource(make_launch).splitlines()]
    source = [line for line in lines if line.startswith(("fx.rocdl.mir(", "r.label("))]
    written = [line for line in source if line.startswith("fx.rocdl.mir(")]
    assert len(asm) == len(source), f"{len(asm)} lines of assembly text for {len(source)} lines of the source"
    labels = {ast.literal_eval(s[len("r.label") :]): p.rstrip(":") for p, s in zip(asm, source) if s.startswith("r.l")}
    print('== 1. the kernel: the assembly text of the compiler | the source line; region "shift"')
    for printed, statement in zip(asm, source):
        print(f"  {printed:36}| {statement}")
        assert _is_written(printed, statement, labels), f"{printed!r} is not {statement!r}"
    print(f"  {raw['instructions']} instructions, {raw['bytes']} bytes: .text is these {len(code)} words and padding")
    assert raw["instructions"] == len(written) == 14, f"{raw['instructions']} instructions for {len(written)} lines"

    print('== 2. "raw" of the report: what LLVM read of the kernel')
    print(f"  launch registers: {' '.join(raw['launch_registers'])}: the argument pointer in s[0:1]; with launch_ids")
    print("  the work-group id x in s2 and the work-item id x in v0; exec as the launch gives it")
    print(f"  undefined reads: {raw['undefined_reads']}; findings: {raw['finding_count']} {raw['findings']}")
    assert raw["launch_registers"] == ["s[0:2]", "v0", "exec"], raw["launch_registers"]
    assert raw["undefined_reads"] == [] and raw["findings"] == [] and raw["finding_count"] == 0, raw

    bare, bare_asm, bare_code = _compile(wait=False)
    print("== 3. the same kernel without its S_WAITCNT: a finding (what the compiler would have added), nothing added")
    for finding in bare["findings"]:
        text = f"pos {finding['pos']}: {finding['asm']}: would add '{finding['would_add']}'"
        print(f"  {text} [{finding['kind']}, {finding['pass']}]")
    gone = [n for n in range(len(code)) if code[:n] + code[n + 1 :] == bare_code]
    print(f"  findings: {bare['finding_count']} {bare['finding_counts']}; {bare['instructions']} instructions, and")
    print("  the code is the code of block 1 less the word" + "".join(f" {code[n]:#010x}" for n in gone))
    assert bare["finding_count"] == len(bare["findings"]) == 1 and bare["finding_counts"] == {"wait": 1}, bare
    (finding,) = bare["findings"]
    assert finding["would_add"] == "s_waitcnt lgkmcnt(0)" and finding["would_add"] in asm, finding
    assert bare_asm == [line for line in asm if line != finding["would_add"]], "more than the wait is different"
    assert [line for line in bare_asm if not line.endswith(":")][finding["pos"]] == finding["asm"], finding
    assert bare["instructions"] == 13 and len(gone) == 1, "the code without the wait is not the code less one word"

    print("== 4. refused: launch_ids without the work-group id, which the kernel reads in s2")
    try:
        flyc.compile[{"launch_ids": {"workgroup": "", "workitem": "x"}}](
            make_launch(), torch.zeros(N, dtype=torch.int32), 5, compile_only=True
        )
    except flydsl.RegionError as error:
        message = str(error)
    else:
        raise AssertionError("the kernel compiled although nothing loads s2")
    first, *notes = message.splitlines()
    print("  RegionError:", first.split("fly.mir.raw: ")[-1].split(": the hardware loads")[0])
    print("\n".join(f"  {note.strip().split(' (keys')[0]}" for note in notes[:2]))
    assert "pos 2 ('V_LSHL_OR_B32_e64'): reads s2 at launch" in first and 'the region "shift"' in message, message
    assert "compile hint launch_ids" in message and 'fx.rocdl.mir("V_LSHL_OR_B32_e64"' in message, message


def run_demo() -> bool:
    i = torch.arange(N, dtype=torch.int32, device="cuda")
    ok = True
    for n in (0, 1, 5):
        out = torch.full_like(i, -1)
        flyc.compile[HINTS](make_launch(), out, n, torch.cuda.current_stream())
        torch.cuda.synchronize()
        ok = ok and torch.equal(out, i << n)
    return ok


if __name__ == "__main__":
    compile_demo()
    if not torch.cuda.is_available():
        print("No device: compiled only.")
        sys.exit(0)
    ok = run_demo()
    print("Result correct:", ok)
    sys.exit(0 if ok else 1)
