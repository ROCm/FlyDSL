#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Check a FlyDSL IR dump with the matching LLVM region extensions."""

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Mapping, Optional

if __package__:
    from . import region_report as rr
else:
    import region_report as rr

#: Which operand of a memory access op is its pointer.
_ACCESS_POINTER = {"llvm.load": 0, "llvm.store": 1}
#: Address space of stack variables: not an access the author wrote.
_PRIVATE_ADDRESS_SPACE = 5


#: Target reads that write no memory, made by a copy atom in the conversion or written as a ROCDL op: the passes
#: merge two identical ones and delete one whose value nothing reads, as they do a pointer load. Kind: the op name.
_READ_ONLY_OPS = ("rocdl.raw.ptr.buffer.load", "rocdl.ptr.s.buffer.load")
_READ_ONLY_FAMILIES = ("rocdl.ds.read.tr", "rocdl.ds.load.tr", "rocdl.global.load.tr")


def _pick_access(op, name):
    """``(kind,)`` of a load or store through a pointer, or of a target read; a stack variable's is not taken."""
    if name in _READ_ONLY_OPS or name.startswith(_READ_ONLY_FAMILIES):
        return (name,)
    if name not in _ACCESS_POINTER:
        return None
    pointer = str(op.operands[_ACCESS_POINTER[name]].type)
    space = int(pointer[pointer.index("<") + 1 : -1]) if "<" in pointer else 0
    return None if space == _PRIVATE_ADDRESS_SPACE else (f"{name[len('llvm.') :]}.as{space}",)


def _collect_ops(regions, open_regions: list, pick, found: list) -> None:
    for region in regions:
        for block in region.blocks:
            for op in block.operations:
                name = op.operation.name
                if name == "rocdl.fly.region.begin":
                    open_regions.append(int(op.attributes["id"].value))
                elif name == "rocdl.fly.region.end":
                    # Unstructured control flow can list an end before its begin: the id is not read there.
                    if open_regions:
                        open_regions.pop()
                else:
                    picked = pick(op, name)
                    if picked is not None:
                        found.append((open_regions[-1] if open_regions else 0, *picked))
                if not _never_runs(op, name):
                    _collect_ops(op.regions, open_regions, pick, found)


def _never_runs(op, name) -> bool:
    """An ``scf.for`` whose constant bounds leave no iteration: canonicalization deletes it with its body."""
    bounds = [operand.owner for operand in list(op.operands)[:2]] if name == "scf.for" else []
    if not bounds or any(getattr(owner, "name", "") != "arith.constant" for owner in bounds):
        return False
    return bounds[0].attributes["value"].value >= bounds[1].attributes["value"].value


#: Loads into LDS the compiler waits for, by the operand that is their LDS address. The asynchronous ones
#: (``*.async.*``) are waited for by the author's ``wait_asyncmark``, never by the compiler.
_LDS_LOAD_ADDRESS = {"rocdl.raw.ptr.buffer.load.lds": 1, "rocdl.global.load.lds": 1, "rocdl.load.to.lds": 1}
#: Ops through which a pointer stays an offset of the LDS variable it starts at.
_POINTER_OFFSET_OPS = ("llvm.getelementptr", "llvm.bitcast", "llvm.addrspacecast")


def _lds_globals(gpu_module) -> set:
    """Names of the LDS variables (``llvm.mlir.global`` of address space 3) of a ``gpu.module``."""
    from flydsl._mlir import ir as _ir

    names = set()
    for op in gpu_module.regions[0].blocks[0].operations:
        if op.operation.name == "llvm.mlir.global" and "addr_space" in op.attributes:
            if _ir.IntegerAttr(op.attributes["addr_space"]).value == 3:
                names.add(_ir.StringAttr(op.attributes["sym_name"]).value)
    return names


def _kernel_funcs(module):
    """``(symbol, function, names of the LDS variables of its module)`` of each kernel of the module."""
    from flydsl._mlir import ir as _ir

    with module.context:
        for top in module.body.operations:
            if top.operation.name != "gpu.module":
                continue
            lds = _lds_globals(top)
            for func_op in top.regions[0].blocks[0].operations:
                kernel = any(key in func_op.attributes for key in ("kernel", "gpu.kernel", "rocdl.kernel"))
                if func_op.operation.name in ("gpu.func", "llvm.func") and kernel:
                    yield _ir.StringAttr(func_op.attributes["sym_name"]).value, func_op, lds


def _lds_variables_used(func_op, lds: set) -> int:
    """How many LDS variables the function takes the address of."""
    from flydsl._mlir import ir as _ir

    def pick(op, name):
        return (_ir.FlatSymbolRefAttr(op.attributes["global_name"]).value,) if name == "llvm.mlir.addressof" else None

    found: list = []
    _collect_ops(func_op.regions, [], pick, found)
    return len({symbol for _rid, symbol in found if symbol in lds})


def _is_variable_offset(value, lds: set) -> bool:
    """Whether a pointer is an LDS variable or an offset of one (not an address made from an integer)."""
    from flydsl._mlir import ir as _ir

    while True:
        owner = value.owner
        if isinstance(owner, _ir.Block):
            return False
        name = owner.operation.name
        if name == "llvm.mlir.addressof":
            return _ir.FlatSymbolRefAttr(owner.attributes["global_name"]).value in lds
        if name == "llvm.inttoptr":
            # LLVM folds inttoptr(ptrtoint(p)) with nothing between back to p, which keeps p's scope.
            source = owner.operands[0].owner
            if isinstance(source, _ir.Block) or source.operation.name != "llvm.ptrtoint":
                return False
            value = source.operands[0]
            continue
        if name not in _POINTER_OFFSET_OPS:
            return False
        value = owner.operands[0]


def _pick_lds_load(op, name, lds: set):
    if name in _LDS_LOAD_ADDRESS:
        address = op.operands[_LDS_LOAD_ADDRESS[name]]
        if "alias_scopes" in op.attributes or _is_variable_offset(address, lds):
            return str(op.location), None
        return str(op.location), "integer"
    return None


def _add_lds_loads(report: dict, found: Optional[Mapping]) -> None:
    """With only one LDS variable LLVM assigns no disjoint alias scopes."""
    if not found or found.get("lds_variables", 0) < 2:
        return
    lines = Counter((rid, loc, cause) for rid, loc, cause in found.get("loads") or [] if cause)
    parts = rr.region_parts(report)
    for (rid, loc, cause), count in lines.items():
        entries = parts.get(rid) or []
        if not entries or entries[0].get("mode") != "manual":
            continue
        entries[0].setdefault("unscoped_lds_loads", []).append(
            {"src": _loc_src(loc), "loads": count, "lds_variables": found["lds_variables"], "cause": cause}
        )


_MLIR_LOC = re.compile(r'"([^"]+)":(\d+):\d+')


def _loc_src(loc: str) -> str:
    m = _MLIR_LOC.search(loc)
    return f"{os.path.basename(m.group(1))}:{m.group(2)}" if m else ""


def _written_problems(report: dict, written, handed) -> None:
    """Compare pointer accesses to LLVM tags and target reads to the final MLIR."""
    reached = Counter()
    for item in report.get("accesses", []):
        reached[(item["region"], item["kind"])] += item["count"]
    parts = rr.region_parts(report)
    for rid, kinds in written.items():
        if rid not in parts:
            continue
        for kind, count in kinds.items():
            actual = handed.get(rid, {}).get(kind, 0) if kind.startswith("rocdl.") else reached[rid, kind]
            if actual < count:
                _record_violation(
                    parts[rid][0],
                    "removed",
                    f"'{kind}' in region #{rid} had {count} accesses before optimization and {actual} at code generation.",
                )


def _record_violation(entry: dict, check: str, message: str) -> None:
    """Add a failed check to the report or to a part of a region, with the keys the code generator writes."""
    entry.setdefault("violations", []).append({"check": check, "message": message})
    entry["status"] = "violation"


def _accesses(func):
    counts = {}
    found = []
    _collect_ops(func.regions, [], _pick_access, found)
    for rid, kind in found:
        counts.setdefault(rid, Counter())[kind] += 1
    return counts


def _regions(func):
    from flydsl._mlir import ir

    regions = {}
    counts = Counter()

    def visit(op):
        if op.name != "rocdl.fly.region.begin":
            return ir.WalkResult.ADVANCE
        name = None
        if "fly.region_name" in op.attributes:
            name = ir.StringAttr(op.attributes["fly.region_name"]).value
            counts[name] += 1
            if counts[name] > 1:
                name = f"{name}.{counts[name]}"
        regions[op.attributes["id"].value] = (name, _loc_src(str(op.location)))
        return ir.WalkResult.ADVANCE

    func.operation.walk(visit)
    return regions


def _unroll_hint(op, name):
    if name == "scf.for" and "loop_annotation" in op.attributes:
        annotation = str(op.attributes["loop_annotation"])
        if "unroll" in annotation and "disable = true" not in annotation:
            return (_loc_src(str(op.location)),)
    return None


def _stage(directory, label):
    paths = list(directory.glob(f"[0-9]*_{label}"))
    if len(paths) != 1:
        raise rr.RegionError(
            f"{directory}: expected one {label} dump, found {len(paths)}. Use a fresh FLYDSL_DUMP_DIR."
        )
    return paths[0]


def _read_stages(directory):
    from flydsl._mlir import ir

    def read(path):
        return ir.Module.parse(path.read_text(encoding="utf-8"))

    origin = read(directory / "00_origin.mlir")
    converted = _stage(directory, "convert_fly_to_rocdl.mlir")
    before = int(converted.name.split("_")[0]) - 1
    entering = list(directory.glob(f"{before:02d}_*.mlir"))
    if len(entering) != 1:
        raise rr.RegionError(f"{directory}: missing or ambiguous MLIR stage before ROCDL conversion")
    lowered = read(converted)
    before_conversion = read(entering[0])
    final = read(_stage(directory, "reconcile_unrealized_casts.mlir"))
    return origin, before_conversion, lowered, final


def _replay(module, directory, prefix=None):
    """Run the serializer on this dump with isolated report output."""
    from flydsl._mlir.passmanager import PassManager
    from flydsl.compiler.backends.rocm import rocm_toolkit_path
    from flydsl.compiler.jit_function import _extract_isa_text

    debug = any(directory.glob("*_ensure_debug_info_scope_on_llvm_func.mlir"))
    di_pass = "ensure-debug-info-scope-on-llvm-func{emission-kind=LineTablesOnly}," if debug else ""
    opts = "-amdgpu-fly-region-report-hex=" + os.fsencode(prefix).hex() if prefix else ""
    if debug:
        opts = (opts + " -g").strip()
    pm = PassManager.parse(
        f'builtin.module({di_pass}gpu-module-to-binary{{format=isa opts="{opts}" section= toolkit="{rocm_toolkit_path()}"}})'
    )
    pm.run(module.operation)
    return _extract_isa_text(module.operation.get_asm(enable_debug_info=False))


def _check_kernel(report, declared, original, entering, written, handed, lds):
    parts = rr.region_parts(report)
    if not report.get("tagged") or "accesses" not in report:
        _record_violation(report, "complete", "missing instruction tags or access counts")
    for rid, (name, location) in declared.items():
        if rid not in parts:
            _record_violation(report, "complete", f"missing region #{rid} at {location}")
        for entry in parts.get(rid, []):
            if name:
                entry["name"] = name
            if location:
                entry["src"] = location
            if entry.get("mode") != "manual" or entry.get("order", {}).get("result") not in ("ok", "violated"):
                _record_violation(entry, "complete", f"region #{rid} did not receive a manual order check")
    # Target reads can disappear before conversion. Count only the losses up
    # to that point, since conversion can introduce more reads of the same kind.
    for rid, kinds in original.items():
        for kind, n in kinds.items():
            if kind.startswith("rocdl."):
                lost = n - entering.get(rid, {}).get(kind, 0)
                if lost > 0:
                    written.setdefault(rid, Counter())[kind] += lost
    _written_problems(report, written, handed)
    _add_lds_loads(report, lds)
    if rr.failed(report):
        report["status"] = "violation"
    return rr.summarize(report)


def _automatic_isa(module, directory, ids):
    """Remove selected marker pairs from a copy of the final MLIR for an offline comparison."""
    from flydsl._mlir import ir

    copy = ir.Module.parse(module.operation.get_asm(enable_debug_info=True))
    markers = []

    def visit(op):
        if op.name in ("rocdl.fly.region.begin", "rocdl.fly.region.end"):
            markers.append((op.attributes["id"].value, op))
        return ir.WalkResult.ADVANCE

    copy.operation.walk(visit)
    missing = set(ids) - {rid for rid, op in markers}
    if missing:
        raise rr.RegionError(f"unknown region IDs {sorted(missing)}")
    for rid, op in markers:
        if not ids or rid in ids:
            op.erase()
    return _replay(copy, directory)


def check_dump(directory, *, auto_isa=None, auto_regions=()):
    """Return checked reports for the marked kernels in one dump directory."""
    from flydsl.compiler.jit_function import _create_mlir_context

    with _create_mlir_context(), tempfile.TemporaryDirectory(prefix="region-check-") as tmp:
        origin, before, lowered, final = _read_stages(directory)
        declared, unroll = {}, {}
        for symbol, func, _ in _kernel_funcs(origin):
            declared[symbol] = _regions(func)
            unroll[symbol] = []
            _collect_ops(func.regions, [], _unroll_hint, unroll[symbol])
        original, entering, written, handed = (
            {s: _accesses(f) for s, f, _ in _kernel_funcs(mod)} for mod in (origin, before, lowered, final)
        )
        counts = {s: _lds_variables_used(f, lds) for s, f, lds in _kernel_funcs(final)}
        loads = {}
        for symbol, func, lds in _kernel_funcs(lowered):
            found = []
            _collect_ops(func.regions, [], lambda op, name: _pick_lds_load(op, name, lds), found)
            loads[symbol] = {"loads": found, "lds_variables": counts.get(symbol, 0)}

        if not any(declared.values()):
            raise rr.RegionError(f"{directory}: no manual region markers in the original IR")
        expected = _stage(directory, "final_isa.s").read_text(encoding="utf-8")
        if auto_isa:
            auto_isa.write_text(_automatic_isa(final, directory, auto_regions), encoding="utf-8")
        actual = _replay(final, directory, tmp + os.sep)
        reports = []
        for symbol, regions in declared.items():
            if not regions:
                continue
            report = rr.load_report(Path(tmp) / f"{symbol}.json")
            if report.get("kernel") != symbol or not all(symbol in stage for stage in (entering, written, handed)):
                raise rr.RegionError(f"{directory}: inconsistent kernel symbol {symbol}")
            parts = rr.region_parts(report)
            for rid, location in unroll[symbol]:
                if rid in parts:
                    parts[rid][0].setdefault("ignored_unroll", []).append(location)
            if not actual or actual != expected:
                _record_violation(
                    report, "replay", "replayed ISA differs from the dump. Check the build and LLVM options."
                )
            reports.append(
                _check_kernel(
                    report, regions, original[symbol], entering[symbol], written[symbol], handed[symbol], loads[symbol]
                )
            )
        return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path, help="kernel directory containing 00_origin.mlir and the final ISA")
    parser.add_argument("--listing", action="store_true")
    parser.add_argument("--output-dir", type=Path, help="keep checked JSON for region_report.py")
    parser.add_argument("--auto-isa", type=Path, help="also save assembly with manual scheduling disabled")
    parser.add_argument(
        "--auto-region",
        type=int,
        action="append",
        default=[],
        help="limit --auto-isa to this numeric region ID (repeatable)",
    )
    args = parser.parse_args(argv)
    if args.auto_region and not args.auto_isa:
        parser.error("--auto-region requires --auto-isa")
    try:
        from flydsl._mlir import ir

        try:
            reports = check_dump(args.dump, auto_isa=args.auto_isa, auto_regions=args.auto_region)
        except ir.MLIRError as exc:
            raise rr.RegionError(f"failed to replay {args.dump}: {exc}") from exc
        for report in reports:
            if args.output_dir:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                path = args.output_dir / f"{report['kernel']}.{report['arch']}.regions.json"
                path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(rr.format_report(report, listing=args.listing), end="")
        return int(any(rr.failed(report) for report in reports))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        print(f"region_check: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
