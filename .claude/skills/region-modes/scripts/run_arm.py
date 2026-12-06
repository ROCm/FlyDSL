#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""One arm in one process: compile a case into a fresh JIT cache, keep what the compile produced.

Writes into --out (which must not exist yet; without --out, a new directory run_arm-XXXXXXXX in the current
directory, made by every run, so the same command can be run again, as tools/region_compare.py does):
    whoami.json        which flydsl / LLVM / GPU this process used
    case/              the generated case file (example cases)
    cache/             the fresh JIT cache of this process
    <kernel>.hsaco     the code object the compile produced (CompiledFunction.binaries())
    hotloop.lst/.json  hot-loop listing and counts, from that code object (the whole kernel
                       function if the kernel has no loop)
    regions/           the region report of each kernel that has one (print: tools/region_report.py)
    output.sha256      sha256 of the result tensor's bytes (and output.pt with --save-output)
    result.json        everything above plus timings (with --time)

    run_arm.py --case example04:hints --out DIR [--time] [--save-output]
    run_arm.py --case file:/path/to/case.py --out DIR --env FLYDSL_REGION_MODE=manual
    run_arm.py --case example04:hints --out DIR --compile-only --env FLYDSL_GPU_ARCH=gfx950
    run_arm.py --case file:/path/to/case.py --out DIR --json [--fail-on-warning]
    region_compare.py -- python3 run_arm.py --case file:/path/to/case.py --compile-only

--compile-only sets COMPILE_ONLY=1: nothing is launched, the code object and its
listing are still taken from the compile, and --expect-arch checks its target.

--json compiles only and prints one JSON result: code object, hot-loop listing, region report, lock verdict,
warnings, and why it failed if it did (compile_json.py). It can be repeated: an --out that an earlier run made
is renamed <out>.earlier-<n>, not deleted, and the result's last key, "replaced", says what that earlier run gave.

A case's make_inputs may return "hints", the compile hints of the host wrapper
(record_launch.py): the compile is made under them, and result.json keeps them.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def tensor_sha256(t) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", required=True, help="example04:<variant> or file:<case file>")
    ap.add_argument("--out", help="a directory that does not exist yet (default: a new one per run, printed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env", action="append", default=[], metavar="K=V", help="set before flydsl is imported")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--launches", type=int, default=10, help="launches per sample")
    ap.add_argument("--warmup", type=int, default=30, help="launches before the first sample")
    ap.add_argument("--save-output", action="store_true")
    ap.add_argument("--no-listing", action="store_true")
    ap.add_argument("--compile-only", action="store_true", help="COMPILE_ONLY=1: compile, never launch")
    ap.add_argument("--expect-arch", help="fail unless the code object targets this arch (e.g. gfx950)")
    ap.add_argument(
        "--json",
        action="store_true",
        help="compile only and print one JSON result (also <out>/compile.json); an --out of an earlier run is "
        "renamed <out>.earlier-<n> and described by the result's last key, replaced (compile_json.py)",
    )
    ap.add_argument("--fail-on-warning", action="store_true", help="with --json: a RegionWarning fails the result")
    a = ap.parse_args(argv)
    if a.fail_on_warning and not a.json:
        ap.error("--fail-on-warning is for a --json run. fix: add --json")
    if a.json:
        import compile_json

        return compile_json.run(ap, a, sys.argv[1:] if argv is None else argv, main)

    if a.compile_only and (a.time or a.save_output):
        raise SystemExit(
            "run_arm: --compile-only launches nothing, so no --time and no --save-output. fix: drop --time and "
            "--save-output, or drop --compile-only"
        )
    # The case is checked before any directory is made: a wrong one leaves nothing behind.
    kind, _, what = a.case.partition(":")
    if kind not in ("example04", "file"):
        raise SystemExit(
            f"run_arm: unknown case {a.case!r}. fix: write --case file:<path of a case file>, or --case "
            "example04:<variant>"
        )
    if a.out is not None and Path(a.out).resolve().exists():
        raise SystemExit(
            f"run_arm: {Path(a.out).resolve()} exists; every arm gets a new directory (fresh JIT cache). fix: give "
            "--out a path that does not exist yet, or leave --out out and each run makes a new directory"
        )
    if kind == "file" and not Path(what).is_file():
        raise SystemExit(f"run_arm: no case file {what!r}. fix: give the path of a case file after file:")
    if a.out is None:
        out = Path(tempfile.mkdtemp(prefix="run_arm-", dir=os.getcwd()))
        print(f"[run_arm] out {out}")
    else:
        out = Path(a.out).resolve()
    cache = out / "cache"
    cache.mkdir(parents=True)
    for kv in a.env:
        k, _, v = kv.partition("=")
        os.environ[k] = v
    os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(cache)
    os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "1"
    # Keep the region report of every kernel that has one: <out>/regions/<kernel>.<arch>.regions.json
    os.environ.setdefault("FLYDSL_REGION_REPORT", str(out / "regions"))
    if os.environ["FLYDSL_REGION_REPORT"] != str(out / "regions"):
        # A report folder set from outside wins; without this line a reader looks in <out>/regions and finds nothing.
        print(
            f"run_arm: FLYDSL_REGION_REPORT is set, so the region reports go to {os.environ['FLYDSL_REGION_REPORT']}, "
            f"not to {out / 'regions'}. fix: unset FLYDSL_REGION_REPORT to have them in {out / 'regions'}; or "
            "accept: read them where the variable points",
            file=sys.stderr,
        )
    if a.compile_only:
        os.environ["COMPILE_ONLY"] = "1"

    import torch
    import whoami

    import flydsl.compiler as flyc
    from flydsl.compiler import jit_function as jf
    from flydsl.compiler.kernel_function import CompilationContext

    info = whoami.describe()
    info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (compile only)"
    info["env"] = dict(kv.split("=", 1) for kv in a.env)
    (out / "whoami.json").write_text(json.dumps(info, indent=1))
    for k, v in info.items():
        print(f"[whoami] {k} = {v}")

    # Count real compiles: a cache hit would hand back somebody else's binary.
    compiles = []
    real_compile = jf.MlirCompiler.compile.__func__

    def counting_compile(cls, asm, **kw):
        compiles.append(kw.get("func_name"))
        return real_compile(cls, asm, **kw)

    jf.MlirCompiler.compile = classmethod(counting_compile)

    if kind == "example04":
        import gemm04

        case_file = gemm04.generate(what, out / "case")
    else:
        case_file = Path(what).resolve()
        # As `python3 <case file>` would: a helper module beside the case file is importable.
        sys.path.insert(0, str(case_file.parent))
    spec = importlib.util.spec_from_file_location(case_file.stem, case_file)
    case = importlib.util.module_from_spec(spec)
    sys.modules[case_file.stem] = case
    spec.loader.exec_module(case)

    inputs = case.make_inputs(a.seed)
    args = inputs["args"]
    # The compile hints a host wrapper compiles under (record_launch.py); without them it is another build.
    hints = inputs.get("hints") or {}
    t0 = time.perf_counter()
    with CompilationContext.compile_hints(hints):
        if a.compile_only:
            if case.JIT(*args) is not None:  # COMPILE_ONLY=1: the launcher returns None
                raise SystemExit("run_arm: COMPILE_ONLY=1 but the launcher returned a result")
            compiled = case.JIT._last_compiled[1]  # the artifact of this call
        else:
            compiled = flyc.compile(case.JIT, *args)  # real tensors: compiles and launches once
            torch.cuda.synchronize()
    compile_s = time.perf_counter() - t0
    if len(compiles) != 1:
        raise SystemExit(f"run_arm: expected exactly one compile in this process, saw {len(compiles)}")

    result = {
        "case": a.case,
        "case_file": str(case_file),
        "case_file_sha256": hashlib.sha256(case_file.read_bytes()).hexdigest(),
        "seed": a.seed,
        "compiles": len(compiles),
        "compile_only": a.compile_only,
        "compile_and_first_launch_s": round(compile_s, 3),
        "compile_hints": json.loads(json.dumps(hints, sort_keys=True, default=repr)),
        "cache_entries": sorted(p.name for p in cache.rglob("*.pkl")),
        "input_sha256": {k: tensor_sha256(v) for k, v in inputs.items() if isinstance(v, torch.Tensor) and k != "C"},
    }

    binaries = compiled.binaries()
    result["code_objects"] = {}
    for name, blob in binaries.items():
        path = out / f"{name}.hsaco"
        path.write_bytes(blob)
        result["code_objects"][name] = {
            "file": str(path),
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
        }
    if not a.no_listing:
        import hotloop

        blob_path = next(iter(result["code_objects"].values()))["file"]
        try:
            hl = hotloop.extract(blob_path)
        except SystemExit:  # a kernel without a loop: list the whole function
            hl = hotloop.extract(blob_path, whole=True)
        (out / "hotloop.lst").write_text(hotloop.render(hl))
        result["hotloop"] = {k: v for k, v in hl.items() if k != "lines"}
        (out / "hotloop.json").write_text(json.dumps(result["hotloop"], indent=1))

    if a.expect_arch:
        import hotloop as _hl

        archs = {_hl.disassemble(c["file"])[0] for c in result["code_objects"].values()}
        result["code_object_arch"] = sorted(archs)
        if archs != {a.expect_arch}:
            raise SystemExit(f"run_arm: the code object targets {sorted(archs)}, expected {a.expect_arch}")
    if a.compile_only:
        (out / "result.json").write_text(json.dumps(result, indent=1))
        brief = {"case": a.case, "compiles": len(compiles), "compile_only": True}
        brief["code_object_sha256"] = {n: c["sha256"] for n, c in result["code_objects"].items()}
        brief["arch"] = result.get("code_object_arch") or result.get("hotloop", {}).get("arch")
        if "hotloop" in result:
            brief["hotloop"] = {k: v for k, v in result["hotloop"]["counts"].items() if k != "by_mnemonic"}
        print("[run_arm] " + json.dumps(brief))
        return 0

    first = tensor_sha256(case.output(inputs))
    result["output_sha256"] = first
    (out / "output.sha256").write_text(first + "\n")
    if hasattr(case, "reference_ok"):
        ok, violation = case.reference_ok(inputs)
        result["reference_ok"] = bool(ok)
        result["reference_max_violation"] = violation
    if a.save_output:
        torch.save(case.output(inputs).detach().cpu(), out / "output.pt")

    if a.time:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(a.warmup):
            compiled(*args)
        torch.cuda.synchronize()
        samples = []
        for _ in range(a.samples):
            start.record()
            for _ in range(a.launches):
                compiled(*args)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end) / a.launches)  # ms per launch
        q = statistics.quantiles(samples, n=10)
        result["timing"] = {
            "unit": "ms per launch (torch.cuda.Event around back-to-back launches)",
            "samples": a.samples,
            "launches_per_sample": a.launches,
            "warmup_launches": a.warmup,
            "median": statistics.median(samples),
            "min": min(samples),
            "max": max(samples),
            "p10": q[0],
            "p90": q[-1],
            "all": samples,
        }
        again = tensor_sha256(case.output(inputs))
        result["output_sha256_after_timing"] = again
        result["output_stable_in_process"] = again == first

    (out / "result.json").write_text(json.dumps(result, indent=1))
    brief = {k: result[k] for k in ("case", "compiles", "output_sha256") if k in result}
    brief["code_object_sha256"] = {n: c["sha256"] for n, c in result["code_objects"].items()}
    if "reference_ok" in result:
        brief["reference_ok"] = result["reference_ok"]
    if "hotloop" in result:
        brief["hotloop"] = {k: v for k, v in result["hotloop"]["counts"].items() if k != "by_mnemonic"}
    if "timing" in result:
        brief["timing_ms"] = {k: round(result["timing"][k], 4) for k in ("median", "min", "max", "p10", "p90")}
    print("[run_arm] " + json.dumps(brief))
    return 0


if __name__ == "__main__":
    sys.exit(main())
