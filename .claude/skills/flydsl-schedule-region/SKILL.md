---
name: flydsl-schedule-region
description: >
  Choose and verify ScheduleRegion modes in FlyDSL AMDGPU kernels. Use for
  written instruction order, group scheduling, compiler baselines,
  disable_insert restrictions, s_wait_alu, s_waitcnt, nops, MFMA hazards,
  direct LDS transfers and final ISA checks on gfx942, gfx950 and gfx1250.
---

# FlyDSL ScheduleRegion

Start with the target GPU, the hot block and the instruction order or dependency
under investigation. Check the installed API if it differs from the checkout.

```python
import inspect
from flydsl.expr.rocdl.experimental.inst import ScheduleRegion

print(inspect.getfile(ScheduleRegion))
print(inspect.signature(ScheduleRegion))
```

## Choose the smallest useful region

| Mode | Use | Check |
|---|---|---|
| No context | Compiler baseline | Keep the same operations without a scheduling context. |
| `ScheduleRegion()` | Guide instruction classes with group barriers | Use compatible instruction wrappers. Spills and other operations of the same class can occupy a slot. |
| `ScheduleRegion(force=True)` | Order memory operations, MMA, waits, nops and barriers within a basic block | Arithmetic may fold or move. Inspect each straight-line part separately. |

Keep regions disjoint. Use structured branches and single-exit loops. Manual
loops restrict unrolling. Use `fx.range_constexpr` for trace-time repetition.
Slice multi-atom copies or GEMMs to one atom when placement matters. For group
mode, keep buffer resources and scalar offsets wave-uniform.

See `examples/experimental/inst/01-written_order.py` for baseline comparisons and
`examples/experimental/inst/02-gemm_hot_loop.py` for a CDNA hot loop.
For gfx1250 WMMA and lane-dependent branches, see `tests/unit/test_region.py`.

## Place or diagnose waits

Use [the selector and diagnostic rules](../../../docs/experimental/inst/region_modes.md#control-automatic-waits-and-padding)
for `ScheduleRegion(force=True, disable_insert=...)`. Compare against the same
forced region with only `disable_insert` omitted. A suppression warning means
a wait is missing. Keep such probes compile-only until dependencies are verified.

Read [Wait placement](references/wait-placement.md) and the page matching
the compiled target. Match the processor name before any feature suffix
(e.g. `gfx942:sramecc+:xnack-` uses gfx942). Verify the actual device before
launch. For other targets consult their ISA and the pinned backend.

| Target | Check |
|---|---|
| [gfx942](references/gfx942.md) | CDNA 3 direct LDS loads and MFMA register overlap |
| [gfx950](references/gfx950.md) | CDNA 4 wide LDS transfers, transposed reads and MFMA register overlap |
| [gfx1250](references/gfx1250.md) | ALU dependency fields, split memory counters and WMMA |

## Verify

Follow [the offline check](../../../docs/experimental/inst/region_modes.md#compile-and-check-separately)
with `HIP_VISIBLE_DEVICES=-1` and `FLYDSL_RUNTIME_ENABLE_CACHE=0`. Use gfx942 for
CDNA 3 or gfx950 for CDNA 4. For gfx1250, use `test_gfx1250_gemm_instruction_order`
in `tests/unit/test_region.py`.

- Check overall status, access counts and per-part order. Use the listing to
  distinguish explicit operations from compiler padding. A successful JIT
  compile alone does not check written order.
- For a backend-only comparison, pass `--auto-isa` and `--auto-region` to
  `tools/region_check.py` using the current dump's region ID. This reuses the
  saved MLIR and its earlier optimizations.
- Compare matching inputs and tuning configurations. Check numerical results
  on the intended device, including untouched lanes for divergent branches.
  Report compilation, device correctness and timing separately.
