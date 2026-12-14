# kperf: GPU kernel trace and performance report

kperf runs a workload on an AMD GPU through **rocprofv3**, collects an ATT
instruction trace and hardware performance counters, and builds an interactive
HTML report. The report links SIMD timelines, waves, assembly, source code,
dependencies, placement, and counters. It opens as a local file or through the
included read-only web server.

## Supported GPUs

Formula profiles are included for:

- **gfx942**
- **gfx950**

Counter values and rocprofv3 derived metrics are taken from rocprofv3 output.
kperf's own estimates, such as MFMA pipeline windows, are identified in the
report and checked against the trace where possible.

## Requirements

- Linux with Bash and access to the GPU devices.
- An AMD GPU supported by ROCm's `rocprofv3` ATT (thread trace) collection.
- ROCm's profiler toolchain: `rocprofv3`, `rocprofv3-avail`, and
  `share/rocprofiler-sdk/counter_defs.yaml` (all part of rocprofiler-sdk).
  - **Validated profiler versions: rocprofv3 1.3.1 (ROCm 7.14.0) and
    rocprofv3 1.1.0 (ROCm 7.2.4).** Other releases with ATT thread-trace
    support are expected to work; run `./kperf.sh doctor` to check your setup.
  - The ROCm installation must ship `counter_defs.yaml` definitions for your
    GPU architecture; ROCm 7.2.4 already includes both `gfx942` and `gfx950`.
  - Check the profiler version on your machine with `rocprofv3 --version`
    (`KPERF_ROCM` selects the ROCm root, default `/opt/rocm`).
- `librocprof-trace-decoder.so`, installed separately from the
  [official ROCm trace decoder releases](https://github.com/ROCm/rocprof-trace-decoder/releases).
  Choose a decoder that supports your GPU and ROCm version.
- Python 3.11 or newer with PyYAML. `./kperf.sh` looks for a suitable Python
  automatically; set `KPERF_PYTHON` to override it.
- For the included KTRACE workload: FlyDSL with `flydsl.expr.ktrace`, plus a
  ROCm build of PyTorch compatible with your ROCm installation.

Run `./kperf.sh doctor` to check paths before collecting data. Collection
requires access to the GPU and may run the workload many times, so use a
workload whose runs are comparable.

## Setup

Install the tool's only Python dependency (PyYAML):

```bash
cd tools/kperf
python3 -m venv .venv
.venv/bin/python -m pip install "PyYAML>=6.0"
export KPERF_PYTHON="$PWD/.venv/bin/python"
```

Place `librocprof-trace-decoder.so` in `deps/lib/` under this directory, or
point to the directory containing it, then verify the setup:

```bash
export KPERF_DECODER_DIR=/path/to/decoder/lib
export KPERF_ROCM=/opt/rocm
./kperf.sh doctor
./kperf.sh hw
```

`./kperf.sh hw` reads the GPU hierarchy and rewrites the hardware section of
`kperf.toml`. Useful environment settings:

| Variable | Purpose and default |
| --- | --- |
| `KPERF_PYTHON` | Tool interpreter; must be Python 3.11+ with PyYAML. |
| `KPERF_ROCM` | ROCm root directory; default: `/opt/rocm`. |
| `KPERF_DECODER_DIR` | Directory containing `librocprof-trace-decoder.so`; default: `deps/lib/`. |
| `KPERF_RUNS` | Collection output root; default: `runs/` under this directory. |
| `KPERF_SETUP` | Optional shell script sourced before each workload pass. |
| `KPERF_WEB_PORT` / `KPERF_WEB_BIND` | Web server port/address; defaults `8308` / `127.0.0.1`. |

The first four values can also be set in an optional `kperf.local.json` file
beside `kperf.sh` (same names as JSON keys). Keep local configuration out of
version control; it is covered by `.gitignore`.

## Quick start

From this directory:

```bash
./kperf.sh doctor
./kperf.sh hw
./kperf.sh run --name my_kernel -- python your_script.py
```

Everything after `--` is the command to profile. It runs in the caller's
working directory. The result is written to `runs/my_kernel/`:

- `report.html`: interactive trace report. Open it in a browser. Use the
  **Language** dropdown in the header to switch between Chinese and English.
- `model.json`: merged report data and formula results.
- `summary.txt`: terminal summary of each traced launch.
- `run.json` and `kperf.log`: run metadata and collection log.
- `discover/`, `att/`, `series*/`, `pmc*/`: individual profiling passes and
  retained raw output.
- `report_data/`: payloads too large to embed in the HTML. Keep this directory
  beside `report.html` when copying the report.

For a faster first run, omit the hardware counter passes:

```bash
./kperf.sh run --quick --name my_kernel_quick -- python your_script.py
```

To regenerate the report after changing its formulas, translations, or viewer,
reuse the collected passes:

```bash
./kperf.sh report runs/my_kernel
./kperf.sh summary runs/my_kernel
```

## Collection options

| Option | Purpose |
| --- | --- |
| `--name NAME` / `--out DIR` | Select the output directory. |
| `--kernel REGEX` | Trace kernel names matching the regular expression. By default, kperf excludes common framework kernels. |
| `--iters A-B` | Trace launches A through B of each selected kernel, counting from 1. |
| `--repeat N` | Repeat each supported FlyDSL launch N times to compare cold and later launches. Use only when repeated execution is valid for the kernel. |
| `--gpu N` | Fix the ROCr GPU index. By default, kperf chooses an idle GPU and may switch between passes on a shared machine. |
| `--se N`, `--se A-B`, `--se all` | Select shader engines. Each selected SE traces one target CU at instruction level. |
| `--cu N` / `--cu auto` | Select the target CU position. `auto` uses a known active CU common to the selected SEs. |
| `--pmc all\|core\|none\|NAMES` | Select accumulated hardware counters. `all` is the default; names are comma separated. |
| `--stream default\|all\|none\|NAMES` | Select per-CU counter time series in the ATT trace. `all` requires extra trace passes. |
| `--period N` | Counter stream sampling period in units of 80 shader clocks. |
| `--buffer-mb N` | ATT trace buffer size per SE. Increase it if a long trace is truncated. |
| `--setup FILE` | Source a shell script before each workload pass, for example to configure `PYTHONPATH` or `LD_LIBRARY_PATH`. |
| `--wait-idle DURATION` | Wait up to this long for an idle GPU before each pass (`s`, `m`, `h`, and `d` suffixes are accepted). |
| `--timeout DURATION` | Limit the duration of each pass; default: 30 minutes. |
| `--no-debug-info` | Do not set FlyDSL's debug-info environment variable. Source line information may then be unavailable. |

`./kperf.sh counters [FILTER]` lists the counters and rocprofv3 derived
metrics available for the detected architecture.

## How collection works

1. **Discovery pass:** `rocprofv3 --kernel-trace` records launches and their
   durations without ATT or PMC collection.
2. **ATT pass:** a thread trace records instructions for one target CU in each
   selected SE, plus wave occupancy in the selected SEs. The default SQ counter
   stream is collected in the same pass.
3. **Optional stream passes:** `--stream all` gathers additional groups of SQ
   time-series counters. These series are aligned to the first wave start of
   the main trace.
4. **PMC passes:** rocprofv3 collects accumulated counters for the whole GPU
   and dispatch. kperf checks counter groups with `rocprofv3-avail pmc-check`
   and splits them into valid passes. Each pass reruns the command.
5. **Merge and report:** kperf aligns clocks, checks instruction totals and
   dependencies, applies the selected formula profile, and writes `model.json`,
   `report.html`, and `summary.txt`.

Every pass retains a `run.sh` and `run.log` for inspection. The default full
counter set can take many passes. `--quick` collects discovery and the main
ATT pass only.

## FlyDSL KTRACE annotations

FlyDSL KTRACE lets you name points and phases inside a kernel. Use
`ktrace.mark("store")` for a point and `with ktrace.range("mainloop"):` for a
phase. kperf shows these annotations on the ATT timeline, with their positions
on the report's shader cycle axis, the estimated cycle duration of each range,
and the workgroup, wave, and hardware location recorded by KTRACE.

Import kperf's KTRACE adapter in the workload script, both where the kernel is
defined and where it is launched, in place of `from flydsl.expr import ktrace`:

```python
import flydsl.compiler as flyc
import flydsl.expr as fx
from kperf import ktrace

@flyc.kernel
def my_kernel(src: fx.Tensor, dst: fx.Tensor):
    lane = fx.thread_idx.x
    with ktrace.range("load"):
        value = src[lane]
    ktrace.mark("store")
    dst[lane] = value

with ktrace.capture("my_kernel", blocks=(0, 0, 0)) as trace:
    my_kernel(src, dst).launch(grid=(1, 1, 1), block=(64, 1, 1))

print(trace.summary())  # Optional FlyDSL phase summary.
```

The capture must enclose the kernel's traced compilation and launch. The
adapter also saves the raw KTRACE events during kperf's ATT pass.

### Example workload

The included example `examples/ktrace_demo.py` is a complete runnable
workload with two ranges (**prologue**, **mainloop**) and one point mark
(**store**). With a working FlyDSL and ROCm PyTorch environment, collect all
three with one command:

```bash
./kperf.sh run --quick --name ktrace_demo -- python examples/ktrace_demo.py --all-blocks
```

Open the resulting `runs/ktrace_demo/report.html`. Substitute your workload
environment's Python executable for `python` if needed, and pass
`--setup /path/to/env.sh` before `--` when the workload needs an environment
script. Without `--all-blocks`, the example filters KTRACE to workgroup
`(0, 0, 0)`; `--all-blocks` records every workgroup and makes target-CU wave
matches more likely.

A pre-collected sample report from this workload (full counter set, KTRACE
annotations included, collected on a gfx950 GPU) is checked in at
`examples/sample_report.html`. GitHub does not render HTML files in the
repository view, so download the file or clone the repository and open it in
a browser. Append `?lang=en` for the English interface
(`sample_report.html?lang=en`).

The KTRACE timeline overlay is **off by default**. In the **Marks** panel,
enable **Show KTRACE on timeline**, then use the independent checkbox beside
each label to choose what appears. Click a KTRACE event on the timeline or in
the **Marks** table to open the source panel and highlight the `mark` or
`range` call that produced it. KTRACE timestamps come from `s_memrealtime`, a
100 MHz reference clock; kperf uses the `realtime.json` clock samples from the
same ATT pass to place them on the report's shader cycle axis.

The adapter currently reads FlyDSL's experimental `Capture._snapshot()` and
`_names` fields to retain absolute timestamps; a FlyDSL API change may require
updating the bridge (`kperf/ktrace.py`).

## Other commands and web access

```bash
./kperf.sh att-ui runs/my_kernel
./kperf.sh web status
./kperf.sh web start
./kperf.sh web stop
```

`att-ui` packages the decoded trace for ROCm's ATT viewer and creates a tar
archive. The included web server lists reports in `runs/` and serves report
payloads. By default it listens on `127.0.0.1:8308`; forward that port from a
remote host if needed. A non-loopback bind enables HTTP Basic authentication
by default; credentials are stored in `web/.auth` (generated on first use).

## Code layout and extending hardware formulas

| Path | Responsibility |
| --- | --- |
| `kperf/viewer.html`, `viewer.js`, `viewer_formulas.js`, `viewer_i18n.js` | Report markup, rendering, statistics, and Chinese/English strings. |
| `kperf/formulas.py` | Reusable Python calculations, formula profile loading, and the metric interface. |
| `kperf/formula_profiles/gfx942.py`, `gfx950.py` | Architecture-specific matrix instruction timing rules. The `gfx950` profile reuses the common timings from `gfx942` and adds its own shapes. |
| `kperf/isa.py` | Instruction classification and register def/use parsing. |
| `kperf/ktrace.py` | FlyDSL KTRACE capture adapter, raw event storage, and clock mapping into the ATT report. |
| `kperf/merge.py` | Decoded trace ingestion, clock alignment, data model assembly, and consistency checks. |
| `kperf/report.py` | Standalone HTML assembly and optional adjacent payload files. |
| `kperf/counters.py` | rocprofiler-sdk counter catalog and PMC pass planning. |
| `kperf/pipeline.py`, `kperf/hardware.py`, `kperf/tracecfg.py` | Profiling passes, GPU discovery, and configuration. |

To add another architecture, add a module named
`kperf/formula_profiles/gfxNNN.py` exporting a `PROFILE` instance of
`HardwareProfile`. Reuse an existing cycle table when the timing is shared,
and override only changed instructions. `profile_for()` loads the module from
the GPU's detected architecture. Unknown architectures receive an empty timing
table; measured trace data remains available, but kperf does not assume
instruction timings for them. Rebuild an existing report with
`./kperf.sh report runs/NAME` to check a formula change without recollecting
the trace.
