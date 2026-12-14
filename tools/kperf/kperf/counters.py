"""Hardware performance counters: the catalogue, how they are packed into passes, and how
rocprofv3's results are read back.

Catalogue: rocprofiler-sdk's own counter_defs.yaml (share/rocprofiler-sdk). For one
architecture a counter is either
    basic    a hardware event of an IP block (SQ, TCC, TCP, TA, TD, SPI, GRBM, CPC, CPF, TCA)
    derived  an expression over basic counters that rocprofv3 itself evaluates, e.g.
             MfmaUtil = reduce(SQ_VALU_MFMA_BUSY_CYCLES,sum)/(reduce(GRBM_GUI_ACTIVE,max)*SIMD_NUM)*100
The report shows the values rocprofv3 returns; nothing is recomputed here.

Passes: a block has only a few counter registers (gfx942: SQ 8, TCC 4, TCP 4, SPI 6, the others
2 - the limits rocprofv3-avail pmc-check enforces and rocprof-compute uses), so collecting
every counter takes several runs of the workload. `plan` packs the wanted counters into as few
passes as possible; a derived metric takes the registers of the basic counters its expression
names. Every pass is checked with `rocprofv3-avail pmc-check` before it is used (the check is
cached in state/pmc_check.json), and a pass that does not check is split.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess  # nosec B404  # running rocprofv3-avail is the tool's core job
from pathlib import Path

from .config import Config

# Registers per IP block and pass, when pmc-check has not been asked yet. gfx942 / gfx950 values
# (rocprof-compute's perfmon_config; TCA measured with pmc-check on gfx942).
BLOCK_LIMITS = {"SQ": 8, "TCC": 4, "TCP": 4, "SPI": 6, "TA": 2, "TD": 2, "GRBM": 2, "CPC": 2, "CPF": 2, "TCA": 2}
BLOCK_TITLES = {
    "SQ": "SQ · 每个 SIMD 的指令定序器（指令数、活跃 / 等待 cycle、LDS、MFMA）",
    "SQC": "SQC · 指令 / 标量数据 cache",
    "TCC": "TCC · L2 cache（每个通道一个实例）",
    "TCP": "TCP · 向量 L1 数据 cache",
    "TA": "TA · 访存地址处理",
    "TD": "TD · 访存数据返回",
    "TCA": "TCA · L2 仲裁",
    "SPI": "SPI · workgroup 管理（发射 wave、资源分配）",
    "GRBM": "GRBM · 全局忙闲",
    "CPC": "CPC · 命令处理器（compute）",
    "CPF": "CPF · 命令处理器（fetcher）",
}
# What the trace's own counter stream carries by default: rocprofv3's --att-activity set.
ACTIVITY_SET = [
    "SQ_BUSY_CU_CYCLES",
    "SQ_VALU_MFMA_BUSY_CYCLES",
    "SQ_ACTIVE_INST_VALU",
    "SQ_ACTIVE_INST_LDS",
    "SQ_ACTIVE_INST_VMEM",
    "SQ_ACTIVE_INST_FLAT",
    "SQ_ACTIVE_INST_SCA",
    "SQ_ACTIVE_INST_MISC",
]
STREAM_PER_RUN = 8  # counters one thread trace can carry (two banks of four)

_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ACCUM = re.compile(r"accumulate\(\s*([A-Za-z_][A-Za-z0-9_]*)")


class Catalog:
    """The counters of one architecture."""

    def __init__(self, cfg: Config, arch: str):
        import yaml

        self.arch = arch
        doc = yaml.safe_load(cfg.counter_defs.read_text())
        self.basic: dict[str, dict] = {}  # name -> {block, event, desc}
        self.derived: dict[str, dict] = {}  # name -> {expr, desc}
        for c in doc["rocprofiler-sdk"]["counters"]:
            for d in c.get("definitions", []):
                if arch not in d.get("architectures", []):
                    continue
                desc = " ".join((c.get("description") or "").split())
                if "block" in d:
                    self.basic[c["name"]] = {"block": d["block"], "event": d["event"], "desc": desc}
                elif "expression" in d:
                    self.derived[c["name"]] = {"expr": d["expression"], "desc": desc}
        self._needs: dict[str, dict[str, int]] = {}

    def block(self, name: str) -> str:
        """Display block: the SQC_* events are counted by the SQ block."""
        b = self.basic[name]["block"]
        return "SQC" if b == "SQ" and name.startswith("SQC_") else b

    def needs(self, name: str) -> dict[str, int]:
        """{basic counter: registers} one counter occupies. An accumulate(X, ...) holds X and
        the accumulation register next to it."""
        if name in self._needs:
            return self._needs[name]
        if name in self.basic:
            out = {name: 1}
        elif name in self.derived:
            out = {}
            expr = self.derived[name]["expr"]
            accum = set(_ACCUM.findall(expr))
            for tok in set(_TOKEN.findall(expr)):
                if tok == name:
                    continue
                if tok in self.basic or tok in self.derived:
                    for k, v in self.needs(tok).items():
                        out[k] = max(out.get(k, 0), v)
            for a in accum:
                if a in self.basic:
                    out[a] = 2
        else:
            out = {}
        self._needs[name] = out
        return out

    def is_trivial(self, name: str) -> bool:
        """A derived counter that only reduces one basic counter over its instances
        (X_sum = reduce(X,sum)): the per-instance values of X already say that."""
        d = self.derived.get(name)
        return bool(d) and bool(re.fullmatch(r"reduce\(\s*\w+\s*,\s*(sum|max|min|avr)\s*\)", d["expr"]))

    def is_constant(self, name: str) -> bool:
        d = self.derived.get(name)
        return bool(d) and not self.needs(name)

    def stream_capable(self) -> list[str]:
        """Counters the thread trace can carry as a time series: the SQ's own events. The SQC_*
        events (instruction / scalar data cache) are SQ block events too, but a trace asked to
        carry them comes back without a counter stream (measured on gfx942)."""
        return sorted(
            n for n, b in self.basic.items() if b["block"] == "SQ" and not n.startswith(("SQ_ACCUM_PREV", "SQC_"))
        )

    def select(self, what: str) -> list[str]:
        """Counter names for a --pmc choice: all / core / none / a comma list."""
        what = (what or "all").strip()
        if what == "none":
            return []
        metrics = [n for n in self.derived if not self.is_trivial(n) and not self.is_constant(n)]
        if what == "all":
            basics = [n for n in self.basic if not n.startswith("SQ_ACCUM_PREV")]
            return sorted(metrics) + sorted(basics, key=lambda n: (self.basic[n]["block"], self.basic[n]["event"]))
        if what == "core":
            want = set(CORE_BASIC) & set(self.basic)
            return sorted(metrics) + sorted(want, key=lambda n: (self.basic[n]["block"], self.basic[n]["event"]))
        names = [n.strip() for n in what.replace(" ", ",").split(",") if n.strip()]
        unknown = [n for n in names if n not in self.basic and n not in self.derived]
        if unknown:
            raise SystemExit(f"kperf: unknown counters: {', '.join(unknown)} (./kperf.sh counters lists them all)")
        return names


# A two-or-three-pass selection: the instruction mix, activity / wait cycles, LDS, MFMA and the
# cache hit / miss and memory-interface counts.
CORE_BASIC = [
    "GRBM_COUNT",
    "GRBM_GUI_ACTIVE",
    "SQ_WAVES",
    "SQ_BUSY_CYCLES",
    "SQ_BUSY_CU_CYCLES",
    "SQ_WAVE_CYCLES",
    "SQ_INSTS",
    "SQ_INSTS_VALU",
    "SQ_INSTS_MFMA",
    "SQ_INSTS_VMEM_RD",
    "SQ_INSTS_VMEM_WR",
    "SQ_INSTS_LDS",
    "SQ_INSTS_SALU",
    "SQ_INSTS_SMEM",
    "SQ_INSTS_BRANCH",
    "SQ_VALU_MFMA_BUSY_CYCLES",
    "SQ_WAIT_ANY",
    "SQ_WAIT_INST_ANY",
    "SQ_WAIT_INST_LDS",
    "SQ_ACTIVE_INST_ANY",
    "SQ_ACTIVE_INST_VALU",
    "SQ_ACTIVE_INST_LDS",
    "SQ_ACTIVE_INST_VMEM",
    "SQ_ACTIVE_INST_SCA",
    "SQ_ACTIVE_INST_MISC",
    "SQ_LDS_BANK_CONFLICT",
    "SQ_LDS_IDX_ACTIVE",
    "SQ_INSTS_VALU_MFMA_MOPS_F16",
    "SQ_INSTS_VALU_MFMA_MOPS_BF16",
    "SQ_INSTS_VALU_MFMA_MOPS_F8",
    "SQ_INSTS_VALU_MFMA_MOPS_I8",
    "TCC_HIT",
    "TCC_MISS",
    "TCC_REQ",
    "TCC_EA0_RDREQ",
    "TCC_EA0_RDREQ_32B",
    "TCC_EA0_WRREQ",
    "TCC_EA0_WRREQ_64B",
    "TCP_TCC_READ_REQ",
    "TCP_TCC_WRITE_REQ",
    "TCP_TOTAL_CACHE_ACCESSES",
    "TCP_PENDING_STALL_CYCLES",
    "TA_BUFFER_READ_WAVEFRONTS",
    "TA_BUFFER_WRITE_WAVEFRONTS",
    "TD_LOAD_WAVEFRONT",
    "TD_STORE_WAVEFRONT",
]


# ---------------------------------------------------------------------------------------------
# Packing counters into passes
# ---------------------------------------------------------------------------------------------
def plan(cat: Catalog, wanted: list[str], limits: dict[str, int] | None = None) -> list[list[str]]:
    """Passes (lists of counter names to give rocprofv3 --pmc) that together cover `wanted`.

    First fit, the counters that need the most registers first. A basic counter that a derived
    metric of the pass already holds costs nothing more."""
    limits = {**BLOCK_LIMITS, **(limits or {})}
    order = sorted(dict.fromkeys(wanted), key=lambda n: (-sum(cat.needs(n).values()), n not in cat.derived))
    passes: list[dict] = []  # {"names": [...], "held": {basic: registers}}

    def fits(p, need):
        used: dict[str, int] = {}
        held = dict(p["held"])
        for k, v in need.items():
            held[k] = max(held.get(k, 0), v)
        for k, v in held.items():
            b = cat.basic[k]["block"]
            used[b] = used.get(b, 0) + v
        return all(used[b] <= limits.get(b, 2) for b in used), held

    for name in order:
        need = cat.needs(name)
        if not need:  # a constant: rides along with the first pass
            if not passes:
                passes.append({"names": [], "held": {}})
            passes[0]["names"].append(name)
            continue
        for p in passes:
            ok, held = fits(p, need)
            if ok:
                p["names"].append(name)
                p["held"] = held
                break
        else:
            ok, held = fits({"held": {}}, need)
            if not ok:
                raise SystemExit(f"kperf: counter {name} needs more registers than one pass allows: {need}")
            passes.append({"names": [name], "held": held})
    return [p["names"] for p in passes if p["names"]]


def _check_cache(cfg: Config) -> Path:
    return cfg.state / "pmc_check.json"


def pmc_check(cfg: Config, names: list[str], env: dict, cache: dict | None = None) -> bool:
    """Can rocprofv3 collect these counters in one pass? (rocprofv3-avail pmc-check; cached)."""
    key = hashlib.sha1(
        (cfg.rocm_version() + "|" + ",".join(sorted(names))).encode(), usedforsecurity=False
    ).hexdigest()[:20]
    if cache is not None and key in cache:
        return cache[key]
    try:
        r = subprocess.run(
            [str(cfg.avail), "pmc-check", *names], capture_output=True, text=True, env=env, timeout=300
        )  # nosec B603  # absolute path from config; names validated against the catalog
        text = r.stdout + r.stderr
        ok = "can be collected together" in text and "Fatal error" not in text
    except (OSError, subprocess.SubprocessError):
        ok = False
    if cache is not None:
        cache[key] = ok
    return ok


def checked_plan(
    cfg: Config, cat: Catalog, wanted: list[str], env: dict, log=print
) -> tuple[list[list[str]], list[str]]:
    """plan(), every pass verified with pmc-check; a pass that fails is split in two until it
    checks. Returns (passes, counters that cannot be collected at all)."""
    try:
        cache = json.loads(_check_cache(cfg).read_text())
    except (OSError, ValueError):
        cache = {}
    before = len(cache)
    todo = plan(cat, wanted)
    good: list[list[str]] = []
    dropped: list[str] = []
    while todo:
        names = todo.pop(0)
        if pmc_check(cfg, names, env, cache):
            good.append(names)
        elif len(names) == 1:
            dropped.append(names[0])
        else:
            half = len(names) // 2
            todo = [names[:half], names[half:]] + todo
    if len(cache) != before:
        cfg.state.mkdir(parents=True, exist_ok=True)
        _check_cache(cfg).write_text(json.dumps(cache))
    if dropped:
        log(f"    pmc-check rejected these counters, skipped: {', '.join(dropped)}")
    return good, dropped


def stream_sets(cat: Catalog, what: str) -> list[list[str]]:
    """Counter sets for thread-trace runs. The first one rides on the timeline's own trace;
    every further one costs another traced run. what: default / all / none / a comma list."""
    what = (what or "default").strip()
    if what == "none":
        return []
    capable = cat.stream_capable()
    first = [n for n in ACTIVITY_SET if n in capable]
    if what == "default":
        return [first]
    if what == "all":
        rest = [n for n in capable if n not in first]
    else:
        names = [n.strip() for n in what.replace(" ", ",").split(",") if n.strip()]
        bad = [n for n in names if n not in capable]
        if bad:
            raise SystemExit(
                f"kperf: these counters cannot go into the thread-trace counter stream (only SQ block events are supported): {', '.join(bad)}"
            )
        rest = [n for n in names if n not in first]
    return [first] + [rest[i : i + STREAM_PER_RUN] for i in range(0, len(rest), STREAM_PER_RUN)]


# ---------------------------------------------------------------------------------------------
# Reading rocprofv3's counter output
# ---------------------------------------------------------------------------------------------
def read_csv(path: Path) -> list[dict]:
    """<out>_counter_collection.csv: one row per (dispatch, counter)."""
    rows = []
    try:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    rows.append(
                        {
                            "dispatch": int(r["Dispatch_Id"]),
                            "kernel": r["Kernel_Name"],
                            "name": r["Counter_Name"],
                            "value": float(r["Counter_Value"]),
                        }
                    )
                except (KeyError, ValueError):
                    continue
    except OSError:
        pass
    return rows


def read_json_instances(path: Path) -> dict[int, dict[str, dict]]:
    """<out>_results.json: {dispatch id: {counter name: {"dims": "XCC×4", "values": [...]}}}.
    One value per hardware instance of the counter (an XCC, a shader engine, an L2 channel...),
    in rocprofv3's instance order."""
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    out: dict[int, dict[str, dict]] = {}
    for tool in doc.get("rocprofiler-sdk-tool", []):
        by_id = {}
        for c in tool.get("counters", []):
            dims = "×".join(
                f"{d['name'].replace('DIMENSION_', '')}{d['instance_size']}"
                for d in c.get("dimensions", [])
                if d.get("instance_size", 1) > 1
            )
            by_id[c["id"]["handle"]] = (c["name"], dims)
        for rec in tool.get("callback_records", {}).get("counter_collection", []):
            disp = rec.get("dispatch_data", {}).get("dispatch_info", {}).get("dispatch_id")
            if disp is None:
                continue
            per = out.setdefault(int(disp), {})
            for r in rec.get("records", []):
                name, dims = by_id.get(r["counter_id"]["handle"], (None, ""))
                if name is None:
                    continue
                per.setdefault(name, {"dims": dims, "values": []})["values"].append(r["value"])
    return out


def save_instances(pass_dir: Path) -> bool:
    """rocprofv3's out_results.json of a counter pass is ~4 MB (it lists every kernel symbol of
    the process); what the report needs from it - the per-instance counter values - is written
    to <pass>/counters.json and the big file is removed. The pass's csv files stay as they are."""
    src = pass_dir / "out" / "out_results.json"
    if not src.is_file():
        return False
    inst = read_json_instances(src)
    if not inst:
        return False
    (pass_dir / "counters.json").write_text(json.dumps({str(k): v for k, v in inst.items()}, separators=(",", ":")))
    src.unlink()
    return True


def load_instances(pass_dir: Path) -> dict[int, dict[str, dict]]:
    try:
        doc = json.loads((pass_dir / "counters.json").read_text())
        return {int(k): v for k, v in doc.items()}
    except (OSError, ValueError):
        return read_json_instances(pass_dir / "out" / "out_results.json")


def kernel_trace(path: Path) -> list[dict]:
    """<out>_kernel_trace.csv: every dispatch of the run, in dispatch order."""
    rows = []
    try:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    rows.append(
                        {
                            "dispatch": int(r["Dispatch_Id"]),
                            "kernel_id": int(r["Kernel_Id"]),
                            "kernel": r["Kernel_Name"],
                            "start_ns": int(r["Start_Timestamp"]),
                            "end_ns": int(r["End_Timestamp"]),
                            "agent": r.get("Agent_Id", ""),
                            "queue": int(r.get("Queue_Id") or 0),
                            "lds": int(r.get("LDS_Block_Size") or 0),
                            "scratch": int(r.get("Scratch_Size") or 0),
                            "vgpr": int(r.get("VGPR_Count") or 0),
                            "accum_vgpr": int(r.get("Accum_VGPR_Count") or 0),
                            "sgpr": int(r.get("SGPR_Count") or 0),
                            "wg": [int(r.get(f"Workgroup_Size_{a}") or 1) for a in "XYZ"],
                            "grid": [int(r.get(f"Grid_Size_{a}") or 1) for a in "XYZ"],
                        }
                    )
                except (KeyError, ValueError):
                    continue
    except OSError:
        pass
    rows.sort(key=lambda r: r["dispatch"])
    return rows
