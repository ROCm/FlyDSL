"""The GPUs of this machine, their hierarchy, and which one a run should use.

    GPU  ->  XCC  ->  SE (shader engine)  ->  CU (compute unit)  ->  SIMD  ->  wave slot

Everything comes from the kernel driver's topology (/sys/class/kfd/kfd/topology/nodes/<n>),
the same source rocprofv3 writes into its *_agent_info.csv:
    num_xcc                                   XCCs (dies) of the device
    array_count / simd_arrays_per_engine      shader engines over all XCCs
    simd_count / simd_per_cu                  active compute units
    cu_per_simd_array                         CU positions of a shader engine (not all populated)
    max_waves_per_simd                        wave slots of a SIMD

Which CU ids of a shader engine are populated is not in the topology: gfx942 has 5 active CUs
per SE out of 10 positions, and the ids differ between SEs (SE0: 0-4, SE1: 0-3 and 5, ...).
The thread trace's occupancy records name the CU of every wave, so the ids are learned from
the traces themselves and remembered in state/hardware.json (learn_cus).

A thread trace is always taken on one GPU; `pick_gpu` chooses the idlest one (the machine is
shared), as ROCR_VISIBLE_DEVICES index = position among the GPU nodes of the topology.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .config import Config

KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
FORMAT = 1


def _props(path: Path) -> dict:
    out = {}
    try:
        for line in path.read_text().splitlines():
            k, _, v = line.partition(" ")
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    except OSError:
        pass
    return out


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def arch_name(gfx_target_version: int) -> str:
    """90402 -> gfx942, 90500 -> gfx950, 120500 -> gfx1250."""
    major, minor, step = gfx_target_version // 10000, gfx_target_version // 100 % 100, gfx_target_version % 100
    return f"gfx{major}{minor:x}{step:x}"


def gpus() -> list[dict]:
    """Every GPU node of the KFD topology, in ROCR enumeration order."""
    out = []
    nodes = (
        sorted((p for p in KFD_NODES.glob("[0-9]*") if p.is_dir()), key=lambda p: int(p.name))
        if KFD_NODES.is_dir()
        else []
    )
    for node in nodes:
        gpu_id = _read(node / "gpu_id")
        p = _props(node / "properties")
        if not gpu_id or gpu_id == "0" or not p.get("simd_count"):
            continue
        drm = Path(f"/sys/class/drm/renderD{p.get('drm_render_minor')}/device")
        loc = p.get("location_id", 0)
        se_total = p.get("array_count", 0) // max(p.get("simd_arrays_per_engine", 1), 1)
        cus = p.get("simd_count", 0) // max(p.get("simd_per_cu", 1), 1)
        xcc = max(p.get("num_xcc", 1), 1)
        out.append(
            {
                "index": len(out),  # ROCR_VISIBLE_DEVICES index
                "node": int(node.name),  # rocprofv3's "Agent <node>"
                "gpu_id": int(gpu_id),  # rocprofv3's ui_output_agent_<gpu_id>_...
                "arch": arch_name(p.get("gfx_target_version", 0)),
                "name": _read(drm / "product_name") or _read(node / "name"),
                "bdf": f"{p.get('domain', 0):04x}:{loc >> 8 & 0xff:02x}:{loc >> 3 & 0x1f:02x}.{loc & 7}",
                "drm": str(drm),
                "partition": _read(drm / "current_compute_partition"),
                "levels": {
                    "xcc": xcc,
                    "se": se_total,  # over all XCCs
                    "se_per_xcc": se_total // xcc if xcc else se_total,
                    "cu": cus,  # active CUs of the device
                    "cu_per_se": cus // se_total if se_total else 0,  # active CUs of one SE
                    "cu_slots_per_se": p.get("cu_per_simd_array", 0),  # CU positions of one SE
                    "simd_per_cu": p.get("simd_per_cu", 0),
                    "wave_slots_per_simd": p.get("max_waves_per_simd", 0),
                    "wave_size": p.get("wave_front_size", 0),
                    "lds_kb": p.get("lds_size_in_kb", 0),
                    "max_clk_mhz": p.get("max_engine_clk_fcompute", 0),
                },
            }
        )
    return out


def load_of(gpu: dict) -> dict:
    """How busy a GPU is right now: {busy: %, vram_used: bytes, vram_total: bytes}."""
    drm = Path(gpu["drm"])

    def num(name):
        try:
            return int(_read(drm / name))
        except ValueError:
            return None

    return {
        "busy": num("gpu_busy_percent"),
        "vram_used": num("mem_info_vram_used"),
        "vram_total": num("mem_info_vram_total"),
    }


# An idle gfx942 GPU shows about 0.3 GB of VRAM in use (driver / firmware); anything that holds
# more than this is somebody's job.
IDLE_VRAM = 1 << 30
IDLE_BUSY = 5


def is_idle(load: dict) -> bool:
    return (load.get("vram_used") or 0) < IDLE_VRAM and (load.get("busy") or 0) <= IDLE_BUSY


def load_text(load: dict) -> str:
    return f"utilization {load.get('busy')}%, VRAM used {(load.get('vram_used') or 0) / 2**30:.1f} GB"


def pick_gpu(want: int | None = None) -> tuple[dict, dict, list[str]]:
    """(gpu, its load, remarks). Without `want`: an idle GPU (the machine is shared; another job
    on the same GPU takes compute units and memory bandwidth away and is counted by the
    device-wide performance counters), the highest-numbered one."""
    found = gpus()
    if not found:
        raise SystemExit("kperf: no GPU in /sys/class/kfd/kfd/topology (is the amdgpu driver loaded?)")
    remarks = []
    if want is not None:
        if not 0 <= want < len(found):
            raise SystemExit(f"kperf: --gpu {want}: this machine has GPUs 0..{len(found) - 1}")
        gpu = found[want]
    else:
        loads = [(load_of(g), g) for g in found]
        # idle first; among busy ones the least VRAM in use; ties: the highest index (other
        # people's scripts tend to take the first GPUs)
        gpu = min(
            loads, key=lambda lg: (not is_idle(lg[0]), lg[0]["vram_used"] or 0, lg[0]["busy"] or 0, -lg[1]["index"])
        )[1]
    load = load_of(gpu)
    if not is_idle(load):
        remarks.append(
            f"GPU {gpu['index']} is not idle ({load_text(load)}): other jobs compete with the profiled kernel for CUs and "
            "memory bandwidth, and the device-wide performance counters count them in too — timeline and counters are both affected."
        )
    return gpu, load, remarks


# ---------------------------------------------------------------------------------------------
# What the traces taught us: the populated CU ids of each shader engine
# ---------------------------------------------------------------------------------------------
def _cache_path(cfg: Config) -> Path:
    return cfg.state / "hardware.json"


def load_cache(cfg: Config) -> dict:
    try:
        doc = json.loads(_cache_path(cfg).read_text())
    except (OSError, ValueError):
        return {"format": FORMAT, "gpus": {}}
    if doc.get("format") != FORMAT:
        return {"format": FORMAT, "gpus": {}}
    return doc


def known_cus(cfg: Config, gpu: dict) -> dict[int, list[int]]:
    """{se: [cu ids seen with waves]} for this GPU, from earlier traces."""
    entry = load_cache(cfg)["gpus"].get(_key(gpu), {})
    return {int(se): cus for se, cus in entry.get("cus", {}).items()}


def _key(gpu: dict) -> str:
    # per device, not per model: which CU positions are populated may differ between chips
    return f"{gpu['arch']}:{gpu['bdf']}"


def learn_cus(cfg: Config, gpu: dict, seen: dict[int, set[int]]) -> None:
    """Add the (se, cu) pairs a trace's occupancy records showed to state/hardware.json."""
    if not seen:
        return
    doc = load_cache(cfg)
    entry = doc["gpus"].setdefault(_key(gpu), {"cus": {}})
    changed = False
    for se, cus in seen.items():
        old = set(entry["cus"].get(str(se), []))
        new = old | set(cus)
        if new != old:
            entry["cus"][str(se)] = sorted(new)
            changed = True
    if changed:
        entry["levels"] = gpu["levels"]
        entry["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cfg.state.mkdir(parents=True, exist_ok=True)
        _cache_path(cfg).write_text(json.dumps(doc, indent=1, sort_keys=True))


def describe(gpu: dict, cus: dict[int, list[int]] | None = None) -> str:
    lv = gpu["levels"]
    lines = [
        f"GPU {gpu['index']}: {gpu['name']} ({gpu['arch']})  PCI {gpu['bdf']}  KFD node {gpu['node']}  partition {gpu['partition'] or '?'}",
        f"  hierarchy: {lv['xcc']} XCC × {lv['se_per_xcc']} SE × {lv['cu_per_se']} CU ({lv['cu_per_se']} of {lv['cu_slots_per_se']} CU positions "
        f"enabled per SE) × {lv['simd_per_cu']} SIMD × {lv['wave_slots_per_simd']} wave slots",
        f"  {lv['se']} SEs, {lv['cu']} CUs, {lv['cu'] * lv['simd_per_cu']} SIMDs in total; wave = {lv['wave_size']} threads; "
        f"LDS {lv['lds_kb']} KB per CU; max SCLK {lv['max_clk_mhz']} MHz",
        f"  thread trace choices: SE 0..{lv['se'] - 1} (SE n sits on XCC n÷{lv['se_per_xcc']}), one target CU per SE, all 4 SIMDs of that CU captured at once",
    ]
    if cus:
        by_ids: dict[tuple, list[int]] = {}
        for se in sorted(cus):
            by_ids.setdefault(tuple(cus[se]), []).append(se)
        lines.append("  enabled CU ids per SE (learned from trace occupancy records):")
        for ids, ses in by_ids.items():
            lines.append(f"    SE {','.join(map(str, ses))}: CU {','.join(map(str, ids))}")
    return "\n".join(lines)
