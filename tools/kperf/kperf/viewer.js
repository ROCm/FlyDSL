"use strict";
/* ============================================================================================
   Data
   LINES[i] = [isa, vaddr, src, class id (-1: function header), fn index,
               matrix-pipeline clocks (0: not a matrix instruction / unknown),
               n-th line with this mnemonic in its function, how many there are,
               n-th line with exactly this text, how many there are,
               [register ids written], [register ids read]]
   run.views[v].key names the view's payload {tick, waves, bd}:
     wave = {simd, slot, n, wg, b, e, i, x, tl, cd}
       i   [dt, dur, stall, dline] per instruction, times in ticks; dt from the instruction before
           (the first from the wave's begin), dline = change of the code-line index (from 0)
       x   [instruction index, decoder category] where it is not the line's usual category
       tl  wave states: state + 8 * duration in ticks, from the wave's begin
       cd  counter-wait edges [d(wait index), wait index - awaited index] sorted by wait index
     bd    barrier edges [from wave, from instruction, to wave, to instruction]
   ============================================================================================ */
const DATA = JSON.parse(document.getElementById('kperf-data').textContent);
document.getElementById('kperf-data').textContent = '';
const CLS = DATA.classes, NCLS = CLS.length, LINES = DATA.code.lines, FNS = DATA.code.fns, REGS = DATA.code.regs, LCAT = DATA.code.cat;
const STATES = DATA.states, CATS = DATA.categories, META = DATA.meta;
const L_ISA = 0, L_ADDR = 1, L_SRC = 2, L_CLS = 3, L_FN = 4, L_X = 5, L_NTH = 6, L_CNT = 7, L_NTHS = 8, L_CNTS = 9, L_DEFS = 10, L_USES = 11;
const STATE_COLOR = ['#00000000', '#4a5160', '#2f9e55', '#d9a514', '#d2562b'];
const KIND_NAME = ['计数器等待', 'barrier', '寄存器', '前置阻塞'], KIND_CSS = ['kcnt', 'kbar', 'kreg', 'kgate'];
const KIND_COLOR = ['#ffe066', '#ff7df7', '#6fe3ff', '#ffffff'];
// which class wins a pixel of the merged per-SIMD strip (higher wins)
const PRI_KEY = {MATRIX: 10, LDS: 9, VMEM: 8, VALU: 6, SMEM: 5, SALU: 4, BRANCH: 3, MISC: 2, SYNC: 1, WAIT: 1};
const PRI = CLS.map(c => PRI_KEY[c.key] || 1);
const CLS_RGB = CLS.map(c => hexRgb(c.color));
const CLS_DIM = CLS_RGB.map(([r, g, b]) => `rgba(${r},${g},${b},0.30)`);
const CLS_TAIL = CLS_RGB.map(([r, g, b]) => `rgba(${r},${g},${b},0.62)`);
const CLS_TEXT = CLS_RGB.map(([r, g, b]) => (0.299 * r + 0.587 * g + 0.114 * b) > 150 ? '#111' : '#fff');
const CID = {}; CLS.forEach((c, i) => CID[c.key] = i);
const CG_STEP = 512, NK2 = NCLS * 2;      // the waves' coarse grid (see prep)
const GPU = META.gpu || {}, LV = GPU.levels || {};
const SE_PER_XCC = LV.se_per_xcc || 4;

function hexRgb(h) { const n = parseInt(h.slice(1), 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; }
function $(id) { return document.getElementById(id); }
function esc(s) { return String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c])); }
function fmt(n) { return (Math.round(n)).toLocaleString('en-US'); }
function fmtv(v) {            // a counter value: integers with separators, fractions with a few digits
  if (v == null || Number.isNaN(v)) return '–';
  if (Number.isInteger(v)) return v.toLocaleString('en-US');
  const a = Math.abs(v);
  return a >= 1000 ? v.toLocaleString('en-US', {maximumFractionDigits: 1}) : a >= 1 ? v.toFixed(3) : v.toPrecision(4);
}
function pct(a, b) { return b ? (100 * a / b).toFixed(1) + '%' : '–'; }
function mnem(isa) { const k = isa.indexOf(' '); return k < 0 ? isa : isa.slice(0, k); }
function srcShort(src) {
  if (!src) return '';
  const first = src.split(' -> ')[0], k = first.lastIndexOf('/');
  return first.slice(k + 1);
}
function fmtNs(ns) { const a = Math.abs(ns); return a >= 1e6 ? (ns / 1e6).toFixed(3) + ' ms' : a >= 1e3 ? (ns / 1e3).toFixed(2) + ' µs' : ns.toFixed(1) + ' ns'; }

/* ============================================================================================
   Payloads: the heavy per-view data, parsed (or fetched) when a view is first shown
   ============================================================================================ */
const PAYLOADS = {}, pendingPayload = {};
window.KPERF_PAYLOAD = (key, obj) => { PAYLOADS[key] = obj; (pendingPayload[key] || []).forEach(cb => cb(obj)); delete pendingPayload[key]; };
function withPayload(key, cb) {
  if (PAYLOADS[key]) { cb(PAYLOADS[key]); return; }
  const el = document.querySelector(`script.kperf-payload[data-key="${key}"]`);
  if (el) { PAYLOADS[key] = JSON.parse(el.textContent); el.textContent = ''; cb(PAYLOADS[key]); return; }
  if (pendingPayload[key]) { pendingPayload[key].push(cb); return; }
  pendingPayload[key] = [cb];
  toast('正在加载这个视图的数据…');
  const s = document.createElement('script');
  // codeql[js/xss-through-dom] report payload is generated locally by kperf; this only builds a relative path into the report's own data
  s.src = (DATA.external ? DATA.external.dir : 'report_data') + '/' + key + '.js'; dir and view key
  s.onerror = () => { delete pendingPayload[key]; toast('加载不到 ' + s.src + '：这个视图的数据在报告旁边的目录里，要和 report.html 放在一起'); };
  document.head.appendChild(s);
}

/* ============================================================================================
   Per-view derived data
   ============================================================================================ */
const EMPTY_PAYLOAD = {tick: 1, waves: [], bd: []};
function prepareKtrace(run, view) {
  const source = (view && view.ktrace) || run.ktrace || {};
  const events = (source.events || []).map((event, id) => {
    const start = Number(event.start), end = event.end == null ? null : Number(event.end);
    if (!Number.isFinite(start) || (end != null && !Number.isFinite(end))) return null;
    return {...event, id, start, end: end == null ? null : Math.max(start, end)};
  }).filter(Boolean).sort((a, b) => a.start - b.start || a.id - b.id);
  let maxSpan = 0, last = run.end || 0;
  for (const event of events) {
    maxSpan = Math.max(maxSpan, (event.end || event.start) - event.start);
    last = Math.max(last, event.end == null ? event.start : event.end);
  }
  return {events, starts: events.map(e => e.start), maxSpan, last, note: source.note || (run.ktrace || {}).note || ''};
}
function prep(run, vi, payload) {
  run._p = run._p || {};
  if (run._p[vi]) return run._p[vi];
  const tick = payload.tick || 1;
  const waves = payload.waves.map((w, wi) => {
    const n = w.i.length / 4;
    const T = new Int32Array(n), D = new Int32Array(n), S = new Int32Array(n), E = new Int32Array(n), L = new Int32Array(n);
    const C = new Uint8Array(n), K = new Uint8Array(n), lane = new Uint8Array(n), nlc = new Uint8Array(n).fill(1), B = new Uint8Array(n);
    let maxDur = 1, t = w.b, li = 0;
    const cnt = new Array(NCLS).fill(0);
    for (let i = 0; i < n; i++) {
      t += w.i[4 * i] * tick; li += w.i[4 * i + 3];
      T[i] = t; D[i] = Math.max(w.i[4 * i + 1] * tick, 1); S[i] = Math.min(w.i[4 * i + 2] * tick, D[i]); L[i] = li;
      const ln = li >= 0 ? LINES[li] : null;
      const c = ln ? ln[L_CLS] : CID.MISC;
      C[i] = c < 0 ? CID.MISC : c;
      K[i] = li >= 0 ? LCAT[li] : 0;
      const x = ln ? ln[L_X] : 0;
      E[i] = x ? S[i] + Math.max(D[i] - S[i], x) : D[i];
      B[i] = (C[i] === CID.WAIT || C[i] === CID.SYNC || (S[i] >= D[i] && D[i] > tick)) ? 1 : 0;
      cnt[C[i]]++;
      if (E[i] > maxDur) maxDur = E[i];
    }
    // Vertical slot of an instruction inside its row. The interval that takes room is the whole
    // instruction for a blocking wait (s_waitcnt, s_barrier, s_nop: the wave does nothing else
    // meanwhile) and the execution part for everything else (its stall, the time before it could
    // issue, overlaps the instruction before and is drawn as a thin underline). Intervals that
    // overlap form a cluster and share the row height between them.
    // A matrix instruction's execution part is its pass through the matrix pipeline, which
    // outlasts the issue of the instructions after it. A cluster with matrix instructions is
    // therefore laid out in fixed tracks: the top one is the wave's work in the matrix pipeline,
    // the one below is what it issues meanwhile.
    const lay = (from, to, matrix) => {
      let laneEnd = [], lanes = 1;
      for (let i = from; i < to; i++) {
        const a = B[i] ? T[i] : T[i] + S[i], b = Math.max(T[i] + E[i], a + 1);
        let k = matrix && C[i] !== CID.MATRIX ? 1 : 0;
        if (!(matrix && C[i] === CID.MATRIX)) { while (k < laneEnd.length && laneEnd[k] > a) k++; if (k > 2) k = 2; }
        lane[i] = k; laneEnd[k] = Math.max(laneEnd[k] || -1e18, b);
        if (matrix && k === 0) lanes = Math.max(lanes, 2);
        if (k + 1 > lanes) lanes = k + 1;
      }
      for (let i = from; i < to; i++) nlc[i] = lanes;
    };
    let clusterStart = 0, clusterEnd = -1e18, clusterMatrix = false;
    for (let i = 0; i < n; i++) {
      const a = B[i] ? T[i] : T[i] + S[i], b = Math.max(T[i] + E[i], a + 1);
      if (a >= clusterEnd) { lay(clusterStart, i, clusterMatrix); clusterStart = i; clusterMatrix = false; }
      if (C[i] === CID.MATRIX && E[i] > D[i]) clusterMatrix = true;
      if (b > clusterEnd) clusterEnd = b;
    }
    lay(clusterStart, n, clusterMatrix);
    for (let k = 0; k < w.x.length; k += 2) K[w.x[k]] = w.x[k + 1];
    const tl = w.tl, ns = tl.length, ST = new Int32Array(ns + 1), SV = new Uint8Array(ns);
    let ts = w.b;
    for (let i = 0; i < ns; i++) { ST[i] = ts; SV[i] = tl[i] & 7; ts += (tl[i] >> 3) * tick; }
    ST[ns] = ts;
    let end = w.e;
    if (n && T[n - 1] + E[n - 1] > end) end = T[n - 1] + E[n - 1];
    // coarse grid for the zoomed-out view: per CG_STEP clocks of the wave, the clocks each class
    // spends executing (index class) and blocked (index NCLS + class)
    const nb = Math.max(1, Math.ceil((end - w.b) / CG_STEP)), G = new Float32Array(nb * NK2);
    const put = (a, b, k) => {
      if (b <= a) return;
      let b0 = Math.floor((a - w.b) / CG_STEP), b1 = Math.min(nb - 1, Math.floor((b - w.b) / CG_STEP));
      if (b0 < 0) b0 = 0;
      if (b0 >= b1) { G[b1 * NK2 + k] += b - a; return; }
      G[b0 * NK2 + k] += w.b + (b0 + 1) * CG_STEP - a;
      for (let x = b0 + 1; x < b1; x++) G[x * NK2 + k] += CG_STEP;
      G[b1 * NK2 + k] += b - (w.b + b1 * CG_STEP);
    };
    for (let i = 0; i < n; i++) {
      if (B[i]) { put(T[i], T[i] + S[i], NCLS + C[i]); if (E[i] > S[i]) put(T[i] + S[i], T[i] + E[i], C[i]); }
      else put(T[i] + S[i], T[i] + E[i], C[i]);
    }
    return {i: wi, simd: w.simd, slot: w.slot, nth: w.n, wg: w.wg, swave: w.wi || 0, begin: w.b, end, n, T, D, S, E, L, C, K, B, lane, nlc, maxDur, ST, SV, cnt, marks: [], G, nb};
  });
  // groups: one per SIMD; inside, one row per wave slot (the waves of a slot follow each other)
  const gmap = new Map();
  waves.forEach(w => {
    if (!gmap.has(w.simd)) gmap.set(w.simd, {key: w.simd, simd: w.simd, waves: [], slots: new Map()});
    const g = gmap.get(w.simd);
    g.waves.push(w.i);
    if (!g.slots.has(w.slot)) g.slots.set(w.slot, []);
    g.slots.get(w.slot).push(w.i);
  });
  const groups = [...gmap.values()].sort((a, b) => a.simd - b.simd);
  groups.forEach((g, gi) => {
    g.label = 'SIMD ' + g.simd;
    g.slotList = [...g.slots.entries()].sort((a, b) => a[0] - b[0]).map(([slot, ws]) => ({slot, waves: ws.sort((a, b) => waves[a].begin - waves[b].begin)}));
    g.waves.forEach(wi => { waves[wi].group = gi; });
  });
  // per-line totals over the waves of this view, as rocprofv3 defines them:
  // hit = executions, latency = sum of durations, stall = sum of stalls, idle = gaps before
  const lcount = new Float64Array(LINES.length), lcyc = new Float64Array(LINES.length), lstall = new Float64Array(LINES.length), lidle = new Float64Array(LINES.length);
  let nIns = 0;
  waves.forEach(w => {
    let prevEnd = w.begin;
    for (let i = 0; i < w.n; i++) {
      const li = w.L[i];
      if (li >= 0) { lcount[li]++; lcyc[li] += w.D[i]; lstall[li] += w.S[i]; if (w.T[i] > prevEnd) lidle[li] += w.T[i] - prevEnd; }
      prevEnd = w.T[i] + w.D[i];
    }
    nIns += w.n;
  });
  // dependency edges: counter waits inside a wave, barrier hand-offs between waves
  let ne = payload.bd.length / 4;
  payload.waves.forEach(w => { ne += w.cd.length / 2; });
  const EF = new Int32Array(ne), EI = new Int32Array(ne), ET = new Int32Array(ne), EJ = new Int32Array(ne), EK = new Uint8Array(ne);
  let e = 0;
  payload.waves.forEach((w, wi) => {
    let wait = 0;
    for (let k = 0; k < w.cd.length; k += 2) { wait += w.cd[k]; EF[e] = wi; EI[e] = wait - w.cd[k + 1]; ET[e] = wi; EJ[e] = wait; EK[e] = 0; e++; }
  });
  for (let k = 0; k < payload.bd.length; k += 4) { EF[e] = payload.bd[k]; EI[e] = payload.bd[k + 1]; ET[e] = payload.bd[k + 2]; EJ[e] = payload.bd[k + 3]; EK[e] = 1; e++; }
  // sorted by the time the target is released, so that a frame only walks the edges near the view
  const order = new Int32Array(ne), tt = new Float64Array(ne);
  let maxLen = 0;
  for (let k = 0; k < ne; k++) {
    order[k] = k;
    const wt = waves[ET[k]], ws = waves[EF[k]];
    tt[k] = wt.T[EJ[k]] + wt.D[EJ[k]];
    const len = tt[k] - ws.T[EI[k]];
    if (len > maxLen) maxLen = len;
  }
  order.sort((a, b) => tt[a] - tt[b]);
  const ett = new Float64Array(ne); for (let k = 0; k < ne; k++) ett[k] = tt[order[k]];
  const inAdj = new Map(), outAdj = new Map();
  const key = (w, i) => w * 1048576 + i;
  for (let k = 0; k < ne; k++) {
    const ki = key(ET[k], EJ[k]), ko = key(EF[k], EI[k]);
    if (!inAdj.has(ki)) inAdj.set(ki, []); inAdj.get(ki).push(k);
    if (!outAdj.has(ko)) outAdj.set(ko, []); outAdj.get(ko).push(k);
  }
  let maxStall = 1; for (let i = 0; i < lstall.length; i++) if (lstall[i] > maxStall) maxStall = lstall[i];
  let maxCyc = 1; for (let i = 0; i < lcyc.length; i++) if (lcyc[i] > maxCyc) maxCyc = lcyc[i];
  const ktrace = prepareKtrace(run, run.views[vi]);
  const p = {waves, groups, lcount, lcyc, lstall, lidle, maxStall, maxCyc, nIns, tick, ktrace,
             edges: {n: ne, F: EF, I: EI, T: ET, J: EJ, K: EK, order, ett, maxLen}, inAdj, outAdj, key,
             tmax: Math.max(run.end || 0, ktrace.last), points: [], occCache: new Map()};
  run._p[vi] = p;
  return p;
}
// every execution of a code line in this view, in time order: [time, wave, instruction]
function occOf(li) {
  if (li < 0) return [];
  let a = P.occCache.get(li);
  if (a) return a;
  a = [];
  for (const w of P.waves) { const L = w.L; for (let i = 0; i < w.n; i++) if (L[i] === li) a.push([w.T[i], w.i, i]); }
  a.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  if (P.occCache.size > 40) P.occCache.clear();
  P.occCache.set(li, a);
  return a;
}

/* ============================================================================================
   State
   ============================================================================================ */
const st = {
  run: 0, view: 0, v0: 0, v1: 1,
  expand: true, showState: true, showStall: true, showText: true, wtag: true,
  dep: [true, true, false],
  clsOn: new Array(NCLS).fill(true),
  sel: null,            // {w, i}: one instruction instance
  selLine: -1, occK: -1,
  hover: null, cursorT: null,
  abs: false, ns: false,
  showKtrace: false, ktraceSelected: null, ktraceFilter: null, ktraceLabels: new Set(),
  tracks: [],           // counter tracks under the timeline: {name, cu}
  trackCus: null,       // CUs whose series are drawn (null: the traced CU)
  history: [],
  statView: false, statMode: 'plain',
};
let R, V, P;            // current run, its current view descriptor, the view's prepared data
let AXIS_H = 22;
const GW = 176, SUM_H = 20, WAVE_H = 24, STATE_H = 3, GROUP_GAP = 7, CNT_H = 46;
let rows = [];          // layout of the timeline canvas
let needDraw = false;

function setRun(idx, keepView, view, onReady) {
  const run = DATA.runs[idx], v = view || 0;
  const go = payload => {
    st.run = idx; st.view = v; R = run; V = run.views[v] || null; P = prep(run, v, payload);
    srcPane.file = null; srcPane.rendered = false; srcPane.ktraceSource = null;      // the heat column is computed per view, so switching views needs a re-render
    st.sel = null; st.selLine = -1; st.occK = -1; st.hover = null; st.ktraceSelected = null;
    st.ktraceFilter = null;
    st.ktraceLabels = new Set();
    ktraceMarkHits = [];
    renderMarks.ktraceLimit = 200;
    $('bKtrace').hidden = !P.ktrace.events.length;
    syncKtraceSwitch();
    buildPoints();
    if (!keepView) { st.v0 = vmin(); st.v1 = P.tmax + pad(); st.history = []; }
    buildHeader(); buildAsmRows(); renderAsm(true); renderTabs(); layout(); drawOverviewCache(); requestDraw(); syncInputs();
    if (onReady) onReady();
  };
  if (run.views[v]) withPayload(run.views[v].key, go); else go(EMPTY_PAYLOAD);
}
function pad() { return Math.max(4, Math.round(P.tmax * 0.01)); }
function vmin() { return -pad(); }
function nsOf(cyc) { return R.freq ? cyc * 1e9 / R.freq : null; }
function dispT(t) { return st.abs ? t + R.t0 : t; }
// a moment for the reader: cycles, or ns when the ns box is ticked
function tstr(t) { return st.ns && R.freq ? fmtNs(nsOf(t)) : fmt(dispT(t)); }
// a length
function dstr(d) { return fmt(d) + (R.freq ? ' cycles（' + fmtNs(nsOf(d)) + '）' : ' cycles'); }
function waveName(w) { return `${P.groups[w.group].label} · 槽 ${w.slot} · wave #${w.nth}`; }
// the slot number is the hardware wave slot; the wave index within a workgroup is the software one (verified with a probe kernel, see ITERATION.md)
// tg# is the launch order (0-based) of a software threadgroup (workgroup) on this CU, not the blockIdx in the grid — the trace has no blockIdx
function waveLong(w) {
  if (KPERF_I18N.lang === 'en') return `${P.groups[w.group].label} · slot ${w.slot} · wave #${w.nth} · slot occurrence #${w.nth} · tg#${w.wg} (threadblock #${w.wg} on this CU) · wave ${w.swave}`;
  return `${waveName(w)} · 本槽第 ${w.nth} 个 · tg#${w.wg}（本 CU 第 ${w.wg} 个启动的 threadgroup）的 wave ${w.swave}`;
}

/* ============================================================================================
   Header: kernel, launch, chips
   ============================================================================================ */
function matrixUtil() { return KPERF_FORMULAS.matrixUtil(P, CID.MATRIX); }
function buildHeader() {
  $('title').textContent = `${GPU.name || 'GPU'}（${GPU.arch || ''}）kernel 性能报告`;
  $('curRun').textContent = KPERF_I18N.lang === 'en' ? `${R.kernel} · launch #${R.iter}` : `${R.kernel}  第 ${R.iter} 次 launch`;
  const chips = [];
  if (V) chips.push(['trace', V.where, '时间线上显示的是哪个硬件位置上的 wave（XCC / SE / 目标 CU）。thread trace 对每个选中的 SE 逐条指令记录一个目标 CU；落点见右下“执行图”', 0]);
  if (R.ns != null) chips.push(['dispatch 用时', fmtNs(R.ns) + (R.ns_plain != null ? '（不挂采集 ' + fmtNs(R.ns_plain) + '）' : ''),
    'rocprofv3 kernel trace 的 End − Start。前一个数是做 thread trace 的那一遍，括号里是什么都不挂、只记 dispatch 的那一遍', 0]);
  if (R.freq) chips.push(['shader clock', (R.freq / 1e6).toFixed(1) + ' MHz', '由这次 trace 的两个 (shader clock, 实时钟) 采样点算出；1 cycle = ' + (1e9 / R.freq).toFixed(4) + ' ns', 0]);
  if (R.first_wave != null) chips.push(['wave 活动', fmt(R.last_wave_end - R.first_wave) + ' cycles', '从第一个 wave 启动到最后一个 wave 结束（被 trace 的 SE 上所有 CU 的占用记录）', 0]);
  chips.push(['wave', (V ? V.nwaves : 0) + ' / ' + fmt(R.waves_total), '被 trace 的 wave 数 / 这次 dispatch 的 wave 总数（grid ÷ workgroup × 每个 workgroup 的 wave 数）', 0]);
  const mu = matrixUtil();
  if (mu != null) chips.push(['MFMA 管线占用', (100 * mu).toFixed(1) + '%',
    '本视图，由 trace 推算：每个 SIMD 上 MFMA 的管线 cycles（发射成功时刻起，按指令表的周期数）÷（第一条 MFMA 开始 → 最后一条结束），4 个 SIMD 取平均。一个 SIMD 的 matrix 管线一次只跑一条，上限 100%', 1]);
  const pm = R.pmc || {};
  if (pm.MfmaUtil) chips.push(['MfmaUtil', pm.MfmaUtil.v.toFixed(2) + '%', 'rocprofv3 派生指标（整机、整个 dispatch）：' + ((((DATA.catalog || {}).MfmaUtil || {}).x) || 'MfmaUtil'), 0]);
  if (pm.OccupancyPercent) chips.push(['Occupancy', pm.OccupancyPercent.v.toFixed(2) + '%', 'rocprofv3 派生指标 OccupancyPercent：wave 槽占用占上限的百分比（整机、整个 dispatch）', 0]);
  $('chips').innerHTML = chips.map(c => `<span class="chip${c[3] ? ' src' : ''}" title="${esc(c[2])}">${esc(c[0])} <b>${esc(c[1])}</b></span>`).join('');
}

/* ============================================================================================
   Legend
   ============================================================================================ */
function buildLegend() {
  const el = $('legend'); el.innerHTML = '';
  CLS.forEach((c, i) => {
    const d = document.createElement('span');
    d.className = 'lg' + (st.clsOn[i] ? '' : ' off');
    d.innerHTML = `<i class="sw" style="background:${esc(c.color)}"></i>${esc(c.label)}`;
    d.title = '单击：显示/隐藏；双击：只看这一类';
    d.onclick = () => { st.clsOn[i] = !st.clsOn[i]; buildLegend(); drawOverviewCache(); requestDraw(); };
    d.ondblclick = () => {
      const solo = st.clsOn.every((v, j) => v === (j === i));
      st.clsOn = st.clsOn.map((_, j) => solo ? true : j === i); buildLegend(); drawOverviewCache(); requestDraw();
    };
    el.appendChild(d);
  });
  const h = document.createElement('span'); h.className = 'hint';
  h.textContent = '实色 = 发射 / 执行　半透明 = stall / 阻塞　MFMA 的淡色尾巴 = 在 matrix 管线里执行（指令表周期数）';
  h.title = '滚轮缩放，拖动平移，Shift+拖动框选 cycle 范围，单击色块选中指令；更多见右下“说明”';
  el.appendChild(h);
}

/* ============================================================================================
   Timeline layout and drawing
   ============================================================================================ */
const tl = $('tl'), ov = $('ov'), tlscroll = $('tlscroll');
let W = 800, H = 300, DPR = 1;

function layout() {
  rows = [];
  AXIS_H = P.points.length ? 40 : 22;          // the second row holds the mark names
  let y = AXIS_H + 4;
  P.groups.forEach((g, gi) => {
    rows.push({kind: 'sum', g: gi, y, h: SUM_H});
    y += SUM_H + 2;
    if (st.expand) {
      g.slotList.forEach(sl => {
        const h = WAVE_H + (st.showState ? STATE_H : 0);
        rows.push({kind: 'slot', g: gi, slot: sl.slot, waves: sl.waves, y, h: WAVE_H, sh: st.showState ? STATE_H : 0});
        y += h + 2;
      });
    }
    y += GROUP_GAP;
  });
  st.tracks.forEach(tr => { rows.push({kind: 'cnt', tr, y, h: CNT_H}); y += CNT_H + 6; });
  H = y + 6;
  for (const r of rows) {
    if (r.kind === 'slot') r.waves.forEach(wi => { P.waves[wi].row = r; });
    else if (r.kind === 'sum' && !st.expand) P.groups[r.g].waves.forEach(wi => { P.waves[wi].row = r; });
  }
  resizeCanvas();
}
function resizeCanvas() {
  DPR = window.devicePixelRatio || 1;
  W = tlscroll.clientWidth;
  tl.style.height = H + 'px';
  tl.width = Math.round(W * DPR); tl.height = Math.round(H * DPR);
  ov.width = Math.round(ov.clientWidth * DPR); ov.height = Math.round(ov.clientHeight * DPR);
}
function sc() { return (W - GW) / (st.v1 - st.v0); }
function X(t) { return GW + (t - st.v0) * sc(); }
function TofX(x) { return st.v0 + (x - GW) / sc(); }
function requestDraw() { if (!needDraw) { needDraw = true; requestAnimationFrame(() => { needDraw = false; draw(); }); } }
function lowerBound(a, v) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < v) lo = m + 1; else hi = m; } return lo; }
function rowOfWave(wi) { return P.waves[wi].row || null; }
function tickStep(span, px) {
  const raw = span / Math.max(px / 90, 1), p = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1e-9))));
  for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

function draw() {
  const ctx = tl.getContext('2d');
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#14171c'; ctx.fillRect(0, 0, W, H);
  const v0 = st.v0, v1 = st.v1;

  // ---- grid + axis: cycles, or ns when asked ----------------------------------------------------
  const unit = st.ns && R.freq ? 1e9 / R.freq : 1, off = st.abs && unit === 1 ? R.t0 : 0;
  let step = tickStep((v1 - v0) * unit, W - GW);
  if (unit === 1) step = Math.max(1, step);
  ctx.font = '11px ui-monospace, Menlo, Consolas, monospace'; ctx.textBaseline = 'middle';
  ctx.strokeStyle = '#232832'; ctx.fillStyle = '#8a93a2'; ctx.lineWidth = 1;
  for (let u = Math.ceil((v0 + off) * unit / step) * step; u <= (v1 + off) * unit; u += step) {
    const t = u / unit - off, x = Math.round(X(t)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, AXIS_H); ctx.lineTo(x, H); ctx.stroke();
    ctx.fillText(unit === 1 ? fmt(u) : fmtNs(u), x + 3, 11);
  }
  // run window marks: first wave start, last wave end
  ctx.strokeStyle = '#5a6577';
  [R.first_wave, R.last_wave_end].forEach(t => {
    if (t == null || t < v0 || t > v1) return;
    const x = Math.round(X(t)) + 0.5;
    ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(x, AXIS_H); ctx.lineTo(x, H); ctx.stroke(); ctx.setLineDash([]);
  });

  // ---- rows --------------------------------------------------------------------------------
  ctx.save(); ctx.beginPath(); ctx.rect(GW, AXIS_H, W - GW, H - AXIS_H); ctx.clip();
  for (const r of rows) {
    if (r.kind === 'sum') drawSummary(ctx, r);
    else if (r.kind === 'slot') drawSlot(ctx, r);
    else drawCounter(ctx, r);
  }
  drawDeps(ctx);
  drawKtrace(ctx);
  drawMarks(ctx);
  drawSelection(ctx);
  ctx.restore();
  drawMarkLabels(ctx);
  drawKtraceAxis(ctx);

  if (!P.waves.length) {
    ctx.fillStyle = '#ffe066'; ctx.font = '13px system-ui, sans-serif'; ctx.textBaseline = 'middle';
    ctx.fillText('这次 dispatch 没有被 trace 的 wave：目标 CU 上没有它的 workgroup', GW + 16, AXIS_H + 24);
    ctx.fillStyle = '#8a93a2';
    ctx.fillText('它的 wave 在哪些 CU 上，见右下“执行图”里的落点图；换 --cu / --se 再跑一次。', GW + 16, AXIS_H + 46);
  }
  // ---- gutter ------------------------------------------------------------------------------
  ctx.fillStyle = '#1b1f26'; ctx.fillRect(0, 0, GW, H);
  ctx.strokeStyle = '#2f3642'; ctx.beginPath(); ctx.moveTo(GW + 0.5, 0); ctx.lineTo(GW + 0.5, H); ctx.stroke();
  ctx.textBaseline = 'middle';
  for (const r of rows) {
    if (r.kind === 'sum') {
      const g = P.groups[r.g];
      ctx.fillStyle = '#fff'; ctx.font = '600 13px system-ui, sans-serif';
      ctx.fillText(g.label, 8, r.y + r.h / 2);
      ctx.fillStyle = '#8a93a2'; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'right';
      ctx.fillText(st.expand ? '合并（所有 wave）' : '合并 ' + g.waves.length + ' 个 wave', GW - 8, r.y + r.h / 2); ctx.textAlign = 'left';
    } else if (r.kind === 'slot') {
      const selHere = st.sel && P.waves[st.sel.w].group === r.g && P.waves[st.sel.w].slot === r.slot;
      ctx.fillStyle = selHere ? '#fff' : '#b5bdc9'; ctx.font = '12px system-ui, sans-serif';
      ctx.fillText(`   wave 槽 ${r.slot}`, 8, r.y + r.h / 2);
      ctx.fillStyle = '#8a93a2'; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'right';
      ctx.fillText('先后 ' + r.waves.length + ' 个 wave', GW - 8, r.y + r.h / 2); ctx.textAlign = 'left';
    } else {
      ctx.fillStyle = '#b5bdc9'; ctx.font = '11px ui-monospace, Menlo, monospace';
      const name = r.tr.name;
      ctx.fillText(name.length > 24 ? name.slice(0, 23) + '…' : name, 8, r.y + 9);
      ctx.fillStyle = '#8a93a2';
      ctx.fillText(`CU ${r.tr.cu} · max ` + (r.max != null ? fmt(r.max) : '–'), 8, r.y + 23);
      ctx.fillText('每 ' + (r.win || '?') + ' clk 一个点' + (r.other ? ' · 另一遍' : ''), 8, r.y + 37);
    }
  }
  ctx.fillStyle = '#1b1f26'; ctx.fillRect(0, 0, GW, AXIS_H);
  ctx.fillStyle = '#8a93a2'; ctx.font = '11px system-ui, sans-serif';
  ctx.fillText(unit !== 1 ? '时间 (trace 起点=0)' : st.abs ? 'shader clock' : 'cycle (trace 起点=0)', 8, 11);
  if (P.points.length) ctx.fillText('标记', 8, 30);

  // ---- cursor ------------------------------------------------------------------------------
  if (st.cursorT != null && st.cursorT >= v0 && st.cursorT <= v1) {
    const x = Math.round(X(st.cursorT)) + 0.5;
    ctx.strokeStyle = '#ffffff55'; ctx.beginPath(); ctx.moveTo(x, AXIS_H); ctx.lineTo(x, H); ctx.stroke();
  }
  if (drag && drag.mode === 'box') {
    const a = Math.min(drag.x0, drag.x1), b = Math.max(drag.x0, drag.x1);
    ctx.fillStyle = '#4da3ff33'; ctx.fillRect(a, AXIS_H, b - a, H - AXIS_H);
    ctx.strokeStyle = '#4da3ff'; ctx.strokeRect(a + 0.5, AXIS_H + 0.5, b - a, H - AXIS_H - 1);
  }
  drawOverview();
  $('viewinfo').textContent = `视窗 ${fmt(dispT(Math.round(v0)))} – ${fmt(dispT(Math.round(v1)))}  (${fmt(v1 - v0)} cycles` +
    (R.freq ? ' = ' + fmtNs(nsOf(v1 - v0)) : '') + ')' + (st.cursorT != null ? `   光标 ${fmt(dispT(Math.round(st.cursorT)))}` : '');
}

// vertical slot of instruction i of wave w in row r
function slot(w, i, r) {
  if (r.kind !== 'slot') return [r.y, r.h];
  const h = r.h / w.nlc[i];
  return [r.y + w.lane[i] * h, h - (w.nlc[i] > 1 ? 1 : 0)];
}
// several waves may occupy one slot in turn: at the start of each segment, label which software wave it is (tg#B·waveW;
// B is the workgroup's launch order on this CU, W is the software wave index within the workgroup)
function drawWaveTags(ctx, r) {
  if (!st.wtag) return;
  const v0 = st.v0, v1 = st.v1;
  ctx.save();
  ctx.beginPath(); ctx.rect(GW, r.y, W - GW, r.h); ctx.clip();
  ctx.font = '10px ui-monospace, Menlo, monospace';
  ctx.textBaseline = 'top';
  const selW = st.sel ? st.sel.w : -1;
  for (const wi of r.waves) {
    const w = P.waves[wi];
    if (w.end < v0 || w.begin > v1) continue;
    const x0 = X(w.begin), xb = Math.max(x0, GW), xe = Math.min(X(w.end), W);
    if (x0 >= GW) { ctx.fillStyle = '#737d8c'; ctx.fillRect(Math.round(x0), r.y, 1, r.h); }
    const label = (w.wg != null && w.swave != null) ? `tg#${w.wg}·wave${w.swave}` : `wave #${w.nth}`;
    const tw = Math.ceil(ctx.measureText(label).width) + 6;
    if (xe - xb < tw + 6) continue;
    ctx.fillStyle = 'rgba(10,12,16,0.82)';
    ctx.fillRect(xb + 2, r.y + 1, tw, 12);
    ctx.fillStyle = wi === selW ? '#ffd479' : '#c3cad5';
    ctx.fillText(label, xb + 5, r.y + 2);
  }
  ctx.restore();
}
function drawSlot(ctx, r) {
  ctx.fillStyle = '#191d24'; ctx.fillRect(GW, r.y, W - GW, r.h);
  const v0 = st.v0, v1 = st.v1, npx = Math.max(1, Math.floor(W - GW));
  let nIn = 0;
  for (const wi of r.waves) {
    const w = P.waves[wi];
    if (w.end < v0 || w.begin > v1) continue;
    nIn += lowerBound(w.T, v1) - lowerBound(w.T, v0 - w.maxDur);
  }
  r.coarse = nIn > 2 * npx;
  if (!r.coarse) {
    for (const wi of r.waves) {
      const w = P.waves[wi];
      if (w.end < v0 || w.begin > v1) continue;
      drawWave(ctx, r, w);
    }
    drawWaveTags(ctx, r);
    return;
  }
  // zoomed out: every column shows how the slot's time in it divides between the classes, stacked
  // in legend order (matrix on top, as when zoomed in), blocked time (waits, barriers) dimmed at
  // the bottom. Single instructions and their tracks show when zoomed in.
  const s = sc();
  for (const wi of r.waves) {
    const w = P.waves[wi];
    if (w.end < v0 || w.begin > v1) continue;
    const xb = X(w.begin), xe = X(w.end);
    ctx.fillStyle = '#20252e'; ctx.fillRect(xb, r.y, Math.max(xe - xb, 1), r.h);
  }
  const bins = Math.min(npx, 640), bw = (W - GW) / bins, sb = bins / (v1 - v0), NK = NK2;
  const acc = new Float32Array(bins * NK);
  const useGrid = (v1 - v0) / bins >= CG_STEP;
  if (useGrid) {
    for (const wi of r.waves) {
      const w = P.waves[wi];
      if (w.end < v0 || w.begin > v1) continue;
      const g = w.G, b0 = Math.max(0, Math.floor((v0 - w.begin) / CG_STEP)), b1 = Math.min(w.nb - 1, Math.floor((v1 - w.begin) / CG_STEP));
      for (let b = b0; b <= b1; b++) {
        const x = Math.floor((w.begin + (b + 0.5) * CG_STEP - v0) * sb);
        if (x < 0 || x >= bins) continue;
        const base = b * NK, ax = x * NK;
        for (let k = 0; k < NK; k++) { const v = g[base + k]; if (v > 0 && st.clsOn[k < NCLS ? k : k - NCLS] && (k < NCLS || st.showStall)) acc[ax + k] += v; }
      }
    }
  }
  const add = (a, b, k) => {
    if (a < v0) a = v0; if (b > v1) b = v1;
    if (b <= a) return;
    let x0 = Math.floor((a - v0) * sb), x1 = Math.min(bins - 1, Math.floor((b - v0) * sb));
    if (x0 === x1) { acc[x0 * NK + k] += b - a; return; }
    acc[x0 * NK + k] += (x0 + 1) / sb + v0 - a;
    for (let x = x0 + 1; x < x1; x++) acc[x * NK + k] += 1 / sb;
    acc[x1 * NK + k] += b - (x1 / sb + v0);
  };
  if (!useGrid) for (const wi of r.waves) {
    const w = P.waves[wi];
    if (w.end < v0 || w.begin > v1) continue;
    for (let i = lowerBound(w.T, v0 - w.maxDur); i < w.n && w.T[i] < v1; i++) {
      const c = w.C[i];
      if (!st.clsOn[c]) continue;
      const t = w.T[i];
      if (w.B[i]) { if (st.showStall) add(t, t + w.S[i], NCLS + c); if (w.E[i] > w.S[i]) add(t + w.S[i], t + w.E[i], c); }
      else add(t + w.S[i], t + w.E[i], c);
    }
  }
  const binSpan = 1 / sb;
  for (let x = 0; x < bins; x++) {
    let total = 0;
    for (let k = 0; k < NK; k++) total += acc[x * NK + k];
    if (total <= 0) continue;
    const scale = r.h / Math.max(total, binSpan);
    let y = r.y;
    for (let k = 0; k < NK; k++) {
      const v = acc[x * NK + k];
      if (v <= 0) continue;
      const hh = v * scale;
      if (hh >= 0.35) { ctx.fillStyle = k < NCLS ? CLS[k].color : CLS_DIM[k - NCLS]; ctx.fillRect(GW + x * bw, y, bw + 0.3, hh); }
      y += hh;
    }
  }
  ctx.fillStyle = '#586273';
  for (const wi of r.waves) { const w = P.waves[wi]; if (w.begin >= v0 && w.begin <= v1) ctx.fillRect(X(w.begin), r.y, 1, r.h); }
  drawWaveTags(ctx, r);
  if (r.sh) {
    const y = r.y + r.h, ns = Math.max(1, Math.floor(npx / 2)), pxw = (W - GW) / ns;      // one sample per two pixels
    let wk = 0, run = -1, runStart = 0;
    const flush = x => { if (run > 0) { ctx.fillStyle = STATE_COLOR[run] || '#444'; ctx.fillRect(GW + runStart * pxw, y, (x - runStart) * pxw, r.sh - 1); } };
    for (let x = 0; x < ns; x++) {
      const t = v0 + (x + 0.5) * pxw / s;
      while (wk < r.waves.length && P.waves[r.waves[wk]].end <= t) wk++;
      let sv = 0;
      if (wk < r.waves.length) {
        const w = P.waves[r.waves[wk]];
        if (t >= w.begin && w.SV.length) sv = w.SV[Math.min(w.SV.length - 1, Math.max(0, lowerBound(w.ST, t) - 1))];
      }
      if (sv !== run) { flush(x); run = sv; runStart = x; }
    }
    flush(ns);
  }
}
function drawWave(ctx, r, w) {
  const s = sc(), v0 = st.v0, v1 = st.v1;
  const xb = X(w.begin), xe = X(w.end);                      // wave lifetime
  ctx.fillStyle = '#20252e'; ctx.fillRect(xb, r.y, Math.max(xe - xb, 1), r.h);
  ctx.fillStyle = '#586273'; ctx.fillRect(xb, r.y, 1, r.h);
  const i0 = lowerBound(w.T, v0 - w.maxDur);
  ctx.textBaseline = 'middle';
  // pass 0: what the wave is blocked in (stall), pass 1: the matrix pipeline tails, pass 2: issue / execution
  for (let pass = 0; pass < 3; pass++) {
    for (let i = i0; i < w.n && w.T[i] < v1; i++) {
      const c = w.C[i];
      if (!st.clsOn[c]) continue;
      const t = w.T[i], d = w.D[i], sl = w.S[i], ex = w.E[i];
      if (t + ex < v0) continue;
      const x0 = GW + (t - v0) * s, x1 = GW + (t + d - v0) * s, xs = GW + (t + sl - v0) * s, xt = GW + (t + ex - v0) * s;
      const y = r.y + w.lane[i] * (r.h / w.nlc[i]), hh = r.h / w.nlc[i] - (w.nlc[i] > 1 ? 1 : 0);
      if (pass === 0) {
        if (sl <= 0 || !st.showStall) continue;
        ctx.fillStyle = CLS_DIM[c];
        if (w.B[i]) ctx.fillRect(x0, y, Math.max(xs - x0, 0.6), hh);            // blocked: a band
        else ctx.fillRect(x0, y + hh - 3, Math.max(xs - x0, 0.6), 3);            // waiting to issue: underline
        continue;
      }
      if (pass === 1) {
        if (ex > d) { ctx.fillStyle = CLS_TAIL[c]; ctx.fillRect(x1, y, Math.max(xt - x1, 0.5), hh); }
        continue;
      }
      ctx.fillStyle = CLS[c].color;
      ctx.fillRect(xs, y, Math.max(x1 - xs, 1), hh);
      if (st.showText && hh >= 8 && w.L[i] >= 0) {
        const exw = xt - xs, small = hh < 12;
        ctx.font = (small ? '9px' : '10px') + ' ui-monospace, Menlo, Consolas, monospace';
        const cw = small ? 5.5 : 6.1;
        if (exw > 40) {                                                           // label on the execution part
          const xa = Math.max(xs, GW), maxc = Math.floor((xt - xa - 5) / cw);
          if (maxc > 3) { const txt = LINES[w.L[i]][0]; ctx.fillStyle = CLS_TEXT[c]; ctx.fillText(txt.length > maxc ? txt.slice(0, maxc - 1) + '…' : txt, xa + 3, y + hh / 2); }
        } else if (w.B[i] && st.showStall && xs - x0 > 60) {                       // label on the blocked band
          const xa = Math.max(x0, GW), maxc = Math.floor((xs - xa - 6) / cw);
          if (maxc > 3) {
            const txt = LINES[w.L[i]][0] + '  · 阻塞 ' + fmt(sl);
            ctx.fillStyle = '#e8ecf2cc'; ctx.fillText(txt.length > maxc ? txt.slice(0, maxc - 1) + '…' : txt, xa + 3, y + hh / 2);
          }
        }
      }
    }
  }
  if (r.sh) {
    const y = r.y + r.h;                                       // state strip
    let k = Math.max(0, lowerBound(w.ST, v0) - 1);
    for (; k < w.SV.length && w.ST[k] < v1; k++) {
      const a = Math.max(w.ST[k], v0), b = Math.min(w.ST[k + 1], v1);
      if (b <= a) continue;
      ctx.fillStyle = STATE_COLOR[w.SV[k]] || '#444';
      ctx.fillRect(GW + (a - v0) * s, y, Math.max((b - a) * s, 0.5), r.sh - 1);
    }
  }
}

// merged strip of one SIMD: per pixel column the highest-priority class executing in any wave
function mergedColumns(g, v0, v1, npx) {
  const exec = new Int8Array(npx).fill(-1), stall = new Int8Array(npx).fill(-1);
  const s = npx / (v1 - v0);
  if ((v1 - v0) / npx >= CG_STEP) {
    for (const wi of g.waves) {
      const w = P.waves[wi];
      if (w.end < v0 || w.begin > v1) continue;
      const G = w.G, b0 = Math.max(0, Math.floor((v0 - w.begin) / CG_STEP)), b1 = Math.min(w.nb - 1, Math.floor((v1 - w.begin) / CG_STEP));
      for (let b = b0; b <= b1; b++) {
        const x = Math.floor((w.begin + (b + 0.5) * CG_STEP - v0) * s);
        if (x < 0 || x >= npx) continue;
        const base = b * NK2;
        for (let k = 0; k < NCLS; k++) {
          if (!st.clsOn[k]) continue;
          if (G[base + k] > 0 && (exec[x] < 0 || PRI[exec[x]] < PRI[k])) exec[x] = k;
          if (G[base + NCLS + k] > 0 && (stall[x] < 0 || PRI[stall[x]] < PRI[k])) stall[x] = k;
        }
      }
    }
    return [exec, stall];
  }
  for (const wi of g.waves) {
    const w = P.waves[wi];
    if (w.end < v0 || w.begin > v1) continue;
    let i = lowerBound(w.T, v0 - w.maxDur);
    for (; i < w.n && w.T[i] < v1; i++) {
      const c = w.C[i];
      if (!st.clsOn[c]) continue;
      const t = w.T[i], d = w.E[i], sl = w.S[i];
      if (t + d < v0) continue;
      const pe0 = Math.max(0, Math.floor((t + sl - v0) * s)), pe1 = Math.min(npx - 1, Math.max(pe0, Math.ceil((t + d - v0) * s) - 1));
      const p = PRI[c];
      for (let x = pe0; x <= pe1; x++) if (exec[x] < 0 || PRI[exec[x]] < p) exec[x] = c;
      if (sl > 0) {
        const ps0 = Math.max(0, Math.floor((t - v0) * s)), ps1 = Math.min(npx - 1, Math.ceil((t + sl - v0) * s) - 1);
        for (let x = ps0; x <= ps1; x++) if (stall[x] < 0 || PRI[stall[x]] < p) stall[x] = c;
      }
    }
  }
  return [exec, stall];
}
function paintColumns(ctx, exec, stall, x0, y, h, pxw) {
  const n = exec.length;
  let a = 0;
  while (a < n) {
    const e = exec[a], sv = e >= 0 ? -1 : stall[a];
    let b = a + 1;
    while (b < n && exec[b] === e && (e >= 0 ? true : stall[b] === sv)) b++;
    if (e >= 0) { ctx.fillStyle = CLS[e].color; ctx.fillRect(x0 + a * pxw, y, (b - a) * pxw, h); }
    else if (sv >= 0 && st.showStall) { ctx.fillStyle = CLS_DIM[sv]; ctx.fillRect(x0 + a * pxw, y, (b - a) * pxw, h); }
    a = b;
  }
}
function drawSummary(ctx, r) {
  const g = P.groups[r.g];
  ctx.fillStyle = '#0f1216'; ctx.fillRect(GW, r.y, W - GW, r.h);
  const npx = Math.max(1, Math.floor(W - GW));
  const [exec, stall] = mergedColumns(g, st.v0, st.v1, npx);
  paintColumns(ctx, exec, stall, GW, r.y, r.h, (W - GW) / npx);
  ctx.strokeStyle = '#3a4252'; ctx.strokeRect(GW + 0.5, r.y + 0.5, W - GW - 1, r.h - 1);
}

/* ---- counter tracks: the trace's own counter stream ------------------------------------------- */
// the series of counter `name` on CU `cu` of the shader engine on show: {t0, period, v, other}
function seriesOf(name, cu) {
  const se = V ? V.se : null;
  for (const s of R.series || []) {
    const j = s.names.indexOf(name);
    if (j < 0) continue;
    const bank = j >> 2, col = j & 3;
    const c = s.cus.find(x => x.cu === cu && x.bank === bank && (se == null || x.se === se));
    if (c) return {t0: c.t0, period: s.period, v: c.v[col], other: s.src !== 'att'};
  }
  return null;
}
function drawCounter(ctx, r) {
  const sr = seriesOf(r.tr.name, r.tr.cu), s = sc();
  ctx.fillStyle = '#191d24'; ctx.fillRect(GW, r.y, W - GW, r.h);
  if (!sr) {
    r.max = null;
    ctx.fillStyle = '#5b6470'; ctx.font = '11px system-ui, sans-serif'; ctx.textBaseline = 'middle';
    ctx.fillText('这个 CU 上全程为 0（trace 里没有它的采样）', GW + 10, r.y + r.h / 2);
    return;
  }
  const vals = sr.v, per = sr.period;
  let max = 0;
  for (let i = 0; i < vals.length; i++) if (vals[i] != null && vals[i] > max) max = vals[i];
  r.max = max; r.win = per; r.other = sr.other;
  if (max <= 0) return;
  // sample k counts the period that ends at t0 + k * period
  let k0 = Math.max(0, Math.floor((st.v0 - sr.t0) / per)), k1 = Math.min(vals.length - 1, Math.ceil((st.v1 - sr.t0) / per) + 1);
  const pxPer = per * s;
  ctx.fillStyle = '#4da3ff66'; ctx.strokeStyle = '#7fc0ff';
  if (pxPer >= 1) {
    for (let k = k0; k <= k1; k++) {
      if (vals[k] == null) continue;
      const x1 = X(sr.t0 + k * per), x0 = x1 - pxPer, h = (vals[k] / max) * (r.h - 4);
      ctx.fillRect(x0, r.y + r.h - h, pxPer, h);
      ctx.beginPath(); ctx.moveTo(x0, r.y + r.h - h + 0.5); ctx.lineTo(x1, r.y + r.h - h + 0.5); ctx.stroke();
      if (pxPer > 46) { ctx.fillStyle = '#d7dce4'; ctx.font = '10px ui-monospace, Menlo, monospace'; ctx.fillText(fmt(vals[k]), x0 + 3, r.y + r.h - Math.max(h, 12) + 7); ctx.fillStyle = '#4da3ff66'; }
    }
  } else {                       // more than one sample per pixel: the largest one of each column
    const npx = Math.floor(W - GW), col = new Float32Array(npx).fill(-1);
    for (let k = k0; k <= k1; k++) {
      if (vals[k] == null) continue;
      const x = Math.floor(X(sr.t0 + k * per) - GW);
      if (x >= 0 && x < npx && vals[k] > col[x]) col[x] = vals[k];
    }
    for (let x = 0; x < npx; x++) if (col[x] >= 0) { const h = (col[x] / max) * (r.h - 4); ctx.fillRect(GW + x, r.y + r.h - h, 1, h); }
  }
}

// The blocking waits right in front of instruction i of wave wi: it could only run after them.
// (The nearest wait within the previous 48 instructions, and the waits adjacent to it.)
function gatesOf(wi, i) {
  const w = P.waves[wi], out = [];
  let j = i - 1;
  const stop = Math.max(0, i - 48);
  while (j >= stop && !w.B[j]) j--;
  if (j < stop) return out;
  while (j >= 0 && w.B[j]) { out.push(j); j--; }
  return out;
}
/* ---- register def -> use, found on demand ------------------------------------------------------ */
const REG_SCAN = 30000;
function regEdges(wi, i) {
  // [[from instruction, to instruction, register id], ...] of instruction i: who last wrote what
  // it reads, and who reads what it writes (until the register is written again)
  const w = P.waves[wi], li = w.L[i], out = [];
  if (li < 0) return out;
  const uses = LINES[li][L_USES], defs = LINES[li][L_DEFS];
  let need = uses.slice();
  for (let j = i - 1, stop = Math.max(0, i - REG_SCAN); j >= stop && need.length; j--) {
    const lj = w.L[j]; if (lj < 0) continue;
    const dj = LINES[lj][L_DEFS];
    if (!dj.length) continue;
    const hit = need.filter(r => dj.includes(r));
    if (hit.length) { out.push([j, i, hit[0]]); need = need.filter(r => !dj.includes(r)); }
  }
  let live = defs.slice();
  for (let j = i + 1, stop = Math.min(w.n, i + REG_SCAN); j < stop && live.length; j++) {
    const lj = w.L[j]; if (lj < 0) continue;
    const uj = LINES[lj][L_USES], dj = LINES[lj][L_DEFS];
    const hit = live.filter(r => uj.includes(r));
    if (hit.length) out.push([i, j, hit[0]]);
    if (dj.length) live = live.filter(r => !dj.includes(r));
  }
  return out;
}
/* ---- marks --------------------------------------------------------------------------------- */
const MARK_K = '#00e5ff', MARK_H = '#ffb454', MARK_TRACE = '#bb86fc', MARK_TRACE_POINT = '#ffd166';
const MARK_KEY = 'kperf-marks:' + (META.run_dir || location.pathname);
function loadUserMarks() { try { return JSON.parse(localStorage.getItem(MARK_KEY) || '[]').filter(m => m.line >= 0 && m.line < LINES.length); } catch (e) { return []; } }
function saveUserMarks(ms) { try { localStorage.setItem(MARK_KEY, JSON.stringify(ms)); } catch (e) { /* private mode */ } }
let userMarks = loadUserMarks();
/* ---- time base: what 0 is, where the host launch falls, and where wave 0's instruction 0 is --
   the host-side start/end are rocprofv3 ns timestamps (system clock), while the trace runs on the
   SE's shader clock; the two share no common reference point in the data (the 100 MHz counter in
   realtime.json is another epoch — the measured offset drifts between 63.44–63.87 s across runs),
   so the host launch moment can only be given as an interval, not a point.
   how the interval is derived: the length of this host segment is fixed (duration × measured shader
   clock frequency), and it must entirely cover [first wave start, last wave end] — so the launch
   moment falls within [last wave end − segment length, first wave start]. */
function origins() { return KPERF_FORMULAS.origins(P, R); }
function originRows() {
  const o = origins(), rows = [];
  const C = t => `<span class="mono">${fmt(dispT(Math.round(t)))}</span>`;
  rows.push(['<b>0</b>', C(0), 'rocprofv3 给这个 SE 打的第一个「shader clock ↔ 实时钟」采样点，' +
    '也是 trace 里最早的可观测时刻' + (R.t0 ? `（原始 shader clock ${fmt(R.t0)}；勾“绝对时钟”就按原值显示）` : '')]);
  if (o.host) {
    rows.push(['host 发射 kernel', `${C(o.host.lo)} – ${C(o.host.hi)}`,
      `只能给区间，宽 ${dstr(o.host.hi - o.host.lo)}：host 的时间戳是系统 ns 时钟，和 shader clock 在数据里没有共同参考点。` +
      `这一段的长度是确定的（用时 ${fmtNs(o.host.ns)} × ${(R.freq / 1e6).toFixed(1)} MHz = ${fmt(o.host.cycles)} cycles），` +
      `而它必须把所有 wave 包住，于是发射时刻卡在这个区间里` + partialSeNote()]);
  }
  if (R.first_wave != null) rows.push(['第一个 wave 启动', C(R.first_wave), '占用记录里最早的 wave start（被 trace 的 SE 的所有 CU）']);
  if (o.w0) {
    rows.push([`wave 0 的第 0 条指令`, C(o.w0.t),
      `${esc(waveLong(o.w0.w))}${o.w0.named ? '' : '（这次没还原出软件下标，取的是最早启动的 wave）'}` +
      `（workgroup 的下标是按启动顺序编的，不是 grid 里的 blockIdx —— 那个 trace 里拿不到）；` +
      `它所在的 wave 在 ${fmt(dispT(o.w0.begin))} 启动，${fmt(o.w0.t - o.w0.begin)} cycles 后发出第一条指令` +
      (o.w0.exec !== o.w0.t ? `；这条指令 stall ${fmt(o.w0.exec - o.w0.t)} cycles 后才真的执行` : '')]);
  }
  if (R.last_wave_end) rows.push(['最后一个 wave 结束', C(R.last_wave_end), '占用记录里最晚的 wave end']);
  if (o.host) rows.push(['host 认为 kernel 结束', `${C(o.host.endLo)} – ${C(o.host.endHi)}`, '同上，区间的宽度一样']);
  return rows;
}
// when only some SEs are traced, other SEs may have earlier-started / later-ended waves, so the real interval is wider than computed here
function partialSeNote() {
  const nse = new Set((R.placement || []).map(c => c.se)).size, all = LV.se || nse;
  return (nse && all && nse < all)
    ? `。注意这次只 trace 了 ${nse}/${all} 个 SE，别的 SE 上可能有更早启动 / 更晚结束的 wave，真实区间只会比这更宽`
    : '';
}
function originHtml() {
  const rows = originRows();
  if (rows.length < 2) return '';
  return `<h3 style="margin-top:12px">时间基准 <span class="dim">（都在同一条轴上，可以是负数）</span></h3>` +
    '<table class="t"><tr><th>事件</th><th class="r">cycle</th><th>怎么来的</th></tr>' +
    rows.map(r => `<tr><td>${r[0]}</td><td class="r">${r[1]}</td><td class="dim">${r[2]}</td></tr>`).join('') + '</table>';
}

function buildPoints() {
  // run-level points (from rocprofv3's records) and the user's marks on code lines
  const pts = [];
  P.waves.forEach(w => { w.marks = []; });
  if (R.first_wave != null) pts.push({kind: 'host', name: '第一个 wave 启动', t: R.first_wave, tLast: R.first_wave, note: '占用记录里最早的 wave start（被 trace 的 SE 的所有 CU）'});
  if (R.last_wave_end) pts.push({kind: 'host', name: '最后一个 wave 结束', t: R.last_wave_end, tLast: R.last_wave_end, note: '占用记录里最晚的 wave end'});
  const org = origins();
  if (org.host) pts.push({kind: 'host', name: 'host 发射 kernel（最早）', t: org.host.lo, tLast: org.host.lo,
    note: 'host 的发射时刻只能定到一个区间，上界就是“第一个 wave 启动”；详见“执行图”页的时间基准表'});
  if (org.w0) pts.push({kind: 'host', name: 'wave 0 的第 0 条指令', t: org.w0.t, tLast: org.w0.t,
    note: '第一个 workgroup 里软件下标 0 的那个 wave 发出的第一条指令'});
  userMarks.forEach((m, mi) => {
    const all = [];
    P.waves.forEach(w => {
      for (let i = 0; i < w.n; i++) if (w.L[i] === m.line) { all.push(w.T[i]); w.marks.push([w.T[i], mi]); break; }
    });
    if (all.length) pts.push({kind: 'kernel', id: mi, name: m.name, line: m.line, all, t: Math.min(...all), tLast: Math.max(...all)});
    else pts.push({kind: 'kernel', id: mi, name: m.name, line: m.line, all, t: null, tLast: null});
  });
  P.points = pts.filter(p => p.t != null).sort((a, b) => a.t - b.t || (a.kind === 'host' ? -1 : 1));
  P.deadMarks = pts.filter(p => p.t == null);
}
function addMark(line, name) {
  if (!(line >= 0 && line < LINES.length)) return false;   // no such line: don't add it, don't let the marks layer crash
  userMarks.push({line, name}); saveUserMarks(userMarks);
  buildPoints(); layout(); renderMarks(); renderInst(); requestDraw();
  return true;
}
function removeMark(mi) {
  userMarks.splice(mi, 1); saveUserMarks(userMarks);
  buildPoints(); layout(); renderMarks(); renderInst(); requestDraw();
}
function drawMarks(ctx) {
  const v0 = st.v0, v1 = st.v1;
  ctx.lineWidth = 1.5; ctx.strokeStyle = MARK_H; ctx.setLineDash([6, 3]);
  for (const p of P.points) {
    if (p.kind !== 'host' || p.t < v0 || p.t > v1) continue;
    const x = Math.round(X(p.t)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, AXIS_H); ctx.lineTo(x, H); ctx.stroke();
  }
  ctx.setLineDash([]);
  // code-line marks: drawn on the row of the wave that executed it (on a merged row, drawn for every wave of this SIMD)
  ctx.strokeStyle = MARK_K; ctx.fillStyle = MARK_K; ctx.lineWidth = 1.5;
  for (const r of rows) {
    if (r.kind === 'cnt') continue;
    const ws = r.kind === 'slot' ? r.waves : P.groups[r.g].waves;
    for (const wi of ws) for (const [t] of P.waves[wi].marks) {
      if (t < v0 || t > v1) continue;
      const x = Math.round(X(t)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, r.y - 1); ctx.lineTo(x, r.y + r.h + 1); ctx.stroke();
      if (r.kind === 'slot') { ctx.beginPath(); ctx.moveTo(x, r.y + 5); ctx.lineTo(x - 4, r.y - 1); ctx.lineTo(x + 4, r.y - 1); ctx.fill(); }
    }
  }
}
// KTRACE records have their own clock and wave identity. The report builder maps
// their timestamps onto this cycle axis and tags only verified ATT wave matches.
let ktraceMarkHits = [];
function ktraceLabelKey(name, kind) { return JSON.stringify([name, kind]); }
function ktraceOverlay() {
  if (!st.showKtrace || !st.ktraceLabels.size || !P.ktrace.events.length) return null;
  const key = JSON.stringify([...st.ktraceLabels].sort());
  if (P.ktrace.overlayCache && P.ktrace.overlayCache.key === key) return P.ktrace.overlayCache.data;
  const events = P.ktrace.events.filter(event => st.ktraceLabels.has(ktraceLabelKey(event.name, event.kind)));
  let maxSpan = 0;
  for (const event of events) maxSpan = Math.max(maxSpan, (event.end == null ? event.start : event.end) - event.start);
  const data = {events, starts: events.map(event => event.start), maxSpan};
  P.ktrace.overlayCache = {key, data};
  return data;
}
function setKtraceLabel(name, kind, enabled) {
  const key = ktraceLabelKey(name, kind);
  if (enabled) st.ktraceLabels.add(key); else st.ktraceLabels.delete(key);
  ktraceMarkHits = [];
  hideTip();
  renderMarks();
  requestDraw();
}
function syncKtraceSwitch() {
  $('bKtrace').classList.toggle('on', st.showKtrace);
  $('bKtrace').setAttribute('aria-pressed', String(st.showKtrace));
  if ($('cKtraceOverlay')) $('cKtraceOverlay').checked = st.showKtrace;
}
function setKtraceOverlay(enabled) {
  st.showKtrace = Boolean(enabled);
  ktraceMarkHits = [];
  hideTip();
  syncKtraceSwitch();
  renderMarks();
  requestDraw();
}
function ktraceColor(event) { return event.kind === 'mark' ? MARK_TRACE_POINT : MARK_TRACE; }
function drawKtracePoint(ctx, event, x, y, label) {
  const selected = event.id === st.ktraceSelected, radius = selected ? 7 : 5;
  ctx.fillStyle = MARK_TRACE_POINT; ctx.strokeStyle = '#171109'; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(x, y - radius); ctx.lineTo(x + radius, y);
  ctx.lineTo(x, y + radius); ctx.lineTo(x - radius, y); ctx.closePath(); ctx.fill(); ctx.stroke();
  ktraceMarkHits.push({event, x0: x - 8, x1: x + 8, y0: y - 9, y1: y + 9});
  if (!label) return x + radius;
  const text = `${event.name} · ${fmt(dispT(event.start))} cycles`;
  ctx.font = '11px system-ui, sans-serif'; ctx.textBaseline = 'middle';
  const width = ctx.measureText(text).width + 12;
  const left = Math.max(GW + 2, x + 10 + width < W ? x + 10 : x - 10 - width);
  ctx.fillStyle = '#171109ee'; ctx.fillRect(left, y - 9, width, 18);
  ctx.strokeStyle = selected ? '#ffd166' : '#ffd16688'; ctx.lineWidth = 1;
  ctx.strokeRect(left, y - 9, width, 18);
  ctx.fillStyle = MARK_TRACE_POINT; KPERF_I18N.fillDataText(ctx, text, left + 6, y);
  ktraceMarkHits.push({event, x0: left, x1: left + width, y0: y - 9, y1: y + 9});
  return left + width;
}
function drawKtrace(ctx) {
  ktraceMarkHits = [];
  const overlay = ktraceOverlay();
  if (!overlay) return;
  const npx = Math.max(1, Math.floor(W - GW)), coverage = new Int32Array(npx + 1);
  const marks = new Uint8Array(npx), edges = new Uint8Array(npx);
  const xcol = t => Math.max(0, Math.min(npx - 1, Math.floor((t - st.v0) * sc())));
  const {events, starts, maxSpan} = overlay;
  for (let i = lowerBound(starts, st.v0 - maxSpan); i < events.length && events[i].start <= st.v1; i++) {
    const event = events[i], end = event.end;
    if (end != null && end > event.start) {
      if (end <= st.v0) continue;
      const x0 = xcol(event.start), x1 = Math.max(x0 + 1, Math.min(npx, Math.ceil((end - st.v0) * sc())));
      if (!ktraceWave(event)) { coverage[x0]++; coverage[x1]--; }
      if (event.start >= st.v0) edges[x0] = 1;
      if (end <= st.v1) edges[Math.min(x1, npx - 1)] = 1;
    } else if (event.start >= st.v0) marks[xcol(event.start)] = 1;
  }
  ctx.fillStyle = '#bb86fc1e';
  let depth = 0, first = -1;
  for (let x = 0; x <= npx; x++) {
    depth += coverage[x];
    if (depth > 0 && first < 0) first = x;
    if (depth <= 0 && first >= 0) { ctx.fillRect(GW + first, AXIS_H, x - first, H - AXIS_H); first = -1; }
  }
  ctx.lineWidth = 1; ctx.strokeStyle = '#bb86fc88'; ctx.beginPath();
  for (let x = 0; x < npx; x++) if (edges[x]) {
    const xx = GW + x + 0.5;
    ctx.moveTo(xx, AXIS_H); ctx.lineTo(xx, H);
  }
  ctx.stroke();
  ctx.strokeStyle = '#ffd16666'; ctx.beginPath();
  for (let x = 0; x < npx; x++) if (marks[x]) {
    const xx = GW + x + 0.5;
    ctx.moveTo(xx, AXIS_H); ctx.lineTo(xx, H);
  }
  ctx.stroke();
  // A verified view_key + payload wave index lets this record highlight one ATT row.
  // Other KTRACE records remain dispatch-wide annotations on the time axis.
  for (let i = lowerBound(starts, st.v0 - maxSpan); i < events.length && events[i].start <= st.v1; i++) {
    const event = events[i], wave = ktraceWave(event);
    if (!wave || (event.end == null ? event.start < st.v0 : event.end < st.v0)) continue;
    if (event.kind === 'mark') continue;
    const row = rowOfWave(wave.i);
    if (!row) continue;
    const a = Math.max(GW, X(event.start)), b = event.end != null ? Math.min(W, X(event.end)) : a;
    ctx.fillStyle = '#bb86fc66'; ctx.strokeStyle = '#e4c7ff'; ctx.lineWidth = 1.5;
    if (b > a) ctx.fillRect(a, row.y, Math.max(2, b - a), row.h);
    else { ctx.beginPath(); ctx.moveTo(a, row.y); ctx.lineTo(a, row.y + row.h); ctx.stroke(); }
  }
  const labelEnds = new Map();
  for (let i = lowerBound(starts, st.v0); i < events.length && events[i].start <= st.v1; i++) {
    const event = events[i], wave = ktraceWave(event);
    if (event.kind !== 'mark' || !wave || event.id === st.ktraceSelected) continue;
    const row = rowOfWave(wave.i);
    if (!row) continue;
    const x = X(event.start), label = x > (labelEnds.get(row.y) || -Infinity) + 12;
    const end = drawKtracePoint(ctx, event, x, row.y + row.h / 2, label);
    if (label) labelEnds.set(row.y, end);
  }
  const selected = events.find(e => e.id === st.ktraceSelected);
  if (selected && selected.start <= st.v1 && (selected.end == null ? selected.start : selected.end) >= st.v0) {
    const a = X(selected.start), b = selected.end != null && selected.end > selected.start ? X(selected.end) : a;
    const wave = ktraceWave(selected), row = wave && rowOfWave(wave.i);
    const y0 = row ? row.y : AXIS_H, y1 = row ? row.y + row.h : H;
    ctx.fillStyle = '#bb86fc55'; ctx.strokeStyle = selected.kind === 'mark' ? MARK_TRACE_POINT : '#e4c7ff'; ctx.lineWidth = 2;
    if (b > a) ctx.fillRect(Math.max(a, GW), y0, Math.max(2, Math.min(b, W) - Math.max(a, GW)), y1 - y0);
    ctx.beginPath(); ctx.moveTo(a, y0); ctx.lineTo(a, y1);
    if (b > a) { ctx.moveTo(b, y0); ctx.lineTo(b, y1); }
    ctx.stroke();
    if (selected.kind === 'mark' && row) drawKtracePoint(ctx, selected, a, row.y + row.h / 2, true);
  }
}
function drawKtraceAxis(ctx) {
  const overlay = ktraceOverlay();
  if (!overlay) return;
  const {events, starts} = overlay;
  const seen = new Set();
  ctx.save(); ctx.beginPath(); ctx.rect(GW, 0, W - GW, AXIS_H); ctx.clip();
  for (let i = lowerBound(starts, st.v0); i < events.length && events[i].start <= st.v1; i++) {
    const event = events[i], x = Math.round(X(event.start)), key = `${event.kind}:${x}`;
    if (seen.has(key)) continue;
    seen.add(key);
    ctx.fillStyle = ktraceColor(event);
    if (event.kind === 'mark') {
      ctx.beginPath(); ctx.moveTo(x, AXIS_H - 1); ctx.lineTo(x - 4, AXIS_H - 5);
      ctx.lineTo(x, AXIS_H - 9); ctx.lineTo(x + 4, AXIS_H - 5); ctx.closePath(); ctx.fill();
    } else {
      ctx.beginPath(); ctx.moveTo(x, AXIS_H - 2); ctx.lineTo(x - 3, AXIS_H - 7); ctx.lineTo(x + 3, AXIS_H - 7); ctx.fill();
    }
  }
  const selected = events.find(e => e.id === st.ktraceSelected);
  if (selected && selected.kind === 'mark' && selected.start >= st.v0 && selected.start <= st.v1)
    drawKtracePoint(ctx, selected, X(selected.start), AXIS_H - 10, !ktraceWave(selected));
  ctx.restore();
}
// the row under the axis: each mark's name, placed at its earliest occurrence
function drawMarkLabels(ctx) {
  if (!P.points.length) return;
  ctx.save(); ctx.beginPath(); ctx.rect(GW, 0, W - GW, AXIS_H); ctx.clip();
  ctx.font = '11px system-ui, sans-serif'; ctx.textBaseline = 'middle';
  let lastEnd = -1e9;
  for (const p of P.points) {
    if (p.t < st.v0 || p.t > st.v1) continue;
    const x = X(p.t), col = p.kind === 'host' ? MARK_H : MARK_K;
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.moveTo(x, AXIS_H - 1); ctx.lineTo(x - 5, AXIS_H - 9); ctx.lineTo(x + 5, AXIS_H - 9); ctx.fill();
    const tw = ctx.measureText(p.name).width;
    if (x + 7 > lastEnd) { ctx.fillText(p.name, x + 7, 30); lastEnd = x + 7 + tw + 10; }
  }
  ctx.restore();
}
function hitMark(x, y) {
  if (x < GW) return null;
  const tol = 4 / sc(), t = TofX(x);
  if (y < AXIS_H) { let best = null; for (const p of P.points) if (Math.abs(p.t - t) <= tol * 1.5 && (!best || Math.abs(p.t - t) < Math.abs(best.t - t))) best = p; return best ? {p: best, t: best.t} : null; }
  for (const p of P.points) if (p.kind === 'host' && Math.abs(p.t - t) <= tol) return {p, t: p.t};
  for (const r of rows) {
    if (r.kind === 'cnt' || y < r.y - 1 || y > r.y + r.h + 1) continue;
    const ws = r.kind === 'slot' ? r.waves : P.groups[r.g].waves;
    for (const wi of ws) for (const [mt, id] of P.waves[wi].marks) if (Math.abs(mt - t) <= tol) return {p: P.points.find(q => q.kind === 'kernel' && q.id === id), t: mt, w: P.waves[wi]};
  }
  return null;
}
function markTipHtml(h) {
  const p = h.p;
  let html = `<div class="isa" style="color:${p.kind === 'host' ? MARK_H : MARK_K}">▼ ${esc(p.name)}</div><table>` +
    `<tr><td>类型</td><td>${p.kind === 'host' ? '这次 dispatch 的边界（占用记录）' : '代码行标记：wave 第一次执行到这一行'}</td></tr>` +
    `<tr><td>时刻</td><td>${tstr(h.t)}　<span class="dim">cycle ${fmt(h.t)}</span></td></tr>`;
  if (h.w) html += `<tr><td>wave</td><td>${esc(waveLong(h.w))}</td></tr>`;
  if (p.kind === 'kernel') html += `<tr><td>指令</td><td>${esc(LINES[p.line][0])}</td></tr><tr><td>本视图</td><td>最早 ${tstr(p.t)}，最晚 ${tstr(p.tLast)}（${p.all.length} 个 wave）</td></tr>`;
  else html += `<tr><td>含义</td><td>${esc(p.note || '')}</td></tr>`;
  return html + '</table>';
}
function ktraceWave(event) {
  return V && event.view_key === V.key && Number.isInteger(event.wave) &&
    event.wave >= 0 && event.wave < P.waves.length ? P.waves[event.wave] : null;
}
function ktraceLocation(event) {
  const loc = event.location || {};
  const fields = [['xcd', 'XCD'], ['xcc', 'XCC'], ['se', 'SE'], ['sh', 'SH'], ['cu', 'CU'],
    ['simd', 'SIMD'], ['slot', 'slot'], ['block', 'block'], ['wave', 'wave']];
  const out = fields.filter(([key]) => loc[key] != null).map(([key, label]) => {
    const value = loc[key];
    return `${label} ${Array.isArray(value) ? value.join(',') : typeof value === 'object' ? JSON.stringify(value) : value}`;
  });
  return out.join(' · ') || '–';
}
function ktraceSource(event) {
  const source = event.source;
  if (typeof source === 'string') return srcFrames(source)[0] || null;
  if (!source || typeof source.file !== 'string') return null;
  const line = Number(source.line);
  return source.file && Number.isInteger(line) && line > 0 ? {file: source.file, line} : null;
}
function ktraceDuration(event) {
  if (event.kind !== 'range' && !(event.end != null && event.end > event.start)) return '–';
  const cycles = Number.isFinite(Number(event.cycles)) && event.cycles != null ? Number(event.cycles) :
    event.end == null ? null : event.end - event.start;
  return (cycles == null ? '–' : '≈ ' + fmt(cycles) + ' cycles') +
    (event.ns != null && Number.isFinite(Number(event.ns)) ? ' · ' + fmtNs(Number(event.ns)) : '');
}
function ktraceTipHtml(event) {
  const payload = event.payload == null ? '' : (typeof event.payload === 'string' ? event.payload : JSON.stringify(event.payload));
  const wave = ktraceWave(event), source = ktraceSource(event);
  return `<div class="isa" style="color:${ktraceColor(event)}">${event.kind === 'range' ? '▰' : '◆'} ${esc(event.name)}</div><table>` +
    `<tr><td>来源</td><td>FlyDSL KTRACE</td></tr>` +
    `<tr><td>类型</td><td>${event.kind === 'range' ? 'range' : 'mark'}</td></tr>` +
    `<tr><td>位置</td><td data-i18n-skip>${esc(ktraceLocation(event))}</td></tr>` +
    (source ? `<tr><td>源码</td><td data-i18n-skip>${esc(source.file)}:${source.line}</td></tr>` : '') +
    (wave ? `<tr><td>ATT wave</td><td>${esc(waveLong(wave))}</td></tr>` : '') +
    `<tr><td>开始</td><td>${tstr(event.start)} <span class="dim">cycle ${fmt(event.start)}</span></td></tr>` +
    (event.end == null ? '' : `<tr><td>结束</td><td>${tstr(event.end)} <span class="dim">cycle ${fmt(event.end)}</span></td></tr>`) +
    (event.kind === 'range' ? `<tr><td>区间</td><td>${ktraceDuration(event)}</td></tr>` : '') +
    (payload ? `<tr><td>payload</td><td data-i18n-skip>${esc(payload.slice(0, 320))}</td></tr>` : '') +
    '</table>';
}
function hitKtrace(x, y) {
  const overlay = ktraceOverlay();
  if (!overlay || x < GW) return null;
  for (let i = ktraceMarkHits.length - 1; i >= 0; i--) {
    const hit = ktraceMarkHits[i];
    if (x >= hit.x0 && x <= hit.x1 && y >= hit.y0 && y <= hit.y1) return hit.event;
  }
  const t = TofX(x), tol = 8 / sc();
  const {events, starts, maxSpan} = overlay;
  let best = null, score = Infinity;
  for (let i = lowerBound(starts, t - maxSpan - tol); i < events.length && events[i].start <= t + tol; i++) {
    const event = events[i], end = event.end == null ? event.start : event.end;
    if (y >= AXIS_H) {
      const wave = ktraceWave(event), row = wave && rowOfWave(wave.i);
      if (!row || y < row.y || y > row.y + row.h) continue;
    }
    const edge = Math.min(Math.abs(t - event.start), Math.abs(t - end));
    const inside = event.kind === 'range' && y < AXIS_H && t >= event.start && t <= end;
    if (!inside && edge > tol) continue;
    const rank = event.kind === 'mark' ? edge * sc() : inside ? 20 + Math.min(end - event.start, 1e6) / 1e6 : 10 + edge * sc();
    if (rank < score || (rank === score && event.id === st.ktraceSelected)) { best = event; score = rank; }
  }
  return best;
}
function selectKtrace(event, focus) {
  ktraceMarkHits = [];
  hideTip();
  st.ktraceSelected = event.id;
  if (!st.ktraceFilter || st.ktraceFilter.name !== event.name || st.ktraceFilter.kind !== event.kind)
    renderMarks.ktraceLimit = 200;
  st.ktraceFilter = {name: event.name, kind: event.kind};
  if (focus) {
    const duration = Math.max(1, (event.end == null ? event.start : event.end) - event.start);
    const span = Math.max(240, duration * 3), mid = event.start + duration / 2;
    setView(mid - span / 2, mid + span / 2, true);
    const wave = ktraceWave(event), row = wave && rowOfWave(wave.i);
    if (row) {
      const height = tlscroll.clientHeight;
      if (row.y < tlscroll.scrollTop + AXIS_H || row.y + row.h > tlscroll.scrollTop + height)
        tlscroll.scrollTop = Math.max(0, row.y - height / 2);
    }
  }
  showTab('mark'); renderMarks(); $('tabbody').scrollTop = 0; requestDraw();
  srcPane.ktraceSource = ktraceSource(event);
  if (srcPane.ktraceSource) openSrc();
  else updateSrcPanel();
}

/* ---- dependency lines -------------------------------------------------------------------- */
function edgeGeom(fw, fi, tw, ti, kind) {
  const ws = P.waves[fw], wt = P.waves[tw];
  const rs = rowOfWave(fw), rt = rowOfWave(tw);
  if (!rs || !rt) return null;
  // from the source to the point of the target where it takes effect: a register read at the
  // reader's start; an awaited operation / the last arrival where it meets the waiting band
  const ts = kind === 1 ? ws.T[fi] : ws.T[fi] + ws.D[fi];
  const tt = kind === 2 ? wt.T[ti] : Math.min(Math.max(ts, wt.T[ti]), wt.T[ti] + wt.D[ti]);
  const a = slot(ws, fi, rs), b = slot(wt, ti, rt);
  return {ts, tt, ys: a[0] + a[1] / 2, yt: b[0] + b[1] / 2};
}
function drawDeps(ctx) {
  const E = P.edges, v0 = st.v0, v1 = st.v1;
  const selKey = st.sel ? P.key(st.sel.w, st.sel.i) : -1;
  const hovKey = st.hover ? P.key(st.hover.w, st.hover.i) : -1;
  const normal = [], strong = [], gateKeys = new Set();
  if (st.sel && !P.waves[st.sel.w].B[st.sel.i]) {
    for (const j of gatesOf(st.sel.w, st.sel.i)) {
      gateKeys.add(P.key(st.sel.w, j));
      const g = edgeGeom(st.sel.w, j, st.sel.w, st.sel.i, 2);
      if (g) strong.push([3, g]);
    }
  }
  // edges whose target is released inside the view (plus the longest edge on either side)
  const a = lowerBound(E.ett, v0 - 1), b0 = lowerBound(E.ett, v1 + E.maxLen + 1);
  let hidden = 0;
  const limit = 420;
  // far too many to draw: only say so (the ones of the selection come from the adjacency below)
  const wanted = st.dep[0] || st.dep[1];
  const b = b0 - a > 20000 ? a : b0;
  if (b === a && wanted) hidden = b0 - a - limit;
  for (let q = a; q < b; q++) {
    const k = E.order[q], kind = E.K[k];
    const ks = P.key(E.F[k], E.I[k]), kt = P.key(E.T[k], E.J[k]);
    const touch = gateKeys.has(kt);        // the edges of the selection / hover itself are added below
    if (ks === selKey || kt === selKey || ks === hovKey || kt === hovKey) continue;
    if (!touch && !st.dep[kind]) continue;
    if (!touch && (!st.clsOn[P.waves[E.F[k]].C[E.I[k]]] || !st.clsOn[P.waves[E.T[k]].C[E.J[k]]])) continue;
    const g = edgeGeom(E.F[k], E.I[k], E.T[k], E.J[k], kind); if (!g) continue;
    if ((g.ts < v0 && g.tt < v0) || (g.ts > v1 && g.tt > v1)) continue;
    if (touch) strong.push([kind, g]); else if (normal.length < limit) normal.push([kind, g]); else hidden++;
  }
  // edges that touch the selection may lie outside that range (a long wait): take them from the adjacency
  for (const kk of [selKey, hovKey]) {
    if (kk < 0) continue;
    for (const k of (P.inAdj.get(kk) || []).concat(P.outAdj.get(kk) || [])) {
      const g = edgeGeom(E.F[k], E.I[k], E.T[k], E.J[k], E.K[k]);
      if (g) strong.push([E.K[k], g]);
    }
  }
  // register edges: of the selection always, of everything in view when asked and few enough
  if (st.sel) for (const [fi, ti] of regEdges(st.sel.w, st.sel.i)) { const g = edgeGeom(st.sel.w, fi, st.sel.w, ti, 2); if (g) strong.push([2, g]); }
  let regSkipped = false;
  if (st.dep[2]) {
    let count = 0;
    for (const w of P.waves) { if (w.end < v0 || w.begin > v1) continue; count += lowerBound(w.T, v1) - lowerBound(w.T, v0); }
    if (count > 900) regSkipped = true;
    else for (const w of P.waves) {
      if (w.end < v0 || w.begin > v1) continue;
      for (let i = lowerBound(w.T, v0), n = lowerBound(w.T, v1); i < n; i++) {
        if (!st.clsOn[w.C[i]]) continue;
        for (const [fi, ti] of regEdges(w.i, i)) if (ti === i) { const g = edgeGeom(w.i, fi, w.i, ti, 2); if (g) normal.push([2, g]); }
      }
    }
  }
  if (hidden > 0) normal.length = 0;
  const paint = (list, alpha, lw) => {
    for (let k = 0; k < 4; k++) {
      ctx.strokeStyle = KIND_COLOR[k]; ctx.fillStyle = KIND_COLOR[k]; ctx.globalAlpha = alpha; ctx.lineWidth = lw;
      ctx.setLineDash(k === 3 ? [5, 4] : []);
      ctx.beginPath();
      const heads = [];
      for (const [kk, g] of list) {
        if (kk !== k) continue;
        const xs = X(g.ts), xt = X(g.tt);
        if (Math.abs(g.ys - g.yt) < 1) {
          const lift = Math.min(12, 4 + Math.abs(xt - xs) * 0.2);
          ctx.moveTo(xs, g.ys); ctx.bezierCurveTo(xs, g.ys - lift, xt, g.yt - lift, xt, g.yt);
        } else {
          const dx = Math.max(10, Math.min(60, Math.abs(xt - xs) * 0.5));
          ctx.moveTo(xs, g.ys); ctx.bezierCurveTo(xs + dx, g.ys, xt - dx, g.yt, xt, g.yt);
        }
        heads.push([xt, g.yt]);
      }
      ctx.stroke(); ctx.setLineDash([]);
      for (const [x, y] of heads) { ctx.beginPath(); ctx.arc(x, y, lw + 1.2, 0, 6.3); ctx.fill(); }
    }
    ctx.globalAlpha = 1;
  };
  paint(normal, 0.55, 1);
  paint(strong, 1, 2);
  const msgs = [];
  if (hidden > 0) msgs.push(`视窗内有 ${fmt(hidden + limit)} 多条依赖线，放大后显示（选中 / 悬停的指令始终显示）`);
  if (regSkipped) msgs.push('视窗内指令太多，寄存器依赖线放大后显示');
  msgs.forEach((msg, k) => {
    ctx.font = '11px system-ui, sans-serif'; ctx.textBaseline = 'middle';
    const tw = ctx.measureText(msg).width;
    ctx.fillStyle = '#14171ccc'; ctx.fillRect(W - tw - 20, AXIS_H + 1 + k * 17, tw + 16, 16);
    ctx.fillStyle = '#ffe066'; ctx.fillText(msg, W - tw - 12, AXIS_H + 9 + k * 17);
  });
}

function drawSelection(ctx) {
  const s = sc(), v0 = st.v0, v1 = st.v1;
  if (st.selLine >= 0) {
    const occ = occOf(st.selLine);
    ctx.lineWidth = 1; ctx.strokeStyle = '#ffffffcc';
    let k = 0;
    if (occ.length > 64) { let lo = 0, hi = occ.length; while (lo < hi) { const m = (lo + hi) >> 1; if (occ[m][0] < v0 - 4096) lo = m + 1; else hi = m; } k = lo; }
    let drawn = 0;
    for (; k < occ.length; k++) {
      const [t, wi, i] = occ[k];
      if (t > v1) break;
      const w = P.waves[wi], r = rowOfWave(wi);
      if (!r || t + w.E[i] < v0) continue;
      const x0 = GW + (t - v0) * s, x1 = GW + (t + w.E[i] - v0) * s;
      const g = slot(w, i, r);
      ctx.strokeRect(x0 - 0.5, g[0] - 0.5, Math.max(x1 - x0, 2) + 1, g[1] + 1);
      if (++drawn > 6000) break;
    }
  }
  if (st.sel) {
    const w = P.waves[st.sel.w], i = st.sel.i, r = rowOfWave(st.sel.w);
    const x0 = GW + (w.T[i] - v0) * s, x1 = GW + (w.T[i] + w.E[i] - v0) * s;
    ctx.strokeStyle = '#ffffff88'; ctx.setLineDash([3, 3]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(Math.round(x0) + 0.5, AXIS_H); ctx.lineTo(Math.round(x0) + 0.5, H); ctx.stroke();
    ctx.setLineDash([]);
    if (r) {
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 2.5;
      const g = slot(w, i, r);
      ctx.strokeRect(x0 - 1, g[0] - 1, Math.max(x1 - x0, 2) + 2, g[1] + 2);
      ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.moveTo(x0, AXIS_H + 4); ctx.lineTo(x0 - 5, AXIS_H - 3); ctx.lineTo(x0 + 5, AXIS_H - 3); ctx.fill();
    }
  }
}

/* ---- overview / brush ------------------------------------------------------------------- */
let ovCache = null;
function drawOverviewCache() {
  const w = ov.clientWidth, h = ov.clientHeight;
  const c = document.createElement('canvas'); c.width = Math.round(w * DPR); c.height = Math.round(h * DPR);
  const ctx = c.getContext('2d'); ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.fillStyle = '#101317'; ctx.fillRect(0, 0, w, h);
  const npx = Math.max(1, Math.floor(w - GW)), n = Math.max(1, P.groups.length);
  const rh = Math.max(3, Math.min(10, Math.floor((h - 8) / n) - 1));
  const a = vmin(), b = P.tmax + pad();
  P.groups.forEach((g, gi) => {
    const [exec, stall] = mergedColumns(g, a, b, npx);
    paintColumns(ctx, exec, stall, GW, 4 + gi * (rh + 1), rh, (w - GW) / npx);
  });
  ctx.fillStyle = '#8a93a2'; ctx.font = '11px system-ui, sans-serif'; ctx.textBaseline = 'middle';
  ctx.fillText('全程概览 · 滑动框', 8, h / 2);
  ovCache = {canvas: c, a, b, w, h};
}
function ovX(t) { return GW + (t - ovCache.a) / (ovCache.b - ovCache.a) * (ovCache.w - GW); }
function ovT(x) { return ovCache.a + (x - GW) / (ovCache.w - GW) * (ovCache.b - ovCache.a); }
function drawOverview() {
  if (!ovCache) return;
  const ctx = ov.getContext('2d'); ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.drawImage(ovCache.canvas, 0, 0);
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  const x0 = Math.max(GW, ovX(st.v0)), x1 = Math.min(ovCache.w, ovX(st.v1)), h = ovCache.h;
  ctx.fillStyle = '#00000088'; ctx.fillRect(GW, 0, x0 - GW, h); ctx.fillRect(x1, 0, ovCache.w - x1, h);
  ctx.strokeStyle = '#4da3ff'; ctx.lineWidth = 1.5; ctx.strokeRect(x0 + 0.5, 1.5, Math.max(x1 - x0 - 1, 2), h - 3);
  ctx.fillStyle = '#4da3ff'; ctx.fillRect(x0 - 2, h / 2 - 9, 4, 18); ctx.fillRect(x1 - 2, h / 2 - 9, 4, 18);
  if (st.sel) { const x = ovX(P.waves[st.sel.w].T[st.sel.i]); ctx.fillStyle = '#fff'; ctx.fillRect(x - 0.5, 0, 1.5, h); }
}

/* ============================================================================================
   View control
   ============================================================================================ */
function setView(a, b, push) {
  const min = vmin(), max = P.tmax + pad();
  let span = Math.max(b - a, 8);
  span = Math.min(span, max - min);
  if (a < min) a = min;
  if (a + span > max) a = max - span;
  if (push) { st.history.push([st.v0, st.v1]); if (st.history.length > 60) st.history.shift(); }
  st.v0 = a; st.v1 = a + span;
  syncInputs(); requestDraw();
  if (st.statView) scheduleStats();
}
function zoomAt(t, f) { setView(t - (t - st.v0) * f, t + (st.v1 - t) * f); }
function syncInputs() { $('iFrom').value = Math.round(dispT(st.v0)); $('iTo').value = Math.round(dispT(st.v1)); }
function toast(msg) { const el = $('toast'); el.textContent = msg; el.style.display = 'block'; clearTimeout(toast._t); toast._t = setTimeout(() => el.style.display = 'none', 2600); }

/* ---- hit test ----------------------------------------------------------------------------- */
// the instruction of wave w at cycle t; yf = position inside the row, 0..1 (or -1: any).
// Preference: an instruction issuing / executing at t, then a blocking wait covering t, then one stalled at t.
function hitWave(w, t, yf) {
  const tol = 1.5 / sc();
  let i = lowerBound(w.T, t - w.maxDur - tol), best = -1, bestScore = -1;
  for (; i < w.n && w.T[i] <= t + tol; i++) {
    if (!st.clsOn[w.C[i]]) continue;
    if (w.T[i] + w.E[i] + tol < t) continue;
    const inSlot = yf < 0 || w.nlc[i] === 1 || Math.min(w.nlc[i] - 1, Math.floor(yf * w.nlc[i])) === w.lane[i];
    const exec = t >= w.T[i] + w.S[i] - tol;
    const score = (exec ? 4 : w.B[i] ? 2 : 1) + (inSlot ? 8 : 0);
    if (score >= bestScore) { bestScore = score; best = i; }
  }
  return best;
}
function waveAt(ws, t) {            // the wave of a slot row that is alive at t
  const tol = 2 / sc();
  for (const wi of ws) { const w = P.waves[wi]; if (t >= w.begin - tol && t <= w.end + tol) return w; }
  return null;
}
function hit(x, y) {
  if (x < GW || y < AXIS_H) return null;
  const t = TofX(x);
  for (const r of rows) {
    if (y < r.y || y > r.y + r.h + (r.sh || 0)) continue;
    if (r.kind === 'slot') {
      const w = waveAt(r.waves, t);
      if (!w) return {row: r, t};
      if (y > r.y + r.h) return {state: true, w: w.i, t};
      const i = hitWave(w, t, Math.max(0, Math.min(0.999, (y - r.y) / r.h)));
      return i < 0 ? {row: r, w: w.i, t} : {w: w.i, i, t, row: r};
    }
    if (r.kind === 'sum') {
      let best = null, bp = -1;
      for (const wi of P.groups[r.g].waves) {
        const w = P.waves[wi];
        if (t < w.begin - 8 || t > w.end + 8) continue;
        const i = hitWave(w, t, -1);
        if (i < 0) continue;
        const exec = t >= w.T[i] + w.S[i];
        const p = PRI[w.C[i]] + (exec ? 100 : 0);
        if (p > bp) { bp = p; best = {w: wi, i, t, row: r}; }
      }
      return best || {row: r, t};
    }
    if (r.kind === 'cnt') return {cnt: r, t, row: r};
  }
  return null;
}
function stateAt(w, t) {
  if (t < w.begin || t >= w.end) return null;
  const k = Math.max(0, lowerBound(w.ST, t + 1) - 1);
  return STATES[w.SV[Math.min(k, w.SV.length - 1)]];
}

/* ---- mouse -------------------------------------------------------------------------------- */
let drag = null;
tl.addEventListener('wheel', ev => {
  const rect = tl.getBoundingClientRect(), x = ev.clientX - rect.left;
  if (x < GW && !ev.shiftKey) return;            // over the labels: let the pane scroll
  ev.preventDefault();
  if (ev.shiftKey || Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) {
    const d = (ev.deltaX || ev.deltaY) / sc(); setView(st.v0 + d, st.v1 + d);
  } else if (ev.altKey) {
    tlscroll.scrollTop += ev.deltaY;
  } else {
    zoomAt(TofX(Math.max(x, GW)), Math.pow(1.0018, ev.deltaY));
  }
}, {passive: false});
tl.addEventListener('mousedown', ev => {
  const rect = tl.getBoundingClientRect(), x = ev.clientX - rect.left, y = ev.clientY - rect.top;
  if (x < GW) return;
  drag = {mode: ev.shiftKey || y < AXIS_H ? 'box' : 'pan', x0: x, x1: x, y0: y, v0: st.v0, v1: st.v1, moved: false};
  ev.preventDefault();
});
window.addEventListener('mousemove', ev => {
  const rect = tl.getBoundingClientRect(), x = ev.clientX - rect.left, y = ev.clientY - rect.top;
  if (drag && (drag.mode === 'pan' || drag.mode === 'box')) {
    if (Math.abs(x - drag.x0) > 3) drag.moved = true;
    drag.x1 = Math.max(GW, Math.min(W, x));
    if (drag.mode === 'pan' && drag.moved) {
      const d = (x - drag.x0) / ((W - GW) / (drag.v1 - drag.v0));
      setView(drag.v0 - d, drag.v1 - d);
    } else requestDraw();
    hideTip();
    return;
  }
  if (drag && drag.mode.startsWith('ov')) { ovDrag(ev); return; }
  if (ev.target !== tl) { if (st.cursorT != null || st.hover) { st.cursorT = null; st.hover = null; hideTip(); requestDraw(); } return; }
  const kt = hitKtrace(x, y);
  if (kt) { st.cursorT = TofX(x); st.hover = null; tl.style.cursor = 'help'; placeTip(ktraceTipHtml(kt), ev.clientX, ev.clientY); requestDraw(); return; }
  const mk = hitMark(x, y);
  if (mk && mk.p) { st.cursorT = TofX(x); st.hover = null; tl.style.cursor = 'help'; placeTip(markTipHtml(mk), ev.clientX, ev.clientY); requestDraw(); return; }
  const h = hit(x, y);
  st.cursorT = x >= GW ? TofX(x) : null;
  const nh = h && h.i != null ? {w: h.w, i: h.i} : null;
  st.hover = nh;
  tl.style.cursor = nh ? 'pointer' : 'default';
  showTip(h, ev.clientX, ev.clientY);
  requestDraw();
});
window.addEventListener('mouseup', ev => {
  if (!drag) return;
  const d = drag; drag = null;
  if (d.mode === 'box') {
    if (Math.abs(d.x1 - d.x0) > 4) setView(TofX(Math.min(d.x0, d.x1)), TofX(Math.max(d.x0, d.x1)), true);
    else {
      const rect = tl.getBoundingClientRect(), kt = hitKtrace(ev.clientX - rect.left, ev.clientY - rect.top);
      if (kt) selectKtrace(kt, false); else requestDraw();
    }
  } else if (d.mode === 'pan' && !d.moved) {
    const rect = tl.getBoundingClientRect();
    const x = ev.clientX - rect.left, y = ev.clientY - rect.top;
    const kt = hitKtrace(x, y);
    if (kt) { selectKtrace(kt, false); return; }
    const h = hit(x, y);
    if (h && h.i != null) selectInstance(h.w, h.i, {scrollAsm: true});
    else { st.sel = null; st.selLine = -1; st.occK = -1; renderAsm(); renderInst(); requestDraw(); }
  }
});
tl.addEventListener('dblclick', ev => {
  const rect = tl.getBoundingClientRect(), x = ev.clientX - rect.left, y = ev.clientY - rect.top;
  const kt = hitKtrace(x, y);
  if (kt) { selectKtrace(kt, true); return; }
  const h = hit(x, y);
  if (h && h.i != null) { const w = P.waves[h.w]; focusTime(w.T[h.i], w.E[h.i], true); }
});
tl.addEventListener('mouseleave', () => { st.cursorT = null; st.hover = null; hideTip(); requestDraw(); });

function ovDrag(ev) {
  const rect = ov.getBoundingClientRect(), x = ev.clientX - rect.left, t = ovT(x);
  if (drag.mode === 'ovmove') { const span = drag.v1 - drag.v0; setView(t - drag.off, t - drag.off + span); }
  else if (drag.mode === 'ovl') setView(Math.min(t, st.v1 - 8), st.v1);
  else if (drag.mode === 'ovr') setView(st.v0, Math.max(t, st.v0 + 8));
  else if (drag.mode === 'ovnew') { const a = Math.min(drag.t0, t), b = Math.max(drag.t0, t); if (b - a > 4) setView(a, b); }
}
ov.addEventListener('mousedown', ev => {
  const rect = ov.getBoundingClientRect(), x = ev.clientX - rect.left, t = ovT(x);
  const x0 = ovX(st.v0), x1 = ovX(st.v1);
  st.history.push([st.v0, st.v1]);
  const wide = x1 - x0 > 16;
  if (wide && Math.abs(x - x0) < 6) drag = {mode: 'ovl'};
  else if (wide && Math.abs(x - x1) < 6) drag = {mode: 'ovr'};
  else if (x > x0 - (wide ? 0 : 5) && x < x1 + (wide ? 0 : 5)) drag = {mode: 'ovmove', off: t - st.v0, v0: st.v0, v1: st.v1};
  else if (ev.shiftKey) drag = {mode: 'ovnew', t0: t};
  else { const span = st.v1 - st.v0; setView(t - span / 2, t + span / 2); drag = {mode: 'ovmove', off: span / 2, v0: st.v0, v1: st.v1}; }
  ev.preventDefault();
});
ov.addEventListener('mousemove', ev => {
  const rect = ov.getBoundingClientRect(), x = ev.clientX - rect.left;
  const x0 = ovX(st.v0), x1 = ovX(st.v1);
  const wide = x1 - x0 > 16;
  ov.style.cursor = wide && (Math.abs(x - x0) < 6 || Math.abs(x - x1) < 6) ? 'ew-resize' : (x > x0 - 5 && x < x1 + 5 ? 'grab' : 'pointer');
});
ov.addEventListener('wheel', ev => { ev.preventDefault(); const rect = ov.getBoundingClientRect(); zoomAt(ovT(ev.clientX - rect.left), Math.pow(1.0018, ev.deltaY)); }, {passive: false});

/* ---- tooltip ------------------------------------------------------------------------------ */
const tip = $('tip');
function hideTip() { tip.style.display = 'none'; }
function ordText(ln) {
  return `第 ${ln[L_NTH]} / ${ln[L_CNT]} 条 ${esc(mnem(ln[0]))}` + (ln[L_CNTS] > 1 ? `；文本完全相同的第 ${ln[L_NTHS]} / ${ln[L_CNTS]} 条` : '');
}
function timingRows(w, i) {
  const t = w.T[i], d = w.D[i], sl = w.S[i], x = w.E[i];
  if (w.C[i] === CID.MATRIX && x > d) {
    return `<tr><td>尝试发射</td><td>@ ${tstr(t)}</td></tr>` +
      `<tr><td>stall</td><td>${dstr(sl)}${sl ? '：等这个 SIMD 的 matrix 管线空出来（或等操作数）' : ''} <span class="tag roc">rocprofv3</span></td></tr>` +
      `<tr><td>发射</td><td>${tstr(t + sl)} → ${tstr(t + d)}（${fmt(d - sl)} cycles）<span class="tag roc">rocprofv3</span></td></tr>` +
      `<tr><td>管线内执行</td><td>${tstr(t + sl)} → ${tstr(t + x)}（${fmt(x - sl)} cycles）<span class="tag der">指令表</span></td></tr>`;
  }
  return `<tr><td>持续</td><td>${dstr(d)} = stall ${fmt(sl)} + 发射 ${fmt(d - sl)} <span class="tag roc">rocprofv3</span></td></tr>`;
}
function showTip(h, cx, cy) {
  if (!h) { hideTip(); return; }
  let html = '';
  if (h.i != null) {
    const w = P.waves[h.w], i = h.i, li = w.L[i], ln = li >= 0 ? LINES[li] : null, c = w.C[i];
    const nin = (P.inAdj.get(P.key(h.w, i)) || []).length, nout = (P.outAdj.get(P.key(h.w, i)) || []).length;
    html = `<div class="isa">${esc(ln ? ln[0] : '?')}</div><table>` +
      `<tr><td>类别</td><td><i class="sw" style="display:inline-block;width:9px;height:9px;background:${esc(CLS[c].color)}"></i> ${esc(CLS[c].label)}` +
      `<span class="dim">　trace 类别 ${esc(CATS[w.K[i]] || w.K[i])}${w.K[i] === 7 ? '（跳转）' : w.K[i] === 8 ? '（不跳）' : ''}</span></td></tr>` +
      `<tr><td>位置</td><td>${esc(waveLong(w))}</td></tr>` +
      `<tr><td>时刻</td><td>${tstr(w.T[i])} → ${tstr(w.T[i] + w.D[i])}${st.ns ? '' : (R.freq ? '　<span class="dim">' + fmtNs(nsOf(w.T[i])) + '</span>' : '')}</td></tr>` +
      timingRows(w, i) +
      (ln ? `<tr><td>汇编里</td><td>${ordText(ln)}</td></tr>` : '') +
      (ln && ln[L_SRC] ? `<tr><td>源码</td><td>${esc(srcShort(ln[L_SRC]))}</td></tr>` : '') +
      (nin + nout ? `<tr><td>依赖</td><td>依赖于 ${nin} 条，被 ${nout} 条依赖</td></tr>` : '') +
      `</table>`;
  } else if (h.state) {
    const w = P.waves[h.w], s = stateAt(w, h.t);
    html = `<table><tr><td>wave 状态</td><td>${esc(s || '–')} <span class="tag roc">rocprofv3</span></td></tr><tr><td>位置</td><td>${esc(waveLong(w))}</td></tr><tr><td>时刻</td><td>${tstr(Math.round(h.t))}</td></tr></table>`;
  } else if (h.cnt) {
    const r = h.cnt, sr = seriesOf(r.tr.name, r.tr.cu);
    if (!sr) { hideTip(); return; }
    const k = Math.min(sr.v.length - 1, Math.max(0, Math.ceil((h.t - sr.t0) / sr.period)));
    const v = sr.v[k], d = (DATA.catalog[r.tr.name] || {}).d || '';
    html = `<div class="isa">${esc(r.tr.name)} · CU ${r.tr.cu}</div><table>` +
      `<tr><td>窗口</td><td>${tstr(sr.t0 + (k - 1) * sr.period)} – ${tstr(sr.t0 + k * sr.period)}（${sr.period} clocks）</td></tr>` +
      `<tr><td>值</td><td>${v == null ? '–' : fmt(v)}${v == null ? '' : '　<span class="dim">÷ 周期 = ' + (v / sr.period).toFixed(3) + '</span>'}</td></tr>` +
      (sr.other ? `<tr><td>来源</td><td>另一遍 trace 采的，按第一个 wave 启动对齐到这条时间线</td></tr>` : '') +
      (d ? `<tr><td>含义</td><td style="font-family:system-ui;white-space:normal">${esc(d.length > 260 ? d.slice(0, 259) + '…' : d)}</td></tr>` : '') + `</table>`;
  } else if (h.w != null) {
    const w = P.waves[h.w], s = stateAt(w, h.t);
    html = `<table><tr><td>位置</td><td>${esc(waveLong(w))}</td></tr><tr><td>时刻</td><td>${tstr(Math.round(h.t))}</td></tr>` +
      `<tr><td>wave</td><td>${tstr(w.begin)} → ${tstr(w.end)}（${dstr(w.end - w.begin)}）</td></tr><tr><td>wave 状态</td><td>${esc(s || '未运行')}</td></tr></table>`;
  } else { hideTip(); return; }
  placeTip(html, cx, cy);
}
function placeTip(html, cx, cy) {
  // codeql[js/xss-through-dom] tooltip html is assembled from esc()-escaped strings and numeric fields of the local report payload
  tip.innerHTML = html; tip.style.display = 'block';
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  let x = cx + 14, y = cy + 16;
  if (x + tw > window.innerWidth - 6) x = cx - tw - 14;
  if (y + th > window.innerHeight - 6) y = cy - th - 12;
  tip.style.left = Math.max(4, x) + 'px'; tip.style.top = Math.max(4, y) + 'px';
}

/* ============================================================================================
   Selection: timeline <-> assembly
   ============================================================================================ */
function selectInstance(wi, i, opt) {
  opt = opt || {};
  srcPane.ktraceSource = null;
  const w = P.waves[wi];
  st.sel = {w: wi, i}; st.selLine = w.L[i];
  const occ = occOf(st.selLine);
  st.occK = occ.findIndex(o => o[1] === wi && o[2] === i);
  if (opt.focus) focusTime(w.T[i], w.E[i], false);
  if (opt.scrollRow) {
    const r = rowOfWave(wi);
    if (r) { const top = tlscroll.scrollTop, hh = tlscroll.clientHeight; if (r.y < top + AXIS_H || r.y + r.h > top + hh) tlscroll.scrollTop = Math.max(0, r.y - hh / 2); }
  }
  if (currentTab() === 'graph') showTab('inst');       // an instruction was selected: bring up its details
  renderAsm(opt.scrollAsm); renderInst(); requestDraw();
}
// bring cycle t into view; zoom in when the instruction would be too thin to see
function focusTime(t, d, zoomAlways) {
  const span = st.v1 - st.v0, px = d * sc();
  let ns = span;
  if (zoomAlways || px < 10) ns = Math.min(span, Math.max(d * 30, 240));
  if (px > (W - GW) * 0.8) ns = d * 3;
  const mid = t + d / 2;
  if (ns !== span || mid < st.v0 + span * 0.08 || mid > st.v1 - span * 0.08) setView(mid - ns / 2, mid + ns / 2, true);
}
// a code line was picked in the assembly: go to an occurrence on the timeline
function selectLine(li, dir) {
  srcPane.ktraceSource = null;
  const occ = occOf(li);
  if (!occ.length) {
    st.sel = null; st.selLine = li; st.occK = -1; renderAsm(); renderInst(); requestDraw();
    toast('这条指令在本视图里没有执行（被 trace 的 wave 里没有它）');
    return;
  }
  let k;
  if (st.selLine === li && st.occK >= 0) k = (st.occK + (dir || 1) + occ.length) % occ.length;
  else { k = occ.findIndex(o => o[0] >= st.v0); if (k < 0) k = 0; }
  selectInstance(occ[k][1], occ[k][2], {focus: true, scrollRow: true});
}
function stepOcc(dir) { if (st.selLine >= 0) selectLine(st.selLine, dir); }

/* ============================================================================================
   Assembly listing (virtual list)
   ============================================================================================ */
const AROW = 18;
let asmRows = [];       // line indices currently listed
const asmscroll = $('asmscroll'), asmrowsEl = $('asmrows');
function buildAsmRows() {
  const fn = $('selFn').value === '' ? -1 : +$('selFn').value;
  const q = $('iFilter').value.trim().toLowerCase(), hot = $('cHot').checked;
  asmRows = [];
  for (let i = 0; i < LINES.length; i++) {
    const ln = LINES[i];
    if (fn >= 0 && ln[L_FN] !== fn) continue;
    if (ln[L_CLS] < 0) { if (!q && !hot) asmRows.push(i); continue; }
    if (hot && !P.lcount[i]) continue;
    if (q && !(ln[0].toLowerCase().includes(q) || ln[L_SRC].toLowerCase().includes(q))) continue;
    asmRows.push(i);
  }
  asmrowsEl.style.height = asmRows.length * AROW + 'px';
}
function renderAsm(scrollToSel) {
  if (scrollToSel && st.selLine >= 0) {
    const k = asmRows.indexOf(st.selLine);
    if (k >= 0) {
      const top = k * AROW, vh = asmscroll.clientHeight;
      if (top < asmscroll.scrollTop + AROW || top > asmscroll.scrollTop + vh - 2 * AROW) asmscroll.scrollTop = Math.max(0, top - vh / 2);
    }
  }
  const top = asmscroll.scrollTop, vh = asmscroll.clientHeight || 300;
  const a = Math.max(0, Math.floor(top / AROW) - 20), b = Math.min(asmRows.length, Math.ceil((top + vh) / AROW) + 20);
  let html = '';
  for (let k = a; k < b; k++) {
    const i = asmRows[k], ln = LINES[i];
    if (ln[L_CLS] < 0) { html += `<div class="arow fn" style="top:${k * AROW}px"><span></span><span></span><span></span><span class="isa">${esc(ln[0])}</span></div>`; continue; }
    const cnt = P.lcount[i], cyc = P.lcyc[i], stl = P.lstall[i], idl = P.lidle[i];
    const heat = cyc ? Math.max(1, Math.round(100 * cyc / P.maxCyc)) : 0;
    const base = fnBase(ln[L_FN]);
    html += `<div class="arow${cnt ? '' : ' cold'}${i === st.selLine ? ' sel' : ''}" data-i="${i}" style="top:${k * AROW}px">` +
      (heat ? `<i class="heat" style="width:${heat}%"></i>` : '') +
      `<span class="r dim">${i}</span><span class="dim">+${(ln[L_ADDR] - base).toString(16)}</span>` +
      `<span><i class="dot" style="background:${esc(CLS[ln[L_CLS]].color)}"></i></span>` +
      `<span class="isa" title="${esc(ln[0])}">${esc(ln[0])}</span>` +
      `<span class="r ord" title="${ordText(ln)}">${ln[L_NTH]}/${ln[L_CNT]}</span>` +
      `<span class="r">${cnt ? fmt(cnt) : ''}</span><span class="r">${cyc ? fmt(cyc) : ''}</span><span class="r">${stl ? fmt(stl) : ''}</span>` +
      `<span class="r">${idl ? fmt(idl) : ''}</span>` +
      `<span class="src" title="${esc(ln[L_SRC])}">${esc(srcShort(ln[L_SRC]))}</span></div>`;
  }
  // codeql[js/xss-through-dom] disassembly rows are built from esc()-escaped fields and numeric values of the local report payload
  asmrowsEl.innerHTML = html;
  const occ = st.selLine >= 0 ? occOf(st.selLine) : [];
  $('occinfo').textContent = occ.length ? `${st.occK >= 0 ? st.occK + 1 : '–'} / ${occ.length}` : '–';
}
const fnBaseCache = {};
function fnBase(fi) {
  if (fnBaseCache[fi] == null) { const k = LINES.findIndex(l => l[L_FN] === fi); fnBaseCache[fi] = k >= 0 ? LINES[k][L_ADDR] : 0; }
  return fnBaseCache[fi];
}
asmscroll.addEventListener('scroll', () => renderAsm());
asmrowsEl.addEventListener('click', ev => {
  const row = ev.target.closest('.arow'); if (!row || row.dataset.i == null) return;
  selectLine(+row.dataset.i, 1);
  if (ev.target.closest('.src')) openSrc();            // clicking the "source line" cell: expand the whole file on the right
});

/* ============================================================================================
   Side tabs
   ============================================================================================ */
function renderTabs() { renderGraph(); renderInst(); renderMarks(); renderHot(); renderStat(); renderCnt(); renderInfo(); }
/* ---- execution graph: each node is one traced kernel dispatch, linked in execution order; one row per kernel ---------- */
const KCOLORS = ['#4da3ff', '#ffb454', '#7ee787', '#ff8f87', '#d2a8ff', '#56d4dd', '#f2cc60', '#c9d1d9'];
function shortNs(ns) { return ns == null ? '' : ns >= 1e6 ? (ns / 1e6).toFixed(2) + 'ms' : (ns / 1e3).toFixed(0) + 'µs'; }
function runTipHtml(r, i) {
  const same = DATA.runs.filter(x => x.kernel === r.kernel).length;
  const launches = ((META.all_dispatches || []).find(d => d.kernel === r.kernel) || {}).launches;
  let h = `<div class="isa">${esc(r.kernel)}</div><table>` +
    `<tr><td>第几次 launch</td><td>第 ${r.iter} 次（从 1 数）；这条命令共 launch 它 ${launches || '?'} 次，trace 了 ${same} 次</td></tr>` +
    `<tr><td>dispatch</td><td>#${r.dispatch}（rocprofv3 的 Dispatch_Id）</td></tr>` +
    `<tr><td>用时</td><td>${r.ns != null ? fmtNs(r.ns) : '–'}　<span class="dim">trace 那一遍；不挂采集 ${r.ns_plain != null ? fmtNs(r.ns_plain) : '–'}</span></td></tr>` +
    `<tr><td>wave 活动</td><td>${r.first_wave != null ? fmt(r.last_wave_end - r.first_wave) + ' cycles' : '–'}</td></tr>` +
    `<tr><td>规模</td><td>${fmt(r.wgs_total)} 个 workgroup × ${r.per_wg} wave</td></tr>`;
  h += `<tr><td>被 trace 的 wave</td><td>${r.views.map(v => `${esc(v.where)}: ${v.nwaves}`).join('；') || '没有（目标 CU 上没有它的 workgroup）'}</td></tr></table>`;
  return h;
}
function hwText() {
  if (!LV.xcc) return '';
  return `${LV.xcc} XCC × ${LV.se_per_xcc} SE × ${LV.cu_per_se} CU（每个 SE ${LV.cu_slots_per_se} 个位置里启用 ${LV.cu_per_se} 个）× ${LV.simd_per_cu} SIMD × ${LV.wave_slots_per_simd} wave 槽`;
}
function traceCfgText() {
  const t = META.trace; if (!t) return '';
  const se = t.se === 'all' ? '所有 SE' : Array.isArray(t.se) ? 'SE ' + t.se.join(',') : 'SE' + t.se;
  if (KPERF_I18N.lang === 'en') return `${KPERF_I18N.t(se)} · target CU ${META.target_cu} (${KPERF_I18N.t(META.cu_reason || '')}) · SIMD mask 0x${(t.simd_mask || 15).toString(16)} · counter stream every ${(t.period || 1) * 80} clocks`;
  return `${se} · 目标 CU ${META.target_cu}（${META.cu_reason || ''}）· SIMD 掩码 0x${(t.simd_mask || 15).toString(16)} · 计数器流每 ${(t.period || 1) * 80} clocks`;
}
// placement map: which CUs this dispatch's waves ran on. One row per SE (grouped by XCC), one small square per CU position.
function placementHtml(r, color) {
  const pl = r.placement || [];
  if (!pl.length) return '';
  const known = META.known_cus || {};
  const nse = LV.se || Math.max(...pl.map(p => p.se + 1));
  const ncu = Math.max(LV.cu_slots_per_se || 0, ...pl.map(p => p.cu + 1));
  const at = new Map(pl.map(p => [p.se + '.' + p.cu, p]));
  const seen = new Set(pl.map(p => p.se));
  let html = '<div class="place">';
  for (let x = 0; x * SE_PER_XCC < nse; x++) {
    html += `<div class="pxcc"><span class="pxlab">XCC${x}</span><div>`;
    for (let se = x * SE_PER_XCC; se < Math.min(nse, (x + 1) * SE_PER_XCC); se++) {
      html += `<div class="prow"><span class="plab">SE${se}</span>`;
      const kn = known[se];
      for (let cu = 0; cu < ncu; cu++) {
        const p = at.get(se + '.' + cu);
        const exists = kn ? kn.includes(cu) : null;
        const shown = p && p.view != null && p.view === st.view;
        const pick = p && p.view != null;
        const cls = 'pcell' + (p ? ' has' : '') + (shown ? ' shown' : '') + (pick ? ' pick' : p ? ' untraced' : '') +
          (exists === false ? ' off' : '') + (exists == null && !p ? ' unk' : '');
        html += `<i class="${cls}" style="${p ? 'background:' + color : ''}" data-se="${se}" data-cu="${cu}"${pick ? ` data-v="${p.view}"` : ''}>${cu}</i>`;
      }
      if (!seen.has(se)) html += `<span class="dim" style="font-size:11px">未采集</span>`;
      html += '</div>';
    }
    html += '</div></div>';
  }
  return html + '</div>';
}
function cellTipHtml(r, se, cu) {
  const known = (META.known_cus || {})[se];
  const p = (r.placement || []).find(q => q.se === se && q.cu === cu);
  const seen = (r.placement || []).some(q => q.se === se);
  let html = `<div class="isa">XCC${Math.floor(se / SE_PER_XCC)} · SE${se} · CU${cu}</div><table>`;
  if (!p) {
    if (known && !known.includes(cu)) html += `<tr><td>硬件</td><td>这个 SE 上没有启用这个 CU 位置（它启用的是 CU ${known.join(',')}）</td></tr>`;
    else if (!seen) html += `<tr><td>这次 dispatch</td><td>这个 SE 没有被 trace，不知道它上面的 wave（--se 选它，或 --se all）</td></tr>`;
    else html += `<tr><td>这次 dispatch</td><td>没有 wave 在这里</td></tr>`;
    return html + '</table>';
  }
  html += `<tr><td>kernel</td><td>${esc(r.kernel)}　第 ${r.iter} 次 launch</td></tr>` +
    `<tr><td>wave</td><td>${p.waves} 个先后在这个 CU 上跑过，同时最多 ${p.most} 个</td></tr>` +
    `<tr><td>时间</td><td>第一个 wave 启动 @ ${tstr(p.first)}，最后一个结束 @ ${tstr(p.last)}</td></tr>`;
  let state;
  if (p.view != null && p.view === st.view) state = '时间线上显示的就是这里';
  else if (p.view != null) state = '单击：时间线切换到这个 SE 的目标 CU';
  else state = `没有逐条指令的 trace（每个 SE 只 trace 一个目标 CU：这次是 CU ${META.target_cu}）。要看它：--cu ${cu} 再跑一次`;
  return html + `<tr><td>trace</td><td>${state}</td></tr></table>`;
}
function renderGraph() {
  const el = $('tab-graph'), runs = DATA.runs;
  const kernels = [...new Set(runs.map(r => r.kernel))];
  const NW = 40, NH = 22, GX = 22, ROW = 44, PADT = 8;
  const labelW = Math.min(190, 16 + 7.3 * Math.max(...kernels.map(k => k.length)));
  const Wd = labelW + runs.length * (NW + GX) + 8, Hd = PADT + kernels.length * ROW;
  const pos = runs.map((r, i) => ({x: labelW + i * (NW + GX), y: PADT + kernels.indexOf(r.kernel) * ROW}));
  let svg = `<svg width="${Wd}" height="${Hd}" xmlns="http://www.w3.org/2000/svg"><defs><marker id="garrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#8a93a2"/></marker></defs>`;
  kernels.forEach((k, j) => {
    const y = PADT + j * ROW + NH / 2;
    svg += `<line x1="${labelW - 6}" y1="${y}" x2="${Wd - 4}" y2="${y}" stroke="#232832"/>` +
      `<text class="glane" x="6" y="${y + 4}"><title>${esc(k)}</title>${esc(k.length > 24 ? k.slice(0, 23) + '…' : k)}</text>`;
  });
  for (let i = 0; i + 1 < runs.length; i++) {                       // execution order
    const a = pos[i], b = pos[i + 1], x1 = a.x + NW, y1 = a.y + NH / 2, x2 = b.x - 2, y2 = b.y + NH / 2;
    const d = y1 === y2 ? `M${x1},${y1} L${x2},${y2}` : `M${x1},${y1} C${x1 + GX * 0.7},${y1} ${x2 - GX * 0.7},${y2} ${x2},${y2}`;
    svg += `<path d="${d}" fill="none" stroke="#8a93a2" stroke-width="1.2" marker-end="url(#garrow)"/>`;
  }
  runs.forEach((r, i) => {
    const p = pos[i], col = KCOLORS[kernels.indexOf(r.kernel) % KCOLORS.length];
    svg += `<g class="gnode${i === st.run ? ' cur' : ''}" data-i="${i}">` +
      `<rect x="${p.x}" y="${p.y}" width="${NW}" height="${NH}" rx="5" fill="${col}" opacity="${r.views.length ? 1 : 0.4}"/>` +
      `<text x="${p.x + NW / 2}" y="${p.y + 15}" text-anchor="middle">#${r.iter}</text>` +
      `<text class="sub" x="${p.x + NW / 2}" y="${p.y + NH + 12}" text-anchor="middle">${shortNs(r.ns)}</text></g>`;
  });
  svg += '</svg>';
  const others = (META.all_dispatches || []).filter(d => !(META.kernels || []).includes(d.kernel));
  // codeql[js/xss-through-dom] all kernel/view strings pass esc(); remaining interpolations are numeric layout values from local report data
  el.innerHTML = `<div id="graphbox">${svg}</div>` +
    `<div class="dim" style="margin-top:6px">每个节点是一次被 trace 的 kernel launch（节点里是第几次，下面是用时），箭头是执行顺序。` +
    `鼠标放上去看详情，单击切换到那一次。` + (others.length ? `这条命令还发起了 ${others.length} 种框架自己的 kernel（共 ${others.reduce((a, d) => a + d.launches, 0)} 次），没有 trace。` : '') + `</div>` +
    `<div style="margin-top:8px">当前：<b>${esc(R.kernel)} 第 ${R.iter} 次 launch</b>　` +
    `<span class="mono">${R.ns != null ? fmtNs(R.ns) : ''}</span>` + (V ? `　<span class="dim">${esc(V.where)}</span>` : '') + `</div>` +
    (R.placement && R.placement.length ?
      `<h3 style="margin-top:12px">这次 dispatch 的 wave 落在哪 <span class="dim">（一格一个 CU 位置；有颜色 = 有 wave 跑过，白框 = 时间线上显示的那个，斜纹 = 这个 SE 没有启用的位置，虚线框 = 还不知道` +
      (R.views.length > 1 ? '；单击不透明的有色格子切换视图' : '') + `）</span></h3>` +
      placementHtml(R, KCOLORS[kernels.indexOf(R.kernel) % KCOLORS.length]) +
      `<div class="dim" style="margin-top:4px">占用记录覆盖被 trace 的 SE 的每个 CU；逐条指令的 trace 只有每个 SE 的目标 CU。trace 配置：${esc(traceCfgText())}。</div>` : '')
    + originHtml();
  el.querySelectorAll('.pcell').forEach(c => {
    const se = +c.dataset.se, cu = +c.dataset.cu;
    c.addEventListener('mousemove', ev => placeTip(cellTipHtml(DATA.runs[st.run], se, cu), ev.clientX, ev.clientY));
    c.addEventListener('mouseleave', hideTip);
    if (c.dataset.v != null) c.addEventListener('click', () => { hideTip(); const v = +c.dataset.v; if (v !== st.view) setRun(st.run, true, v); });
  });
  el.querySelectorAll('.gnode').forEach(g => {
    const i = +g.dataset.i;
    g.addEventListener('click', () => { hideTip(); if (i !== st.run) setRun(i); });
    g.addEventListener('mousemove', ev => placeTip(runTipHtml(runs[i], i), ev.clientX, ev.clientY));
    g.addEventListener('mouseleave', hideTip);
  });
  const cur = el.querySelector('.gnode.cur');
  if (cur && cur.scrollIntoView) cur.scrollIntoView({block: 'nearest', inline: 'nearest'});
}
function depRowsHtml(list, incoming) {
  // list: [[other wave, other instruction, kind]]
  if (!list.length) return '<div class="dim">无</div>';
  let html = '<table class="t"><tr><th>类型</th><th>' + (incoming ? '来自' : '去往') + '</th><th>指令</th><th class="r">cycle</th><th class="r">Δ</th></tr>';
  const sw = P.waves[st.sel.w], tSel = sw.T[st.sel.i];
  list.slice(0, 80).forEach(([ow, oi, kind]) => {
    const w = P.waves[ow];
    const ln = w.L[oi] >= 0 ? LINES[w.L[oi]][0] : '?';
    html += `<tr class="clk" data-w="${ow}" data-i="${oi}"><td><span class="kind ${KIND_CSS[kind]}">${KIND_NAME[kind]}</span></td>` +
      `<td>${esc(waveName(w))}</td><td class="w">${esc(ln)}</td><td class="r">${fmt(dispT(w.T[oi]))}</td><td class="r">${fmt(w.T[oi] - tSel)}</td></tr>`;
  });
  if (list.length > 80) html += `<tr><td colspan="5" class="dim">… 另有 ${list.length - 80} 条</td></tr>`;
  return html + '</table>';
}
/* ---- source panel: pops the whole source file out on the right, live-highlighting the selected instruction's line ------------------------- */
// a disassembly line's source location is written as "file:line"; for inlined code, "inner file:line -> outer file:line".
const MAX_SRC_RENDER = 20000;          // larger files only get a segment around the target line rendered (kernel sources are far smaller than this)
const srcPane = {open: false, file: null, base: 1, last: 0, n: 0, rows: null, marked: [], frames: [], pick: 0, stickyK: 0, ktraceSource: null};

function srcFrames(src) {
  const out = [];
  if (!src) return out;
  for (const part of src.split(' -> ')) {
    const j = part.lastIndexOf(':');
    if (j < 0) continue;
    const file = part.slice(0, j), line = +part.slice(j + 1);
    if (file && line > 0) out.push({file, line});
  }
  return out;
}
function shortN(v) { return v >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : v >= 1e4 ? (v / 1e3).toFixed(1) + 'k' : fmt(v); }

// {file: {line: [execution count, cycles]}} — this view's source-level heat, attributed to the innermost frame
function srcHeat() {
  if (P._heat) return P._heat;
  const h = {};
  for (let i = 0; i < LINES.length; i++) {
    if (!P.lcount[i]) continue;
    const f = srcFrames(LINES[i][L_SRC])[0];
    if (!f) continue;
    const per = h[f.file] || (h[f.file] = {});
    const e = per[f.line] || (per[f.line] = [0, 0]);
    e[0] += P.lcount[i]; e[1] += P.lcyc[i];
  }
  P._heat = h;
  return h;
}
// "file:line" -> disassembly line numbers whose innermost frame falls on this line (global, view-independent)
let SRC_INDEX = null;
function srcIndex() {
  if (SRC_INDEX) return SRC_INDEX;
  SRC_INDEX = new Map();
  for (let i = 0; i < LINES.length; i++) {
    if (LINES[i][L_CLS] < 0) continue;
    const f = srcFrames(LINES[i][L_SRC])[0];
    if (!f) continue;
    const k = f.file + ':' + f.line;
    if (!SRC_INDEX.has(k)) SRC_INDEX.set(k, []);
    SRC_INDEX.get(k).push(i);
  }
  return SRC_INDEX;
}
function defaultSrcFile() {
  const heat = srcHeat();
  let best = null, bv = -1;
  for (const f in heat) {
    let sum = 0;
    for (const l in heat[f]) sum += heat[f][l][1];
    if (sum > bv) { bv = sum; best = f; }
  }
  return best || Object.keys(DATA.sources || {})[0] || null;
}

/* source highlighting: a minimal lexer. The report must be a single offline file, so no external library is used */
const PY_KW = new Set(('False None True and as assert async await break class continue def del elif else except finally for ' +
  'from global if import in is lambda nonlocal not or pass raise return try while with yield match case').split(' '));
const PY_BI = new Set(('self cls print len range int float bool str bytes list dict tuple set frozenset abs min max sum any all ' +
  'enumerate zip sorted reversed isinstance issubclass getattr setattr hasattr super property staticmethod classmethod ' +
  'Exception ValueError TypeError RuntimeError AssertionError __init__ __name__').split(' '));
const C_KW = new Set(('alignas alignof asm auto bool break case catch char class const constexpr const_cast continue decltype ' +
  'default delete do double dynamic_cast else enum explicit export extern false float for friend goto if inline int long ' +
  'mutable namespace new noexcept nullptr operator private protected public register reinterpret_cast return short signed ' +
  'sizeof static static_cast struct switch template this throw true try typedef typeid typename union unsigned using virtual ' +
  'void volatile wchar_t while __global__ __device__ __host__ __shared__ __constant__ __restrict__ __forceinline__ ' +
  'threadIdx blockIdx blockDim gridDim').split(' '));
const C_BI = new Set(('size_t int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t float2 float4 half half2 ' +
  'std string vector').split(' '));
const C_FILE = /\.(c|cc|cpp|cxx|h|hh|hpp|hip|cu|cuh|cl)$/i;
const Q3 = ["'" + "''", '"' + '""'];

function hlLine(s, stRef, KW, BI, isPy) {
  let out = '', i = 0, lastWord = '';
  const put = (c, t) => { out += c ? '<i class="' + c + '">' + esc(t) + '</i>' : esc(t); };
  if (stRef.k) {                                   // a multi-line string / block comment left unterminated on the previous line
    const end = stRef.k === 's3' ? stRef.d : '*/', cls = stRef.k === 's3' ? 'ts' : 'tc';
    const j = s.indexOf(end);
    if (j < 0) { put(cls, s); return out; }
    put(cls, s.slice(0, j + end.length));
    i = j + end.length;
    stRef.k = null;
  }
  while (i < s.length) {
    const ch = s[i], rest = s.slice(i);
    if (isPy && ch === '#') { put('tc', rest); break; }
    if (!isPy && ch === '/' && s[i + 1] === '/') { put('tc', rest); break; }
    if (!isPy && ch === '/' && s[i + 1] === '*') {
      const j = s.indexOf('*/', i + 2);
      if (j < 0) { put('tc', rest); stRef.k = 'bc'; break; }
      put('tc', s.slice(i, j + 2)); i = j + 2; continue;
    }
    const q3 = isPy && Q3.find(d => rest.startsWith(d));
    if (q3) {
      const j = s.indexOf(q3, i + 3);
      if (j < 0) { put('ts', rest); stRef.k = 's3'; stRef.d = q3; break; }
      put('ts', s.slice(i, j + 3)); i = j + 3; continue;
    }
    if (ch === '"' || ch === "'") {
      let j = i + 1;
      while (j < s.length) { if (s[j] === '\\') j += 2; else if (s[j] === ch) { j++; break; } else j++; }
      j = Math.min(j, s.length);
      put('ts', s.slice(i, j)); i = j; continue;
    }
    if (isPy && ch === '@' && /[A-Za-z_]/.test(s[i + 1] || '')) {
      const m = /^@[A-Za-z_][\w.]*/.exec(rest);
      put('td', m[0]); i += m[0].length; lastWord = ''; continue;
    }
    if (ch >= '0' && ch <= '9') {
      const m = /^(0[xXbBoO][0-9a-fA-F_]+|[0-9][0-9_]*\.?[0-9_]*([eE][+-]?[0-9]+)?[fFlLuU]*)/.exec(rest);
      if (m) { put('tn', m[0]); i += m[0].length; lastWord = ''; continue; }
    }
    if (/[A-Za-z_]/.test(ch)) {
      const w = /^[A-Za-z_]\w*/.exec(rest)[0];
      let cls = '';
      if (KW.has(w)) cls = 'tk';
      else if (lastWord === 'def' || lastWord === 'class' || lastWord === 'struct') cls = 'tf';
      else if (BI.has(w)) cls = 'tb';
      else if (/^\s*\(/.test(s.slice(i + w.length))) cls = 'tf';
      put(cls, w); i += w.length; lastWord = w; continue;
    }
    put('', ch); i++;
    if (!/\s/.test(ch)) lastWord = '';
  }
  return out;
}
// highlight the whole file in one pass (multi-line strings / block comments continue across lines); results are cached per file
const hlCache = new Map();
function hlFile(file, text) {
  let got = hlCache.get(file);
  if (got) return got;
  const isPy = !C_FILE.test(file);
  const KW = isPy ? PY_KW : C_KW, BI = isPy ? PY_BI : C_BI;
  const stRef = {k: null, d: ''};
  got = new Array(text.length);
  for (let i = 0; i < text.length; i++) got[i] = hlLine(text[i] || '', stRef, KW, BI, isPy);
  if (hlCache.size > 8) hlCache.clear();
  hlCache.set(file, got);
  return got;
}

function renderSrcFile(file, center) {
  const text = DATA.sources[file];
  const code = $('srccode');
  srcPane.file = file; srcPane.marked = []; srcPane.rows = null; srcPane.base = 1; srcPane.last = 0; srcPane.n = 0;
  srcPane.rendered = true;
  const parts = (file || '').split('/');
  $('srcpath').textContent = parts.length > 2 ? '…/' + parts.slice(-2).join('/') : (file || '');
  $('srcpath').title = file || '';
  if (!text || !text.length) {
    code.innerHTML = `<div id="srcempty">报告里没有这个文件的内容：<br><span class="mono" style="color:#b5bdc9">${esc(file || '(没有源码)')}</span><br><br>` +
      '源码是生成报告时按 rocprofv3 记下的路径读进来的（kernel 要用 <span class="mono">FLYDSL_DEBUG_ENABLE_DEBUG_INFO=1</span> 编，' +
      'trace 时 rocprofv3 会把它拷到 trace 目录）。这一条的源码当时没读到。</div>';
    return;
  }
  const heat = srcHeat()[file] || {};
  const hl = hlFile(file, text);
  const n = text.length;
  let a = 1, b = n;
  if (n > MAX_SRC_RENDER) {                       // only render a segment around the target line
    a = Math.max(1, (center || 1) - (MAX_SRC_RENDER >> 1));
    b = Math.min(n, a + MAX_SRC_RENDER - 1);
  }
  let html = '';
  for (let i = a; i <= b; i++) {
    const h = heat[i];
    html += `<div class="sline${h ? ' hot' : ''}" data-l="${i}"><span class="sn">${i}</span><span class="sh"` +
      (h ? ` title="本视图：这一行的指令执行 ${fmt(h[0])} 次，合计 ${fmt(h[1])} cycles">${shortN(h[1])}` : '>') +
      `</span><span class="st">${hl[i - 1]}</span></div>`;
  }
  code.innerHTML = html;
  srcPane.rows = code.children; srcPane.base = a; srcPane.last = b; srcPane.n = n;
}
// frame 0 of frames is the innermost (the line the instruction really comes from); the rest are the call sites that inlined it
function highlightSrc(frames, scroll) {
  const rows = srcPane.rows;
  srcPane.marked.forEach(el => el.classList.remove('cur', 'outer'));
  srcPane.marked = [];
  if (!rows) return;
  let target = null, first = null;
  frames.forEach((f, k) => {
    if (f.file !== srcPane.file || f.line < srcPane.base || f.line > srcPane.last) return;
    const el = rows[f.line - srcPane.base];
    if (!el || +el.dataset.l !== f.line) return;
    el.classList.add(k === 0 ? 'cur' : 'outer');
    srcPane.marked.push(el);
    if (!first) first = el;
    if (k === srcPane.pick) target = el;
  });
  target = target || first;
  if (scroll && target) {
    const sc = $('srcscroll'), top = target.offsetTop;
    if (top < sc.scrollTop + 8 || top + 17 > sc.scrollTop + sc.clientHeight - 8) sc.scrollTop = Math.max(0, top - sc.clientHeight * 0.38);
  }
}
function renderSrcFrames() {
  const el = $('srcframes'), frames = srcPane.frames;
  if (frames.length < 2) { el.innerHTML = ''; return; }
  el.innerHTML = frames.map((f, k) =>
    `<span class="fr${k === srcPane.pick ? ' on' : ''}" data-k="${k}" title="${esc(f.file)}:${f.line}${k ? '（这条指令被内联到了这里）' : '（指令就来自这一行）'}">` +
    `${k ? '↳' : ''}${esc(f.file.slice(f.file.lastIndexOf('/') + 1))}:${f.line}</span>`).join('');
  el.querySelectorAll('.fr').forEach(c => c.onclick = () => {
    const k = +c.dataset.k, f = frames[k];
    srcPane.stickyK = k; srcPane.pick = k;
    if (f.file !== srcPane.file) renderSrcFile(f.file, f.line);
    renderSrcFrames();
    highlightSrc(frames, true);
  });
}
// called whenever the selected instruction changes: switch file, move the highlight, scroll it into view
function updateSrcPanel(scroll) {
  if (!srcPane.open) return;
  const frames = srcPane.ktraceSource ? [srcPane.ktraceSource] : st.selLine >= 0 ? srcFrames(LINES[st.selLine][L_SRC]) : [];
  srcPane.frames = frames;
  // once the user picks a frame, stick with it (the inline chain is often within one file, so remember the frame index)
  const pick = frames.length ? Math.min(srcPane.stickyK, frames.length - 1) : 0;
  srcPane.pick = pick;
  const file = frames.length ? frames[pick].file : (srcPane.file || defaultSrcFile());
  const line = frames.length ? frames[pick].line : 0;
  if (!srcPane.rendered || file !== srcPane.file ||
      (srcPane.n > MAX_SRC_RENDER && line && (line < srcPane.base || line > srcPane.last))) renderSrcFile(file, line);
  renderSrcFrames();
  highlightSrc(frames, scroll !== false);
}
function openSrc(file, k) {
  if (file) srcPane.ktraceSource = null;
  if (k != null) srcPane.stickyK = k;
  if (!srcPane.open) {
    srcPane.open = true;
    document.body.classList.add('srcon');
    $('bSrc').classList.add('on');
    resizeAll();
  }
  if (file && file !== srcPane.file) renderSrcFile(file, 0);
  updateSrcPanel(true);
}
function closeSrc() {
  srcPane.open = false;
  document.body.classList.remove('srcon');
  $('bSrc').classList.remove('on');
  resizeAll();
}
function toggleSrc() { srcPane.open ? closeSrc() : openSrc(); }
// clicking a source line: jump to the instruction generated from it
$('srccode').addEventListener('click', ev => {
  const row = ev.target.closest('.sline');
  if (!row) return;
  const line = +row.dataset.l;
  const lis = srcIndex().get(srcPane.file + ':' + line) || [];
  if (!lis.length) { toast('这一行没有对应的指令（没生成代码，或者被编译器挪到 / 内联到别处了）'); return; }
  const ran = lis.filter(li => P.lcount[li]);
  const pickFrom = ran.length ? ran : lis;
  if (pickFrom.length > 1) toast(`这一行对应 ${pickFrom.length} 条指令${ran.length ? '（本视图执行过的）' : ''}，跳到第 1 条；汇编里过滤源码行能看全部`);
  selectLine(pickFrom[0], 1);
  renderAsm(true);
});
$('bSrcClose').onclick = closeSrc;

function sourceBox(src) {
  let html = '';
  srcFrames(src).forEach((f, k) => {
    const text = DATA.sources[f.file];
    html += `<div class="dim srcjump" data-file="${esc(f.file)}" data-k="${k}" title="在右侧源码面板里打开整个文件" style="margin-top:4px">` +
      `${k ? '↳ 内联自 ' : ''}${esc(f.file.slice(f.file.lastIndexOf('/') + 1))}:${f.line} ↗</div>`;
    if (text && f.line > 0) {
      const a = Math.max(1, f.line - 2), b = Math.min(text.length, f.line + 2);
      let box = '';
      for (let n = a; n <= b; n++) box += `<span${n === f.line ? ' class="cur"' : ''}>${String(n).padStart(4)}  ${esc(text[n - 1] || '')}\n</span>`;
      html += `<div class="srcbox">${box}</div>`;
    }
  });
  return html;
}
// rocprofv3's own per-line totals of this dispatch (code.json), by line index
function rocLine(li) {
  if (!R._ls) { R._ls = new Map(); for (let k = 0; k < R.ls.length; k += 5) R._ls.set(R.ls[k], R.ls.slice(k + 1, k + 5)); }
  return R._ls.get(li) || null;
}
function renderInst() {
  const el = $('tab-inst');
  if (st.selLine < 0) {
    el.innerHTML = '<div class="dim">在时间线上单击一个色块，或在左侧汇编里单击一行，查看这条指令。<br><br>' +
      '· 单击汇编行：时间线对齐到这条指令的出现位置；再次单击 / <kbd>n</kbd> <kbd>p</kbd> 跳到下一次 / 上一次出现<br>' +
      '· 单击时间线色块：汇编定位到对应行，并画出它的依赖线<br>· 双击色块：放大到这条指令</div>';
    updateSrcPanel();
    return;
  }
  const li = st.selLine, ln = LINES[li], occ = occOf(li), roc = rocLine(li);
  let html = `<h3>指令</h3><div class="mono" style="word-break:break-all;color:#fff">${esc(ln[0])}</div>` +
    `<div style="margin-top:3px"><i class="sw" style="display:inline-block;width:10px;height:10px;border-radius:2px;background:${esc(CLS[ln[L_CLS]].color)}"></i> ${esc(CLS[ln[L_CLS]].label)}` +
    ` <span class="dim">· 行 #${li} · 0x${ln[L_ADDR].toString(16)} · ${esc(FNS[ln[L_FN]] || '')}</span></div>` +
    `<div style="margin-top:3px">汇编里（从上到下）：<b>${ordText(ln)}</b></div>`;
  if (ln[L_X]) {
    const m = (META.matrix || {})[mnem(ln[0])] || {};
    html += `<div style="margin-top:3px">matrix 管线：每条占 <b>${ln[L_X]}</b> cycles <span class="tag der">${esc(m.origin || '指令表')}</span>` +
      (m.mode != null ? ` <span class="dim">trace 核对：同一 SIMD 上相邻两条的发射间隔众数 ${m.mode}（${(m.share * 100).toFixed(1)}%），最小 ${m.min}</span>` : '') + `</div>`;
  }
  html += `<h3>本视图合计 <span class="dim">（${V ? esc(V.where) : ''} 上被 trace 的 ${P.waves.length} 个 wave）</span></h3>` +
    `<table class="t"><tr><th></th><th class="r">次数</th><th class="r">总 cycles</th><th class="r">总 stall</th><th class="r">总 idle</th><th class="r">平均 cycles</th><th class="r">平均 stall</th></tr>` +
    `<tr><td class="dim">本视图</td><td class="r">${fmt(P.lcount[li])}</td><td class="r">${fmt(P.lcyc[li])}</td><td class="r">${fmt(P.lstall[li])}</td><td class="r">${fmt(P.lidle[li])}</td>` +
    `<td class="r">${P.lcount[li] ? (P.lcyc[li] / P.lcount[li]).toFixed(1) : '–'}</td><td class="r">${P.lcount[li] ? (P.lstall[li] / P.lcount[li]).toFixed(1) : '–'}</td></tr>` +
    (roc ? `<tr><td class="dim" title="rocprofv3 写的 code.json：这次 dispatch 所有被 trace 的 SE 合计">rocprofv3 code.json</td><td class="r">${fmt(roc[0])}</td><td class="r">${fmt(roc[1])}</td><td class="r">${fmt(roc[2])}</td><td class="r">${fmt(roc[3])}</td>` +
      `<td class="r">${roc[0] ? (roc[1] / roc[0]).toFixed(1) : '–'}</td><td class="r">${roc[0] ? (roc[2] / roc[0]).toFixed(1) : '–'}</td></tr>` : '') + `</table>`;
  if (st.sel) {
    const w = P.waves[st.sel.w], i = st.sel.i, k = P.key(st.sel.w, i), E = P.edges;
    html += `<h3>选中的这一次 <span class="dim">(${st.occK + 1} / ${occ.length})</span></h3>` +
      `<table class="t"><tr><td class="dim">位置</td><td>${esc(waveLong(w))}</td></tr>` +
      `<tr><td class="dim">时刻</td><td>${fmt(dispT(w.T[i]))} → ${fmt(dispT(w.T[i] + w.D[i]))}` + (R.freq ? `　<span class="dim">${fmtNs(nsOf(w.T[i]))}</span>` : '') + `</td></tr>` +
      `<tr><td class="dim">trace 类别</td><td>${esc(CATS[w.K[i]] || w.K[i])}${w.K[i] === 7 ? '（分支：跳转）' : w.K[i] === 8 ? '（分支：不跳）' : ''}</td></tr>` +
      timingRows(w, i).replace(/<td>/g, '<td class="w">').replace(/<tr><td class="w">/g, '<tr><td class="dim">') + `</table>`;
    const reg = regEdges(st.sel.w, i);
    const inc = (P.inAdj.get(k) || []).map(e => [E.F[e], E.I[e], E.K[e]]).concat(reg.filter(r => r[1] === i).map(r => [st.sel.w, r[0], 2]));
    const outg = (P.outAdj.get(k) || []).map(e => [E.T[e], E.J[e], E.K[e]]).concat(reg.filter(r => r[0] === i).map(r => [st.sel.w, r[1], 2]));
    html += `<h3>它依赖于</h3>` + depRowsHtml(inc, true);
    if (!w.B[i]) {
      const gates = gatesOf(st.sel.w, i);
      if (gates.length) {
        html += `<h3>前置阻塞点 <span class="dim">（同一 wave 里紧挨在它前面的等待：等待放行后它才发射；白色虚线）</span></h3>` +
          '<table class="t"><tr><th>等待指令</th><th class="r">cycle</th><th class="r">阻塞</th><th>它在等</th></tr>';
        gates.forEach(j => {
          const ins = P.inAdj.get(P.key(st.sel.w, j)) || [];
          const srcs = ins.map(e => { const sw = P.waves[E.F[e]]; return `<span class="kind ${KIND_CSS[E.K[e]]}">${KIND_NAME[E.K[e]]}</span> ${esc(waveName(sw))}: ${esc(mnem(LINES[sw.L[E.I[e]]][0]))} @${fmt(dispT(sw.T[E.I[e]]))}`; });
          html += `<tr class="clk" data-w="${st.sel.w}" data-i="${j}"><td class="w">${esc(LINES[w.L[j]][0])}</td><td class="r">${fmt(dispT(w.T[j]))}</td><td class="r">${fmt(w.S[j])}</td><td class="w" style="font-family:system-ui">${srcs.slice(0, 12).join('<br>') + (srcs.length > 12 ? `<br>… 共 ${srcs.length} 条` : '') || '<span class="dim">–</span>'}</td></tr>`;
        });
        html += '</table>';
      }
    }
    html += `<h3>依赖它的</h3>` + depRowsHtml(outg, false);
  } else if (!occ.length) {
    html += '<div class="note">本视图里没有执行这条指令。</div>';
  }
  const marked = userMarks.findIndex(m => m.line === li);
  html += `<div style="margin-top:8px">` + (marked >= 0 ? `已标记为 <b>${esc(userMarks[marked].name)}</b> <button id="bUnmark">取消标记</button>` :
    `<button id="bMark" title="在时间线上标出每个 wave 第一次执行到这一行的时刻；“标记”页里可以量两个标记之间的 cycles">在这一行加标记</button>`) + `</div>`;
  if (ln[L_SRC]) html += `<h3>源码 <button id="bSrcOpen" style="font-weight:400" title="右侧弹出整个文件，可以上下翻；换一条指令时高亮会跟着走">看完整上下文 ↗</button></h3>` + sourceBox(ln[L_SRC]);
  // codeql[js/xss-through-dom] source/ISA panel strings pass esc(); remaining interpolations are numeric fields of the local report payload
  el.innerHTML = html;
  el.querySelectorAll('tr.clk').forEach(tr => tr.onclick = () => selectInstance(+tr.dataset.w, +tr.dataset.i, {focus: true, scrollRow: true, scrollAsm: true}));
  if ($('bMark')) $('bMark').onclick = () => {
    const def = mnem(ln[0]) + ' #' + ln[L_NTH] + (ln[L_SRC] ? ' (' + srcShort(ln[L_SRC]) + ')' : '');
    const name = window.prompt(KPERF_I18N.t('标记的名字'), def);
    if (name) addMark(li, name);
  };
  if ($('bUnmark')) $('bUnmark').onclick = () => removeMark(marked);
  if ($('bSrcOpen')) $('bSrcOpen').onclick = () => openSrc();
  el.querySelectorAll('.srcjump').forEach(d => d.onclick = () => openSrc(d.dataset.file, +d.dataset.k));
  updateSrcPanel();
}
function renderMarks() {
  const el = $('tab-mark'), pts = P.points;
  const dot = p => `<span style="color:${p.kind === 'host' ? MARK_H : MARK_K}">▼</span>`;
  const ke = P.ktrace.events;
  let html = '';
  if (ke.length || P.ktrace.note) {
    html += `<h3>FlyDSL KTRACE <span class="dim">（${fmt(ke.length)} 个 mark / range）</span></h3>`;
    html += `<div class="ktrace-controls"><label><input id="cKtraceOverlay" type="checkbox"${st.showKtrace ? ' checked' : ''}> ` +
      (KPERF_I18N.lang === 'en' ? 'Show KTRACE on timeline' : '在 timeline 显示 KTRACE') + '</label>' +
      `<span class="dim">${st.showKtrace ? (KPERF_I18N.lang === 'en' ? 'On' : '已开启') : (KPERF_I18N.lang === 'en' ? 'Off' : '已关闭')}</span></div>` +
      `<div class="ktrace-label-hint dim">${KPERF_I18N.lang === 'en' ?
        `Check labels independently (${st.ktraceLabels.size} enabled).` : `各标签独立勾选，可任意组合（已勾选 ${st.ktraceLabels.size} 项）。`}</div>`;
    const selected = ke.find(event => event.id === st.ktraceSelected);
    const names = new Map();
    for (const event of ke) {
      const key = `${event.kind}\0${event.name}`;
      if (!names.has(key)) names.set(key, {name: event.name, kind: event.kind, count: 0, representative: event});
      const group = names.get(key);
      group.count++;
      if (ktraceWave(event) && !ktraceWave(group.representative)) group.representative = event;
    }
    const summaries = [...names.values()].sort((a, b) => (a.kind !== 'mark') - (b.kind !== 'mark'));
    html += '<table class="t ktrace-summary"><thead><tr><th>' + (KPERF_I18N.lang === 'en' ? 'Event' : '事件') +
      '</th><th class="r">' + (KPERF_I18N.lang === 'en' ? 'Count' : '数量') +
      '</th><th class="r">' + (KPERF_I18N.lang === 'en' ? 'Sample cycle' : '代表 cycle') + '</th><th class="r">payload</th></tr></thead><tbody>';
    for (const group of summaries) {
      const active = selected && selected.name === group.name && selected.kind === group.kind;
      const event = active ? selected : group.representative;
      const payload = event.payload == null ? '–' : typeof event.payload === 'string' ? event.payload : JSON.stringify(event.payload);
      const enabled = st.ktraceLabels.has(ktraceLabelKey(group.name, group.kind));
      const toggleLabel = KPERF_I18N.lang === 'en' ? `Show ${group.name} (${group.kind}) on timeline` : `在 timeline 显示 ${group.name}（${group.kind}）`;
      html += `<tr data-i18n-skip data-kt-summary="${esc(group.name)}" data-kind="${esc(group.kind)}" data-kt-pick="${event.id}" class="clk${active ? ' ktrace-picked' : ''}">` +
        `<td><div class="ktrace-choice"><input type="checkbox" data-kt-toggle data-kt-name="${esc(group.name)}" data-kt-kind="${esc(group.kind)}"` +
        ` aria-label="${esc(toggleLabel)}" title="${esc(toggleLabel)}"${enabled ? ' checked' : ''}>` +
        `<button type="button" data-kt-name="${esc(group.name)}" data-kt-kind="${esc(group.kind)}" class="${active ? 'on' : ''}" title="${KPERF_I18N.lang === 'en' ? 'View event details' : '查看事件详情'}">` +
        `${group.kind === 'mark' ? '◆' : '▰'} ${esc(group.name)}</button></div></td>` +
        `<td class="r">${fmt(group.count)}</td><td class="r" data-field="cycle">${fmt(dispT(event.start))}</td>` +
        `<td class="r" data-field="payload" title="${esc(payload)}">${esc(payload.slice(0, 80))}</td></tr>`;
    }
    html += '</tbody></table>';
    if (selected) {
      const source = ktraceSource(selected);
      const payload = selected.payload == null ? '' : typeof selected.payload === 'string' ? selected.payload : JSON.stringify(selected.payload);
      html += `<div id="ktrace-detail" class="ktrace-detail" data-i18n-skip data-kind="${esc(selected.kind)}"><strong>${selected.kind === 'range' ? '▰' : '◆'} ${esc(selected.name)} · ${esc(selected.kind)}</strong>` +
        `<div class="mono">${fmt(dispT(selected.start))}${selected.end == null ? '' : ' → ' + fmt(dispT(selected.end))} cycles</div>` +
        (selected.kind === 'range' ? `<div class="mono">${ktraceDuration(selected)}</div>` : '') +
        (payload ? `<div>payload: <span class="mono">${esc(payload.slice(0, 320))}</span></div>` : '') +
        `<div class="dim">${esc(ktraceLocation(selected))}</div>` +
        (source ? `<div class="mono">${esc(srcShort(`${source.file}:${source.line}`))}</div>` : '') + '</div>';
    }
    if (ke.length) {
      const limit = renderMarks.ktraceLimit || 200;
      let filtered = st.ktraceFilter ? ke.filter(event => event.name === st.ktraceFilter.name && event.kind === st.ktraceFilter.kind) : ke;
      if (selected && filtered.includes(selected)) filtered = [selected, ...filtered.filter(event => event.id !== selected.id)];
      html += `<h3>${st.ktraceFilter ? `<span data-i18n-skip>${esc(st.ktraceFilter.name)}</span>` : (KPERF_I18N.lang === 'en' ? 'All events' : '全部事件')} · ${fmt(filtered.length)}` +
        (st.ktraceFilter ? ` <button id="bKtraceAll">${KPERF_I18N.lang === 'en' ? 'Show all events' : '显示全部事件'}</button>` : '') + '</h3>';
      html += '<div class="ktrace-scroll"><table class="t ktrace-table"><tr><th></th><th>名字</th><th>源码</th><th>位置</th><th>ATT wave</th><th class="r">开始 cycle</th><th class="r">结束 cycle</th><th class="r">区间</th></tr>';
      for (const event of filtered.slice(0, limit)) {
        const selected = event.id === st.ktraceSelected, source = ktraceSource(event);
        html += `<tr class="clk${selected ? ' ktrace-picked' : ''}" data-kt="${event.id}">` +
          `<td style="color:${ktraceColor(event)}">${event.kind === 'range' ? '▰' : '◆'}</td>` +
          `<td class="w" style="font-family:system-ui"><span class="isa">${esc(event.name)}</span></td>` +
          `<td class="w" data-i18n-skip>${source ? esc(srcShort(`${source.file}:${source.line}`)) : '–'}</td>` +
          `<td class="w" data-i18n-skip>${esc(ktraceLocation(event))}</td>` +
          `<td class="w">${ktraceWave(event) ? esc(waveName(ktraceWave(event))) : '–'}</td>` +
          `<td class="r">${fmt(dispT(event.start))}</td>` +
          `<td class="r">${event.end == null ? '' : fmt(dispT(event.end))}</td>` +
          `<td class="r">${event.kind === 'range' ? ktraceDuration(event) : ''}</td></tr>`;
      }
      html += '</table></div>';
      if (limit < filtered.length) html += `<button id="bKtraceMore">${KPERF_I18N.lang === 'en' ?
        `Show ${fmt(Math.min(200, filtered.length - limit))} more events` : `再显示 ${fmt(Math.min(200, filtered.length - limit))} 条`}</button>`;
    }
    html += '<div class="dim" style="margin:4px 0 7px">时间已换算到本次 ATT 的 cycle 轴；位置是 KTRACE 原始记录。经核对匹配的事件高亮对应的 ATT wave 行；其他事件可能在当前视图的目标 CU 之外，只显示全局时间标记。range 的 cycles 是按 shader clock 频率估算。</div>';
    if (P.ktrace.note) html += `<div class="note">${esc(P.ktrace.note)}</div>`;
  }
  html += '<h3>' + (KPERF_I18N.lang === 'en' ? 'ATT boundaries and code-line marks' : 'ATT 边界与代码行标记') + ' <span class="dim">（单击一行跳到那里）</span></h3>' +
    '<table class="t"><tr><th></th><th>名字</th><th class="r">cycle</th><th class="r">距第一个点</th><th class="r">最晚的 wave</th><th>说明</th><th></th></tr>';
  pts.forEach((p, i) => {
    const note = p.kind === 'host' ? (p.note || '') : `本视图 ${p.all.length} 个 wave 第一次执行到 #${p.line} ${mnem(LINES[p.line][0])}`;
    html += `<tr class="clk" data-p="${i}"><td>${dot(p)}</td><td style="font-family:system-ui">${esc(p.name)}</td><td class="r">${fmt(dispT(p.t))}</td>` +
      `<td class="r">+${fmt(p.t - pts[0].t)}</td><td class="r">${p.tLast !== p.t ? fmt(dispT(p.tLast)) : ''}</td><td class="w" style="font-family:system-ui">${esc(note)}</td>` +
      `<td>${p.kind === 'kernel' ? `<button data-del="${p.id}">删</button>` : ''}</td></tr>`;
  });
  html += '</table>';
  (P.deadMarks || []).forEach(p => { html += `<div class="note">标记 “${esc(p.name)}”（#${p.line} ${esc(mnem(LINES[p.line][0]))}）在本视图里没有执行到。 <button data-del="${p.id}">删</button></div>`; });
  const span = (a, b) => `<td class="r">${fmt(b.t - a.t)}</td><td class="r">${R.freq ? fmtNs(nsOf(b.t - a.t)) : ''}</td><td class="r">${b.tLast !== b.t ? fmt(b.tLast - a.t) : ''}</td>`;
  if (pts.length > 1) {
    html += '<h3>区间 <span class="dim">（从前一个点最早到达，到后一个点最早 / 最晚到达）</span></h3>' +
      '<table class="t"><tr><th>从</th><th>到</th><th class="r">cycles</th><th class="r">时间</th><th class="r">到最晚的 wave</th><th></th></tr>';
    for (let i = 0; i + 1 < pts.length; i++) {
      html += `<tr><td style="font-family:system-ui">${dot(pts[i])} ${esc(pts[i].name)}</td><td style="font-family:system-ui">${dot(pts[i + 1])} ${esc(pts[i + 1].name)}</td>` +
        span(pts[i], pts[i + 1]) + `<td><button data-a="${i}" data-b="${i + 1}">只看这段</button></td></tr>`;
    }
    html += '</table>';
  }
  if (pts.length > 2) {
    const opts = pts.map((p, i) => `<option value="${i}">${esc(p.name)}</option>`).join('');
    html += `<div style="margin-top:8px">自选：从 <select id="mkA">${opts}</select> 到 <select id="mkB">${opts}</select> ` +
      `<b id="mkSpan" class="mono"></b> <button id="mkGo">只看这段</button></div>`;
  }
  html += `<div class="dim" style="margin-top:8px;line-height:1.7">${dot({kind: 'host'})} 这次 dispatch 的边界：占用记录里第一个 wave 启动、最后一个 wave 结束。<br>` +
    `${dot({kind: 'kernel'})} 代码行标记：在汇编里选中一行，到“指令详情”页点“在这一行加标记”。每个 wave 第一次执行到这一行的时刻会标在时间线上，` +
    `这里给出最早 / 最晚的 wave 和标记之间的 cycles。标记记在这个浏览器里（localStorage），不改 kernel、不用重跑：` +
    `真机 trace 给每条指令都记了时刻和源码行，任何一行都能当标记。</div>`;
  // codeql[js/xss-through-dom] marker panel html mixes fixed literals with numeric cycle counts from the local report payload
  el.innerHTML = html;
  if ($('cKtraceOverlay')) $('cKtraceOverlay').onchange = event => setKtraceOverlay(event.target.checked);
  el.querySelectorAll('input[data-kt-toggle]').forEach(input => input.onchange = () => setKtraceLabel(input.dataset.ktName, input.dataset.ktKind, input.checked));
  el.querySelectorAll('tr[data-kt-pick]').forEach(row => row.onclick = click => {
    if (click.target.closest('input[data-kt-toggle]')) return;
    const event = ke.find(event => event.id === +row.dataset.ktPick);
    if (event) selectKtrace(event, true);
  });
  el.querySelectorAll('tr[data-kt]').forEach(tr => tr.onclick = () => {
    const event = ke.find(e => e.id === +tr.dataset.kt);
    if (event) selectKtrace(event, true);
  });
  if ($('bKtraceMore')) $('bKtraceMore').onclick = () => { renderMarks.ktraceLimit = (renderMarks.ktraceLimit || 200) + 200; renderMarks(); };
  if ($('bKtraceAll')) $('bKtraceAll').onclick = () => { st.ktraceFilter = null; renderMarks.ktraceLimit = 200; renderMarks(); };
  const zoomTo = (a, b) => { const lo = Math.min(pts[a].t, pts[b].t), hi = Math.max(pts[a].tLast, pts[b].tLast), m = Math.max(8, (hi - lo) * 0.04); setView(lo - m, hi + m, true); };
  el.querySelectorAll('tr.clk[data-p]').forEach(tr => tr.onclick = ev => { if (ev.target.tagName === 'BUTTON') return; const p = pts[+tr.dataset.p]; focusTime(p.t, 1, false); });
  el.querySelectorAll('button[data-a]').forEach(b => b.onclick = () => zoomTo(+b.dataset.a, +b.dataset.b));
  el.querySelectorAll('button[data-del]').forEach(b => b.onclick = () => removeMark(+b.dataset.del));
  if (pts.length > 2) {
    const A = $('mkA'), B = $('mkB'); B.value = String(pts.length - 1);
    const upd = () => { const a = pts[+A.value], b = pts[+B.value]; $('mkSpan').textContent = `${fmt(Math.abs(b.t - a.t))} cycles` + (R.freq ? ' = ' + fmtNs(nsOf(Math.abs(b.t - a.t))) : '') + (b.tLast !== b.t ? `（到最晚的 wave ${fmt(Math.abs(b.tLast - a.t))}）` : ''); };
    A.onchange = B.onchange = upd; upd();
    $('mkGo').onclick = () => zoomTo(+A.value, +B.value);
  }
}
function renderHot() {
  const el = $('tab-hot');
  const idx = [];
  for (let i = 0; i < LINES.length; i++) if (P.lcount[i]) idx.push(i);
  const mode = renderHot.mode || 'cyc';
  const val = mode === 'cyc' ? P.lcyc : mode === 'stall' ? P.lstall : mode === 'idle' ? P.lidle : P.lcount;
  idx.sort((a, b) => val[b] - val[a]);
  let total = 0, totalStall = 0; for (const i of idx) { total += P.lcyc[i]; totalStall += P.lstall[i]; }
  // the same, per mnemonic
  const byMn = new Map();
  for (const i of idx) { const m = mnem(LINES[i][0]); const a = byMn.get(m) || [0, 0, 0, 0, LINES[i][L_CLS]]; a[0] += P.lcount[i]; a[1] += P.lcyc[i]; a[2] += P.lstall[i]; a[3]++; byMn.set(m, a); }
  const mns = [...byMn.entries()].sort((a, b) => b[1][mode === 'cnt' ? 0 : mode === 'stall' ? 2 : 1] - a[1][mode === 'cnt' ? 0 : mode === 'stall' ? 2 : 1]);
  let html = `<div style="margin-bottom:6px">排序：<button data-m="cyc" class="${mode === 'cyc' ? 'on' : ''}">总 cycles</button> <button data-m="stall" class="${mode === 'stall' ? 'on' : ''}">总 stall</button> <button data-m="idle" class="${mode === 'idle' ? 'on' : ''}">总 idle</button> <button data-m="cnt" class="${mode === 'cnt' ? 'on' : ''}">次数</button> ` +
    `<span class="dim">本视图所有被 trace 的 wave；cycles / stall 是 rocprofv3 的 Latency / Stall；单击跳到该指令</span></div>`;
  html += '<h3>按助记符</h3><table class="t"><tr><th></th><th>助记符</th><th class="r">汇编行数</th><th class="r">次数</th><th class="r">cycles</th><th class="r">占比</th><th class="r">stall</th><th class="r">stall 占比</th><th class="r">平均 cycles</th><th class="r">平均 stall</th></tr>';
  mns.slice(0, 14).forEach(([m, a]) => {
    html += `<tr class="clk" data-q="${esc(m)}"><td><i class="sw" style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${esc(CLS[a[4]].color)}"></i></td><td>${esc(m)}</td><td class="r">${a[3]}</td>` +
      `<td class="r">${fmt(a[0])}</td><td class="r">${fmt(a[1])}</td><td class="r">${pct(a[1], total)}</td><td class="r">${fmt(a[2])}</td><td class="r">${pct(a[2], totalStall)}</td>` +
      `<td class="r">${(a[1] / a[0]).toFixed(1)}</td><td class="r">${(a[2] / a[0]).toFixed(1)}</td></tr>`;
  });
  html += '</table><h3>按汇编行</h3>';
  html += '<table class="t"><tr><th class="r">#</th><th></th><th>指令</th><th class="r">第几条</th><th class="r">次数</th><th class="r">cycles</th><th class="r">占比</th><th class="r">stall</th><th class="r">idle</th><th>源码行</th></tr>';
  idx.slice(0, 60).forEach(i => {
    const ln = LINES[i];
    html += `<tr class="clk" data-i="${i}"><td class="r dim">${i}</td><td><i class="sw" style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${esc(CLS[ln[L_CLS]].color)}"></i></td>` +
      `<td class="w">${esc(ln[0].length > 70 ? ln[0].slice(0, 69) + '…' : ln[0])}</td><td class="r dim">${ln[L_NTH]}/${ln[L_CNT]}</td><td class="r">${fmt(P.lcount[i])}</td><td class="r">${fmt(P.lcyc[i])}</td><td class="r">${pct(P.lcyc[i], total)}</td><td class="r">${fmt(P.lstall[i])}</td><td class="r">${fmt(P.lidle[i])}</td><td class="dim">${esc(srcShort(ln[L_SRC]))}</td></tr>`;
  });
  // codeql[js/xss-through-dom] table cells pass esc(); remaining interpolations are numeric fields of the local report payload
  el.innerHTML = html + '</table>';
  el.querySelectorAll('button[data-m]').forEach(b => b.onclick = () => { renderHot.mode = b.dataset.m; renderHot(); });
  el.querySelectorAll('tr.clk[data-i]').forEach(tr => tr.onclick = () => { selectLine(+tr.dataset.i, 1); renderAsm(true); });
  el.querySelectorAll('tr.clk[data-q]').forEach(tr => tr.onclick = () => { $('iFilter').value = tr.dataset.q; buildAsmRows(); renderAsm(); asmscroll.scrollTop = 0; });
}
// class cycles per SIMD inside [a, b): instructions are clipped to the window
function windowStats(a, b) { return KPERF_FORMULAS.windowStats(P, NCLS, STATES.length, a, b); }
/* self-check: under the priority accounting each cycle is counted exactly once — per-class sum + no-instruction cycles must equal the range length exactly */
function selfCheck(Q) {
  const bad = [];
  const line = Q.map(s => {
    const tot = s.exec.reduce((x, y) => x + y, 0), sum = tot + s.idle;
    if (sum !== s.span) bad.push(s.g.label);
    return `${esc(s.g.label)}: ${fmt(tot)} + ${fmt(s.idle)} = ${fmt(sum)}`;
  }).join(' ； ');
  return `<div style="margin-top:6px;color:${bad.length ? '#ff6b6b' : '#7fd17f'}">` +
    (bad.length ? `⚠ 自检没过（${esc(bad.join(', '))}）：` : '✔ 自检：每个 cycle 恰好算一次 —— ') +
    `各类之和 + 没有指令占用 == 范围长度 ${fmt(Q.length ? Q[0].span : 0)}<br>` +
    `<span class="mono dim">${line}</span></div>`;
}

/* ---- the second statistics accounting: count each cycle only once, by legend priority ---------
   the original accounting accumulates each instruction class's occupancy separately. These
   occupancies are on **different resources**: while an MFMA occupies the SIMD's matrix pipe for
   16 cycles, the same wave (and other waves on the same SIMD) still issues ds_read / buffer_load.
   so the columns can add up to more than the elapsed time — not a miscalculation, they genuinely
   run in parallel. this accounting asks it differently: **count each cycle only once**, attributed
   to whichever class was occupying then and sits leftmost in the legend (legend left-to-right is
   the priority: matrix > LDS > VMEM > VALU > …). The columns add up to ≤ the elapsed time; the
   remainder is "no instruction occupying". */
function priorityStats(a, b) { return KPERF_FORMULAS.priorityStats(P, NCLS, st.clsOn, a, b); }

/* ---- matrix core utilization ---------------------------------------------------------------- */
const mxDerive = KPERF_FORMULAS.mxDerive;
// cycle-weighted: Σbusy ÷ Σcapacity. Not an average of the per-CU percentages — that would over-amplify CUs with short windows
const mxTotal = KPERF_FORMULAS.mxTotal;
function mxSimdRows() { return KPERF_FORMULAS.mxSimdRows(V); }
function mxCuRows() { return KPERF_FORMULAS.mxCuRows(R); }
const upct = v => (100 * v).toFixed(1) + '%';
function ubar(u, w) {
  const col = u >= 0.75 ? '#7ee787' : u >= 0.5 ? '#f2cc60' : '#ff8f87';
  return `<div class="bar" style="min-width:${w || 110}px"><i style="width:${Math.min(100, 100 * u).toFixed(1)}%;background:${col}"></i></div>`;
}
function mxTable(rows, head, withBar, extra) {
  const t = mxTotal(rows);
  let html = `<table class="t"><tr><th>${head}</th>` + (withBar ? '<th>② 可视排序</th>' : '') +
    `<th class="r">管线忙</th><th class="r" title="管线忙 ÷ (第一条 → 最后一条执行完) ÷ 管线数">① 繁忙窗口内</th>` +
    `<th class="r" title="管线忙 ÷ (第一个 wave 启动 → 最后一个 wave 结束) ÷ 管线数">② 整个 wave 窗口</th>` +
    `<th class="r">prologue</th><th class="r">epilogue</th>${extra || ''}</tr>`;
  rows.forEach(r => {
    html += `<tr${r.traced ? ' style="color:#fff"' : ''}><td>${esc(r.name)}${r.traced ? ' <span class="dim">(被 trace)</span>' : ''}</td>` +
      (withBar ? `<td style="width:26%">${ubar(r.u2)}</td>` : '') +
      `<td class="r">${fmt(r.busy)}</td><td class="r">${upct(r.u1)}</td><td class="r">${upct(r.u2)}</td>` +
      `<td class="r">${fmt(r.pro)}</td><td class="r">${fmt(r.epi)}</td>` +
      (extra ? `<td class="r">${r.waves == null ? '' : fmt(r.waves)}</td>` : '') + '</tr>';
  });
  html += `<tr style="border-top:2px solid #3a4252"><td><b>合计（按 cycle 加权）</b></td>` + (withBar ? `<td>${ubar(t.u2)}</td>` : '') +
    `<td class="r"><b>${fmt(t.busy)}</b></td><td class="r"><b>${upct(t.u1)}</b></td><td class="r"><b>${upct(t.u2)}</b></td>` +
    `<td class="r">${fmt(t.pro)}</td><td class="r">${fmt(t.epi)}</td>${extra ? '<td></td>' : ''}</tr></table>`;
  return html;
}
function renderMatrixSection() {
  const simds = mxSimdRows(), cus = mxCuRows();
  if (!simds.length && !cus.length) return '';
  const unit = 'MFMA';
  let html = `<h3>matrix core（${unit}）利用率 <span class="dim">（整次 dispatch，不随上面的“当前视窗”变）</span></h3>` +
    `<div class="dim" style="margin-bottom:5px;line-height:1.7">` +
    `<b>口径①</b> 管线忙 ÷（第一条 ${unit} <b>开始执行</b> → 最后一条 <b>执行完</b>）；` +
    `<b>口径②</b> 管线忙 ÷（第一个 wave 启动 → 最后一个 wave 结束）。②的分母比①多出 prologue 和 epilogue，所以 <b>①≥②</b>。` +
    `分母都按管线数折算（一个 SIMD 一条 matrix 管线，一个 CU 四条）。` +
    `<b>prologue</b> = 这段里从开头到第一条 ${unit} 开始执行；<b>epilogue</b> = 最后一条执行完到结尾。</div>`;
  if (simds.length) {
    html += mxTable(simds, `被 trace 的 CU（${V ? esc(V.where) : ''}）的每个 SIMD`, false);
    html += `<div class="dim">指令级、精确：每条 ${unit} 占管线的 cycles 来自指令周期表（已用 trace 核对），` +
      `wave 窗口来自这个 SIMD 上第一个 wave 启动 / 最后一个 wave 结束。</div>`;
  }
  if (cus.length) {
    const mode = renderStat.mxSort || 'u2';
    const sorted = cus.slice().sort((x, y) => mode === 'cu' ? (x.se - y.se || x.cu - y.cu) : (y[mode] - x[mode]));
    const t = mxTotal(cus);
    const nse = new Set(cus.map(c => c.se)).size, allse = LV.se || nse;
    html += `<h3 style="margin-top:12px">每个 CU <span class="dim">（${cus.length} 个，被 trace 的 ${nse} 个 SE 的全部 CU` +
      (nse < allse ? `；整机 ${LV.cu || '?'} 个 CU，要全覆盖用 --se all 重跑` : '') + `）</span> ` +
      `<span style="font-weight:400">排序：<button data-mxs="u2" class="${mode === 'u2' ? 'on' : ''}">② 利用率</button> ` +
      `<button data-mxs="u1" class="${mode === 'u1' ? 'on' : ''}">① 利用率</button> ` +
      `<button data-mxs="cu" class="${mode === 'cu' ? 'on' : ''}">CU 编号</button></span></h3>`;
    html += mxTable(sorted, 'CU', true, '<th class="r">wave 数</th>');
    html += `<div class="dim">这一张来自 <b>trace 自带的计数器流</b>（${esc((R.mx || {}).counter || '')}，硬件按 CU 数，每 ` +
      `${fmt((R.mx || {}).period || 0)} clocks 一个采样），所以每个 CU 都有，不只被 trace 的那个；` +
      `第一条 / 最后一条 ${unit} 的时刻精度就是一个采样周期。</div>`;
    // the traced CU: instruction-level vs counter stream, cross-checked against each other
    const tr = cus.find(c => c.traced), si = mxTotal(simds);
    if (tr && si.busy) {
      const d = tr.busy / si.busy - 1;
      html += `<div class="${Math.abs(d) < 0.005 ? 'okbox' : 'note'}" style="margin-top:6px">` +
        `核对：被 trace 的 ${esc(tr.name)}，指令级算出来管线忙 <b>${fmt(si.busy)}</b> cycles，` +
        `计数器流数出来 <b>${fmt(tr.busy)}</b> cycles，` +
        (Math.abs(d) < 0.005 ? '<b>两边一致</b>（指令周期表在这台机器上是对的）。' : `差 ${(d * 100).toFixed(2)}%。`) + '</div>';
    }
    // assessment
    const best = cus.reduce((p, c) => c.u2 > p.u2 ? c : p), worst = cus.reduce((p, c) => c.u2 < p.u2 ? c : p);
    const low = cus.filter(c => c.u2 < t.u2 * 0.9).sort((x, y) => x.u2 - y.u2);
    const items = [];
    items.push(`整体（按 cycle 加权，不是把各 CU 的百分比平均）：<b>口径② ${upct(t.u2)}</b>，口径① ${upct(t.u1)}。`);
    items.push(`两个口径差 ${upct(t.u1 - t.u2)}，差的就是 prologue + epilogue：` +
      `prologue 占 wave 窗口的 ${pct(t.pro, t.win)}（平均 ${fmt(t.pro / cus.length)} cycles），` +
      `epilogue 占 ${pct(t.epi, t.win)}（平均 ${fmt(t.epi / cus.length)} cycles）。`);
    items.push(`繁忙窗口里还有 <b>${upct(1 - t.u1)}</b> 的 matrix 管线空着 —— 这部分是 ${unit} 之间的空隙` +
      `（等 LDS / 访存、barrier、发射不过来），放大时间线看哪一类在那儿就知道卡在什么上。`);
    if (cus.length > 1) {
      items.push(`CU 之间：最高 ${esc(best.name)} ${upct(best.u2)}，最低 ${esc(worst.name)} ${upct(worst.u2)}，` +
        `相差 ${upct(best.u2 - worst.u2)}。` +
        (low.length ? `低于整体 10% 以上的有 ${low.length} 个：${low.slice(0, 6).map(c => esc(c.name) + ' ' + upct(c.u2)).join('、')}${low.length > 6 ? ' …' : ''}。`
                    : '没有明显掉队的 CU。'));
      const wv = cus.map(c => c.waves).filter(v => v != null);
      if (wv.length && Math.max(...wv) !== Math.min(...wv)) {
        items.push(`各 CU 拿到的 wave 数不一样（${Math.min(...wv)} – ${Math.max(...wv)}）：拿得少的那些 CU 会早早空转，` +
          `这会直接压低它们的口径②。`);
      }
    }
    html += `<h3 style="margin-top:12px">评价</h3><div style="line-height:1.8">· ` + items.join('<br>· ') + '</div>';
  }
  return html;
}

let statTimer = null;
function scheduleStats() { clearTimeout(statTimer); statTimer = setTimeout(renderStat, 120); }
function renderFormulaMetrics() {
  const metrics = (V && V.formula_metrics) || [];
  if (!metrics.length) return '';
  const localized = (item, key) => typeof item[key] === 'string' ? item[key] :
    ((item[key] || {})[KPERF_I18N.lang] || (item[key] || {}).en || '');
  const headings = KPERF_I18N.lang === 'en' ? ['Formula metrics', 'Metric', 'Value', 'Formula'] : ['公式指标', '指标', '值', '公式'];
  return `<h3>${headings[0]}</h3><table class="t"><tr><th>${headings[1]}</th><th class="r">${headings[2]}</th><th>${headings[3]}</th></tr>` +
    metrics.map(item => `<tr><td>${esc(localized(item, 'label'))}</td><td class="r">${fmtv(item.value)}${esc(item.unit || '')}</td>` +
      `<td class="dim">${esc(localized(item, 'description'))}</td></tr>`).join('') + '</table>';
}
function renderStat() {
  const el = $('tab-stat');
  const lo = R.first_wave != null ? R.first_wave : 0, hi = R.last_wave_end || P.tmax;
  const a = st.statView ? Math.max(st.v0, 0) : lo, b = st.statView ? Math.min(st.v1, P.tmax) : hi;
  const S = windowStats(a, b);
  const prio = st.statMode === 'prio';
  let html = `<div style="margin-bottom:6px">范围：<button id="bStatAll" class="${st.statView ? '' : 'on'}">整次 dispatch</button> <button id="bStatView" class="${st.statView ? 'on' : ''}">当前视窗</button> ` +
    `<span class="mono dim">cycle ${fmt(dispT(Math.round(a)))} – ${fmt(dispT(Math.round(b)))} (${fmt(b - a)})</span></div>` +
    `<div style="margin-bottom:6px">口径：<select id="selStatMode">` +
    `<option value="plain"${prio ? '' : ' selected'}>按指令类别分别累加（各类占不同资源，会重叠）</option>` +
    `<option value="prio"${prio ? ' selected' : ''}>按图例优先级归一（每个 cycle 只算一次）</option></select></div>`;
  const Q = prio ? priorityStats(a, b) : S;
  html += `<h3>每个 SIMD 的占用 cycles <span class="dim">（按指令类别；同一 SIMD 上各 wave 相加）</span></h3>`;
  const maxTot = prio ? (b - a) : Math.max(1, ...S.map(s => s.exec.reduce((x, y) => x + y, 0)));
  html += '<table class="t"><tr><th>SIMD</th><th>构成</th><th class="r">合计</th>' +
    (prio ? '<th class="r" title="这段时间里没有任何指令在占用这个 SIMD">没有指令占用</th><th class="r" title="合计 ÷ 范围长度">占满程度</th>'
          : '<th class="r" title="MFMA 的管线 cycles（指令表周期数）÷ 范围长度">matrix 管线占用</th><th class="r" title="rocprofv3 的 Stall 合计">stall 合计</th>') +
    '<th class="r" title="wave 在这个 SIMD 上的生存时间合计 ÷ 范围长度 = 平均同时有几个 wave">平均 wave 数</th></tr>';
  Q.forEach((s, k) => {
    const tot = s.exec.reduce((x, y) => x + y, 0);
    let bar = '';
    s.exec.forEach((v, c) => { if (v) bar += `<i style="width:${100 * v / maxTot}%;background:${esc(CLS[c].color)}" title="${esc(CLS[c].label)}: ${fmt(v)}"></i>`; });
    if (prio && s.idle) bar += `<i style="width:${100 * s.idle / maxTot}%;background:#232832" title="没有指令占用: ${fmt(s.idle)}"></i>`;
    html += `<tr><td>${esc(s.g.label)}</td><td style="width:40%"><div class="bar">${bar}</div></td><td class="r">${fmt(tot)}</td>` +
      (prio ? `<td class="r">${fmt(s.idle)}</td><td class="r">${pct(tot, s.span)}</td>`
            : `<td class="r">${pct(s.exec[CID.MATRIX], s.span)}</td><td class="r">${fmt(S[k].stall.reduce((x, y) => x + y, 0))}</td>`) +
      `<td class="r">${s.span ? (s.waveTime / s.span).toFixed(2) : '–'}</td></tr>`;
  });
  html += '</table><div class="dim" style="line-height:1.7">' + (prio
    ? '一条指令占的时间段和上面一样，但<b>每个 cycle 只算一次</b>：同一时刻有好几类在占用时，只算图例里<b>最靠左</b>的那一类' +
      `（${CLS.map(c => esc(c.key)).join(' &gt; ')}）。所以各列加起来 ≤ 范围长度，剩下的是“没有指令占用”。`
      + selfCheck(Q)
    : '一条指令占的 cycles = 发射段（rocprofv3 的 Latency − Stall）；MFMA 取它在 matrix 管线里的 cycles（指令表）。' +
      '<b>各类占的是不同资源，会同时发生</b>（MFMA 在 matrix 管线里跑的 16 个 cycle 期间，wave 照样在发 ds_read / buffer_load），' +
      '所以各列加起来会大于范围长度。想要“每个 cycle 只算一次”的口径，上面切到第二项。') + '</div>';
  html += `<h3>类别 × SIMD <span class="dim">（${prio ? '归一后 cycles / 未归一 cycles / 指令数' : '占用 cycles / stall cycles / 指令数'}）</span></h3>` +
    '<table class="t"><tr><th>类别</th>' + Q.map(s => `<th class="r">${esc(s.g.label)}</th>`).join('') + '</tr>';
  CLS.forEach((c, ci) => {
    if (!Q.some((s, k) => s.exec[ci] || (prio ? s.raw[ci] : S[k].stall[ci]))) return;
    html += `<tr><td><i class="sw" style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${esc(c.color)}"></i> ${esc(c.key)}</td>` +
      Q.map((s, k) => `<td class="r">${fmt(s.exec[ci])} / ${fmt(prio ? s.raw[ci] : S[k].stall[ci])} / ${fmt(s.count[ci])}</td>`).join('') + '</tr>';
  });
  if (prio) html += '<tr><td class="dim">没有指令占用</td>' + Q.map(s => `<td class="r dim">${fmt(s.idle)}</td>`).join('') + '</tr>';
  html += '</table>';
  html += '<h3>wave 状态 cycles <span class="tag roc">rocprofv3</span> <span class="dim">（该 SIMD 上各 wave 相加）</span></h3><table class="t"><tr><th>SIMD</th>' + STATES.slice(1).map(n => `<th class="r">${esc(n)}</th>`).join('') + '<th class="r">EXEC 占比</th><th class="r">STALL 占比</th></tr>';
  S.forEach(s => {
    const tot = s.states.reduce((x, y) => x + y, 0);
    html += `<tr><td>${esc(s.g.label)}</td>` + s.states.slice(1).map(v => `<td class="r">${fmt(v)}</td>`).join('') + `<td class="r">${pct(s.states[2], tot)}</td><td class="r">${pct(s.states[4], tot)}</td></tr>`;
  });
  html += '</table>';
  html += renderMatrixSection();
  html += renderFormulaMetrics();
  // the trace against the SQ counters
  const cross = (R.cross || []).filter(r => r[4] != null);
  if (cross.length) {
    html += '<h3>trace ↔ 硬件计数器 <span class="dim">（被 trace 的 wave 的平均指令数 × 这次 dispatch 的 wave 总数，对比 SQ 的计数）</span></h3>' +
      '<table class="t"><tr><th>指令</th><th class="r">trace：每个 wave</th><th class="r">× wave 总数</th><th>计数器</th><th class="r">计数器的值</th><th class="r">差</th></tr>';
    let worst = 0;
    cross.forEach(([label, counter, per, scaled, value]) => {
      const diff = value ? (scaled - value) / value : 0; worst = Math.max(worst, Math.abs(diff));
      html += `<tr><td style="font-family:system-ui">${esc(label)}</td><td class="r">${per == null ? '' : per.toLocaleString('en-US', {maximumFractionDigits: 2})}</td><td class="r">${fmt(scaled)}</td>` +
        `<td>${esc(counter)}</td><td class="r">${fmt(value)}</td><td class="r" style="color:${Math.abs(diff) < 0.005 ? '#7ee787' : '#ffb454'}">${(diff * 100).toFixed(2)}%</td></tr>`;
    });
    html += '</table><div class="dim">trace 只看了目标 CU 上的 wave，计数器数的是整机所有 wave。每个 wave 执行的指令一样多时两边应该相等' +
      (worst < 0.005 ? '：这次对上了。' : '；差得多说明各 wave 走的路径不一样，或者几遍运行的行为不同。') + '</div>';
  }
  // the identity of each traced wave
  html += `<details class="blk" style="margin-top:10px"><summary>被 trace 的 ${P.waves.length} 个 wave 的身份 ` +
    `<span class="dim">· SIMD / 硬件 wave 槽 / 它属于哪个 workgroup、是这个 workgroup 的第几个 wave</span></summary>` +
    '<table class="t"><tr><th>SIMD</th><th class="r">硬件 wave 槽</th><th class="r">本槽第几个</th><th class="r">tg#（threadgroup，本 CU 启动序号）</th>' +
    '<th class="r">workgroup 内的 wave 下标</th><th class="r">启动</th><th class="r">结束</th><th class="r">指令数</th></tr>';
  P.waves.slice().sort((x, y) => x.wg - y.wg || x.swave - y.swave).forEach(w => {
    html += `<tr class="clk" data-w="${w.i}"><td>${w.simd}</td><td class="r">${w.slot}</td><td class="r">${w.nth}</td>` +
      `<td class="r">${w.wg}</td><td class="r">${w.swave}</td><td class="r">${fmt(dispT(w.begin))}</td><td class="r">${fmt(dispT(w.end))}</td><td class="r">${fmt(w.n)}</td></tr>`;
  });
  html += '</table><div class="dim" style="line-height:1.7">「硬件 wave 槽」是 SIMD 上的槽位号（rocprofv3 给的），一个槽先后能跑好几个 wave。' +
    '「tg#」是这个 CU 上第几个启动的 threadgroup（workgroup；<b>不是 grid 里的 blockIdx</b> —— trace 里没有 block 号，见“说明”页）；时间线上的 wave 标签 <code>tg#B·waveW</code> 用的就是它。' +
    '「workgroup 内的 wave 下标」是软件意义上的 wave 下标：用一个探针 kernel 核对过（196 个 wave 零反例，做法见工具目录的 ITERATION.md）。</div></details>';
  html += '<h3>这次 dispatch</h3><table class="t">' +
    [['kernel', R.kernel + ' 第 ' + R.iter + ' 次 launch（dispatch ' + R.dispatch + '）'],
     ['用时 (rocprofv3 kernel trace)', (R.ns != null ? fmtNs(R.ns) + '（做 thread trace 的那一遍）' : '–') + (R.ns_plain != null ? '；' + fmtNs(R.ns_plain) + '（不挂采集）' : '') +
       (R.ns_pmc && R.ns_pmc.length ? '；' + fmtNs(R.ns_pmc[0]) + ' – ' + fmtNs(R.ns_pmc[R.ns_pmc.length - 1]) + '（' + R.ns_pmc.length + ' 个计数器 pass）' : '')],
     ['shader clock', R.freq ? (R.freq / 1e6).toFixed(2) + ' MHz（1 cycle = ' + (1e9 / R.freq).toFixed(4) + ' ns）' : '–'],
     ['wave 活动', R.first_wave != null ? fmt(R.first_wave) + ' – ' + fmt(R.last_wave_end) + '（' + dstr(R.last_wave_end - R.first_wave) + '）' : '–'],
     ['规模', `grid ${(R.grid || []).join('×')} 线程，workgroup ${(R.wg || []).join('×')} → ${fmt(R.wgs_total)} 个 workgroup × ${R.per_wg} wave = ${fmt(R.waves_total)} 个 wave`],
     ['寄存器 / LDS', `VGPR ${R.vgpr} + AccVGPR ${R.accum_vgpr}，SGPR ${R.sgpr}，LDS ${fmt(R.lds || 0)} B / workgroup`],
     ['trace 位置', V ? V.where : '–'],
     ['被 trace 的 wave', P.waves.length + '（' + (V ? V.wgs : 0) + ' 个 workgroup，' + fmt(P.nIns) + ' 条指令）']]
      .map(r => `<tr><td class="dim">${r[0]}</td><td class="w">${esc(r[1])}</td></tr>`).join('') + '</table>';
  // codeql[js/xss-through-dom] summary table rows pass esc(); remaining interpolations are numeric fields of the local report payload
  el.innerHTML = html;
  el.querySelectorAll('tr.clk[data-w]').forEach(tr => tr.onclick = () => {
    const w = P.waves[+tr.dataset.w];
    setView(w.begin - 200, w.begin + Math.max(800, (w.end - w.begin) * 0.02), true);
  });
  $('bStatAll').onclick = () => { st.statView = false; renderStat(); };
  $('bStatView').onclick = () => { st.statView = true; renderStat(); };
  if ($('selStatMode')) $('selStatMode').onchange = ev => { st.statMode = ev.target.value; renderStat(); };
  el.querySelectorAll('button[data-mxs]').forEach(bt => bt.onclick = () => { renderStat.mxSort = bt.dataset.mxs; renderStat(); });
}
/* ---- performance counters --------------------------------------------------------------------------- */
const METRIC_ORDER = ['MfmaUtil', 'OccupancyPercent', 'MeanOccupancyPerCU', 'MeanOccupancyPerActiveCU', 'GPU_UTIL', 'SIMD_UTILIZATION',
  'VALUBusy', 'ValuPipeIssueUtil', 'VALUUtilization', 'SALUBusy', 'LdsUtil', 'LdsBankConflict', 'LDSBankConflict', 'LdsLatency',
  'VmemLatency', 'SmemLatency', 'InstrFetchLatency', 'MemUnitStalled', 'FetchSize', 'WriteSize', 'BANDWIDTH_EA', 'VFetchInsts', 'VWriteInsts',
  'MfmaFlops', 'MfmaFlopsF16', 'MfmaFlopsBF16', 'MfmaFlopsF32', 'MfmaFlopsF64'];
function sparkHtml(e) {
  if (!e.inst || e.inst.length < 2 || e.max <= 0) return '';
  const m = e.max, vals = e.inst.length > 32 ? e.inst.filter((_, k) => k % Math.ceil(e.inst.length / 32) === 0) : e.inst;
  return `<span class="spark" title="${e.n} 个实例（${esc(e.dims || '')}）：${vals.map(v => fmtv(v)).join(', ')}">` + vals.map(v => `<i style="height:${Math.max(1, Math.round(12 * v / m))}px"></i>`).join('') + '</span>';
}
function renderCnt() {
  const el = $('tab-cnt'), pm = R.pmc || {}, CAT = DATA.catalog || {};
  const names = Object.keys(pm);
  const derived = names.filter(n => CAT[n] && CAT[n].x).sort((a, b) => {
    const ia = METRIC_ORDER.indexOf(a), ib = METRIC_ORDER.indexOf(b);
    return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib) || a.localeCompare(b);
  });
  const basic = names.filter(n => !(CAT[n] && CAT[n].x));
  let html = '';
  if (!names.length) html += '<div class="dim">这次运行没有采硬件计数器（--pmc none / --quick）。去掉 --quick 重跑就有：每个 pass 把命令完整跑一遍。</div>';
  if (names.length) {
    html += `<div class="dim" style="margin-bottom:4px">整机、这一次 dispatch 的值，由 rocprofv3 --pmc 分 ${(META.passes || []).filter(p => p.kind === 'pmc').length} 个 pass（每个 pass 把命令重跑一遍）采到。` +
      `指令数这类量各遍都一样；cycle 类的量各遍略有出入。</div>` +
      '<input id="iPmc" type="text" placeholder="过滤计数器名 / 说明，例如 MFMA、LDS、TCC_HIT、stall" style="width:100%;margin-bottom:4px">';
    html += `<h3>rocprofv3 的派生指标 <span class="tag roc">rocprofv3 算的</span> <span class="dim">（${derived.length} 个；鼠标放在名字上看公式）</span></h3>` +
      '<table class="t" id="tDer"><tr><th>指标</th><th class="r">值</th><th>说明</th></tr>' +
      derived.map(n => `<tr data-n="${esc(n.toLowerCase() + ' ' + (CAT[n].d || '').toLowerCase())}"><td title="${esc(n + ' = ' + CAT[n].x)}">${esc(n)}</td><td class="r">${fmtv(pm[n].v)}</td><td class="d" title="${esc(CAT[n].x)}">${esc(CAT[n].d || '')}</td></tr>`).join('') + '</table>';
    const byBlock = {};
    basic.forEach(n => { const b = (CAT[n] || {}).b || '?'; (byBlock[b] = byBlock[b] || []).push(n); });
    Object.values(byBlock).forEach(list => list.sort((a, b) => ((CAT[a] || {}).e || 0) - ((CAT[b] || {}).e || 0) || a.localeCompare(b)));
    html += `<h3>基础计数器 <span class="dim">（${basic.length} 个；值 = 所有硬件实例之和；“每 wave” = 值 ÷ ${fmt(R.waves_total)}；单击一行展开说明）</span> ` +
      `<label style="font-weight:400"><input id="cNz" type="checkbox"${renderCnt.nz ? ' checked' : ''}> 只看非零</label></h3>`;
    const order = ['SQ', 'SQC', 'TCC', 'TCP', 'TA', 'TD', 'TCA', 'SPI', 'GRBM', 'CPC', 'CPF'];
    Object.keys(byBlock).sort((a, b) => (order.indexOf(a) + 99) % 99 - (order.indexOf(b) + 99) % 99).forEach(b => {
      const list = byBlock[b], nz = list.filter(n => pm[n].v).length;
      html += `<details class="blk" data-b="${esc(b)}"${b === 'SQ' ? ' open' : ''}><summary>${esc((DATA.blocks || {})[b] || b)} <span class="dim">· ${list.length} 个，${nz} 个非零</span></summary>` +
        '<table class="t"><tr><th>计数器</th><th class="r">值</th><th class="r">每 wave</th><th class="r" title="这个计数器有几个硬件实例（每个 XCC / SE / L2 通道…一个），和各实例的值">实例</th><th>说明</th></tr>' +
        list.map(n => { const e = pm[n], d = (CAT[n] || {}).d || '';
          return `<tr class="${e.v ? '' : 'zero'}" data-n="${esc(n.toLowerCase() + ' ' + d.toLowerCase())}"><td>${esc(n)}</td><td class="r">${fmtv(e.v)}</td>` +
            `<td class="r">${e.v && R.waves_total ? fmtv(e.v / R.waves_total) : ''}</td>` +
            `<td class="r">${e.n ? e.n + sparkHtml(e) : ''}</td><td class="d" title="${esc(d)}">${esc(d.length > 150 ? d.slice(0, 149) + '…' : d)}</td></tr>`; }).join('') +
        '</table></details>';
    });
  }
  // the trace's counter stream
  const ser = R.series || [];
  const snames = []; ser.forEach(s => s.names.forEach(n => { if (!snames.includes(n)) snames.push(n); }));
  const se = V ? V.se : null;
  const cus = [...new Set(ser.flatMap(s => s.cus.filter(c => se == null || c.se === se).map(c => c.cu)))].sort((a, b) => a - b);
  if (st.trackCus == null) st.trackCus = V && cus.includes(V.cu) ? [V.cu] : cus.slice(0, 1);
  html += `<h3>计数器时间序列 <span class="dim">（thread trace 自带的计数器流：${snames.length} 个 SQ 计数器，每个 CU、每 ${ser.length ? ser[0].period : '?'} clocks 一个值）</span></h3>`;
  if (!snames.length) html += '<div class="dim">这次 trace 没有带计数器流（--stream none）。</div>';
  else {
    html += '<div class="dim" style="margin-bottom:4px">勾选后作为轨道画在时间线底部，和 SIMD 时间线共用 cycle 轴。一个点 = 那个 CU 的 4 个 SIMD 在一个采样周期里的计数。' +
      (ser.length > 1 ? '第一组和时间线是同一遍 trace；其余的是另外几遍 trace 采的，按第一个 wave 启动对齐。' : '') + '</div>' +
      `<div style="margin-bottom:4px">CU：` + cus.map(c => `<button data-cu="${c}" class="${st.trackCus.includes(c) ? 'on' : ''}">${c}${V && c === V.cu ? '（被 trace）' : ''}</button>`).join(' ') +
      ` <button id="bTrkNone">清空轨道</button></div>` +
      '<input id="iCnt" type="text" placeholder="过滤计数器名，例如 MFMA / LDS / WAIT" style="width:100%;margin-bottom:4px">' +
      '<div class="cnt-list" id="cntlist"></div>';
  }
  // codeql[js/xss-through-dom] counter names/descriptions pass esc(); only numeric counter values from local report data are interpolated
  el.innerHTML = html;
  if ($('iPmc')) $('iPmc').oninput = () => {
    const q = $('iPmc').value.trim().toLowerCase();
    el.querySelectorAll('#tDer tr[data-n], details.blk tr[data-n]').forEach(tr => { tr.style.display = !q || tr.dataset.n.includes(q) ? '' : 'none'; });
    el.querySelectorAll('details.blk').forEach(d => {
      const any = [...d.querySelectorAll('tr[data-n]')].some(tr => tr.style.display !== 'none');
      d.style.display = any ? '' : 'none';
      if (q) d.open = any; else d.open = d.dataset.b === 'SQ';
    });
    applyNz();
  };
  const applyNz = () => {
    const q = $('iPmc') ? $('iPmc').value.trim().toLowerCase() : '';
    el.querySelectorAll('details.blk tr.zero').forEach(tr => { tr.style.display = renderCnt.nz || (q && !tr.dataset.n.includes(q)) ? 'none' : ''; });
  };
  if ($('cNz')) { $('cNz').onchange = ev => { renderCnt.nz = ev.target.checked; applyNz(); }; applyNz(); }
  el.querySelectorAll('#tDer tr[data-n], details.blk tr[data-n]').forEach(tr => { tr.onclick = () => tr.classList.toggle('open'); });
  if (snames.length) {
    const list = $('cntlist');
    const on = n => st.tracks.some(t => t.name === n);
    const fill = () => {
      const q = $('iCnt').value.trim().toUpperCase();
      let out = '';
      snames.forEach((n, i) => {
        if (q && !n.toUpperCase().includes(q) && !on(n)) return;
        const d = (CAT[n] || {}).d || '';
        const any = cus.some(c => seriesOf(n, c));        // a bank that never counted leaves no samples
        out += `<label title="${esc(d)}"${any ? '' : ' class="dim"'}><input type="checkbox" data-i="${i}" ${on(n) ? 'checked' : ''}> ${esc(n)}${any ? '' : '　（全程为 0：没有采样）'}</label>`;
      });
      list.innerHTML = out || '<div class="dim" style="padding:4px">无匹配</div>';
    };
    fill();
    $('iCnt').oninput = fill;
    const rebuild = keep => { st.tracks = keep.flatMap(n => st.trackCus.map(cu => ({name: n, cu}))); layout(); requestDraw(); };
    list.onchange = ev => {
      const n = snames[+ev.target.dataset.i];
      let keep = [...new Set(st.tracks.map(t => t.name))];
      if (ev.target.checked) { if (!keep.includes(n)) keep.push(n); } else keep = keep.filter(x => x !== n);
      rebuild(keep);
    };
    el.querySelectorAll('button[data-cu]').forEach(b => b.onclick = () => {
      const c = +b.dataset.cu;
      st.trackCus = st.trackCus.includes(c) ? st.trackCus.filter(x => x !== c) : st.trackCus.concat([c]).sort((x, y) => x - y);
      if (!st.trackCus.length) st.trackCus = [c];
      rebuild([...new Set(st.tracks.map(t => t.name))]); renderCnt();
    });
    $('bTrkNone').onclick = () => { st.tracks = []; layout(); requestDraw(); renderCnt(); };
  }
}
function renderInfo() {
  const el = $('tab-info'), M = META, CK = M.checks || {};
  let html = '';
  (DATA.notes || []).forEach(n => { html += `<div class="note">${esc(n)}</div>`; });
  // what the build checked
  const ok = [];
  const bad = Object.keys(CK).filter(k => k.startsWith('code_') && k.endsWith('_mismatch') && CK[k]);
  if (CK.code_lines && !bad.length) ok.push(`rocprofv3 的 code.json 每行的 Hit / Latency / Stall / Idle 和逐 wave 指令流逐行相加一致（${fmt(CK.code_lines)} 行）`);
  if (CK.waitcnt_entries && !CK.waitcnt_fallback) ok.push(`解码器给出的 ${fmt(CK.waitcnt_entries)} 条 s_waitcnt 依赖，全部和计数器重放（vmcnt / lgkmcnt）逐条一致`);
  if (CK.barrier_groups && !CK.barrier_bad_groups) ok.push(`${fmt(CK.barrier_groups)} 个 workgroup 的 ${fmt(CK.barriers)} 次 barrier：同组的 wave 都在同一个 quad-cycle 离开（workgroup 分组成立）`);
  Object.entries(M.matrix || {}).forEach(([mn, e]) => { if (e.mode != null && e.table && e.min >= e.table) ok.push(`${mn}：指令表 ${e.table} cycles；trace 里同一 SIMD 相邻两条的发射间隔众数 ${e.mode}（${(e.share * 100).toFixed(1)}%），最小 ${e.min}`); });
  if (ok.length) html += '<div class="okbox"><b>生成报告时做的核对</b><br>· ' + ok.map(esc).join('<br>· ') + '</div>';
  const src = M.source || {};
  html += '<h3>这份报告</h3><table class="t">' +
    [['生成时间', M.generated], ['命令', (M.command || []).join(' ')], ['工作目录', M.cwd], ['环境脚本', M.setup || '（没有：用的是调用者的环境）'],
     ['kernel 筛选', M.kernel_filter], ['launch 范围', M.iters ? `每个 kernel 的第 ${M.iters[0]}–${M.iters[1]} 次` : ''], ['每次 launch 重复', M.repeat > 1 ? M.repeat : ''],
     ['GPU', `${GPU.name || ''} (${GPU.arch || ''})，序号 ${(M.gpus_used || []).join(',')}，PCI ${GPU.bdf || ''}`], ['硬件层级', hwText()],
     ['公式配置', M.formula_profile],
     ['trace 配置', traceCfgText()],
     ['源码', src.original ? src.original + (src.commit ? `（${src.branch || ''} @ ${src.commit}${src.modified ? '，有未提交改动' : ''}）` : '') : ''],
     ['ROCm / rocprofv3', `${M.rocm || ''} / ${M.rocprofv3 || ''}`], ['trace 解码器', M.decoder], ['运行目录', M.run_dir],
     ['各 pass 耗时', M.walls], ['总耗时', M.wall_s != null ? M.wall_s + ' s' : '']]
      .filter(r => r[1] != null && r[1] !== '').map(r => `<tr><td class="dim">${r[0]}</td><td class="w">${esc(r[1])}</td></tr>`).join('') + '</table>';
  if ((M.output || []).length) html += '<h3>命令的输出（做 thread trace 的那一遍，最后几行）</h3><div class="srcbox" style="max-height:120px">' + esc(M.output.slice(-12).join('\n')) + '</div>';
  html += `<h3>哪些是 rocprofv3 的，哪些是这里加的</h3><div style="line-height:1.7">
  <span class="tag roc">rocprofv3</span> 每条指令的时刻、时长（Latency）、stall；wave 的起止和状态条；汇编每行的次数 / cycles / stall / idle；s_waitcnt 等的是哪些访存指令；
  所有计数器的值和派生指标；dispatch 用时；shader clock 的频率（由它给的两个时钟采样点相除）。<br>
  <span class="tag der">这里加的</span> 指令类别（按助记符分）；MFMA 在 matrix 管线里的执行窗口（指令表的周期数，用 trace 核对过）；barrier 线（同一 workgroup 里最后到的 wave → 先到的）；
  寄存器 写→读 线（按反汇编文本解析）；trace ↔ 计数器的对照。</div>`;
  html += `<h3>怎么读</h3><div style="line-height:1.7">
  · <b>GFX9 / CDNA 的 thread trace 记录的是“发射”</b>：一条指令从 wave 想发它（时刻）、到真正发出去（+stall）、到发射结束（+Latency）。指令发出去之后在各自的执行单元里跑多久，trace 不记。<br>
  · 每个 SIMD 一条<b>合并时间线</b>：每个 cycle 取该 SIMD 上所有 wave 里优先级最高的指令类别（matrix &gt; LDS &gt; VMEM &gt; VALU &gt; …）；下面每个 <b>wave 槽</b>一行，同一个槽里先后跑的 wave 排在同一行（竖线是 wave 的开头）。<br>
  · <b>wave 标签</b> <code>tg#B·waveW</code>：tg = <b>threadgroup</b>（软件概念，即 workgroup）。B = 这个 CU 上第 B 个启动的 threadgroup（<b>不是 grid 里的 blockIdx</b>，trace 里拿不到 blockIdx）；W = 这个 threadgroup 里的第 W 个 <b>wave</b>（软件下标，0 起）。<br>
  · 色块：<b>实色</b> = 发射段，<b>半透明</b> = stall 段（已取到但发不出去；s_waitcnt / s_barrier / s_nop 整段都是 stall，画成一整条）。<br>
  · <b>MFMA</b>：实色的发射段后面跟一条淡色尾巴 = 它在这个 SIMD 的 matrix 管线里执行的 cycles。管线一次只跑一条，下一条 MFMA 要等它跑完才能发射——这段等待就是下一条 MFMA 的 stall。尾巴会盖住同一 wave 后面几条指令的时间，所以这些地方一行分成上下几层。<br>
  · wave 槽下方的细条是 wave 状态：<span style="color:${STATE_COLOR[2]}">■ EXEC</span> <span style="color:${STATE_COLOR[3]}">■ WAIT</span> <span style="color:${STATE_COLOR[1]}">■ IDLE</span> <span style="color:${STATE_COLOR[4]}">■ STALL</span>。<br>
  · <b>依赖线</b>：<span class="kind kcnt">计数器等待</span> s_waitcnt ← 它等的访存指令（解码器给出）；<span class="kind kbar">barrier</span> s_barrier ← 同一 workgroup 里最后到达的 wave（跨 SIMD）；<span class="kind kreg">寄存器</span> 写 → 读（默认只画选中指令的）。<br>
  · <b>源码面板</b>（工具栏「源码」或快捷键 <kbd>s</kbd>，也可以单击汇编里的“源码行”那一格）：右侧弹出整个源文件，可以上下翻，
  选中的指令对应的那一行实时高亮（内联过的指令，外层调用点用浅色标出，面板左上的小标签可以在各层之间切）。行号右边那列是
  <b>这一行的指令在本视图里一共花了多少 cycles</b>。单击源码的某一行，时间线和汇编跳到这一行生成的第一条指令。<br>
  · <b>wave 的身份</b>：时间线上一行是一个<b>硬件 wave 槽</b>；「统计」页里每个被 trace 的 wave 还给出它属于哪个 workgroup、
  是这个 workgroup 的第几个 wave（软件 wave 下标，用探针 kernel 核对过）。<b>grid 里的 block 号给不了</b>：rocprofv3 的占用记录
  只有 (时刻, CU, SIMD, wave 槽, 起/止, kernel id)，没有 block 号；而且第一轮之后哪个 block 落到哪个 CU 取决于哪个 CU 先空出来，
  是运行时调度的结果，没有公式可反推。详见工具目录里的 ITERATION.md。<br>
  · <b>汇编的“第几条”</b>：这条指令是它所在函数的反汇编里、从上到下第几条同名（同助记符）指令 / 共几条；鼠标放上去还有“文本完全相同的第几条”。它是静态的位置，和右上角“◀ 上一次 / 下一次 ▶”（这条指令在时间线上第几次执行）不是一回事。<br>
  · <b>时间轴</b>：0 = 这次 trace 的第一个时钟采样点（dispatch 提交之前），虚线是第一个 wave 启动和最后一个 wave 结束。勾 “ns” 按实测的 shader clock 频率换算。<br>
  · <b>trace 的位置</b>：GPU → XCC → SE → CU → SIMD → wave 槽。每个选中的 SE 逐条指令记录一个目标 CU（4 个 SIMD 一次抓全），其余 CU 只有 wave 起止，见“执行图”的落点图。<br>
  · <b>性能计数器</b>是整机的、按 dispatch 累计的，分好几遍运行采到；<b>计数器时间序列</b>是 trace 里自带的 SQ 计数器流，每个 CU 每个采样周期一个值。</div>`;
  html += `<h3>操作</h3><div style="line-height:1.8">
  <kbd>滚轮</kbd> 以光标为中心缩放　<kbd>Shift</kbd>+<kbd>滚轮</kbd> 左右平移　<kbd>Alt</kbd>+<kbd>滚轮</kbd> 上下滚动<br>
  <kbd>拖动</kbd> 平移　<kbd>Shift</kbd>+<kbd>拖动</kbd>（或在刻度条上拖动）框选 cycle 范围并放大<br>
  顶部概览条：拖动滑动框平移，拖两端改变范围，单击跳转<br>
  <kbd>单击色块</kbd> 选中指令（汇编同步定位）　<kbd>双击色块</kbd> 放大到该指令<br>
  <kbd>单击汇编行</kbd> 时间线对齐到该指令　<kbd>n</kbd> / <kbd>p</kbd> 下一次 / 上一次出现<br>
  <kbd>s</kbd> 源码面板（整个文件 + 实时高亮当前指令那一行）<br>
  <kbd>+</kbd> <kbd>-</kbd> 缩放　<kbd>←</kbd> <kbd>→</kbd> 平移　<kbd>0</kbd> 全程　<kbd>Backspace</kbd> 上一个视图　<kbd>Esc</kbd> 取消选中</div>`;
  el.innerHTML = html;
}

/* ============================================================================================
   Wiring
   ============================================================================================ */
function toggleBtn(id, get, set) {
  const b = $(id); const sync = () => b.classList.toggle('on', !!get());
  b.onclick = () => { set(!get()); sync(); layout(); requestDraw(); }; sync();
}
toggleBtn('bExpand', () => st.expand, v => st.expand = v);
toggleBtn('bState', () => st.showState, v => st.showState = v);
toggleBtn('bStall', () => st.showStall, v => { st.showStall = v; drawOverviewCache(); });
toggleBtn('bText', () => st.showText, v => st.showText = v);
$('bKtrace').onclick = () => { setKtraceOverlay(!st.showKtrace); showTab('mark'); };
$('bWtag').onclick = () => { st.wtag = !st.wtag; $('bWtag').classList.toggle('on', st.wtag); requestDraw(); };
$('bSrc').onclick = toggleSrc;
toggleBtn('bDepCnt', () => st.dep[0], v => st.dep[0] = v);
toggleBtn('bDepBar', () => st.dep[1], v => st.dep[1] = v);
toggleBtn('bDepReg', () => st.dep[2], v => st.dep[2] = v);
$('bApply').onclick = () => {
  const off = st.abs ? R.t0 : 0, a = +$('iFrom').value - off, b = +$('iTo').value - off;
  if (!(b > a)) { toast('范围无效：结束必须大于开始'); return; }
  setView(a, b, true);
};
['iFrom', 'iTo'].forEach(id => $(id).addEventListener('keydown', ev => { if (ev.key === 'Enter') $('bApply').click(); ev.stopPropagation(); }));
$('bAll').onclick = () => setView(vmin(), P.tmax + pad(), true);
$('bBack').onclick = () => { const h = st.history.pop(); if (h) setView(h[0], h[1]); };
$('bZin').onclick = () => zoomAt((st.v0 + st.v1) / 2, 0.5);
$('bZout').onclick = () => zoomAt((st.v0 + st.v1) / 2, 2);
$('cAbs').onchange = ev => { st.abs = ev.target.checked; syncInputs(); renderInst(); renderStat(); renderMarks(); requestDraw(); };
$('cNs').onchange = ev => {
  if (ev.target.checked && !R.freq) { ev.target.checked = false; toast('这次 trace 没有时钟采样点，换算不了 ns'); return; }
  st.ns = ev.target.checked; requestDraw();
};
$('bPrev').onclick = () => stepOcc(-1);
$('bNext').onclick = () => stepOcc(1);
$('iFilter').oninput = () => { buildAsmRows(); renderAsm(true); };
$('iFilter').addEventListener('keydown', ev => ev.stopPropagation());
$('cHot').onchange = () => { buildAsmRows(); renderAsm(true); };
(function () {
  const sel = $('selFn');
  sel.innerHTML = '<option value="">全部函数</option>' + FNS.map((f, i) => `<option value="${i}">${esc(f)}</option>`).join('');
  sel.onchange = () => { buildAsmRows(); renderAsm(true); };
})();
function showTab(name) {
  const changed = currentTab() !== name;
  document.querySelectorAll('#tabs button').forEach(x => x.classList.toggle('on', x.dataset.tab === name));
  document.querySelectorAll('.tab').forEach(x => x.classList.toggle('on', x.id === 'tab-' + name));
  if (changed) { $('tabbody').scrollTop = 0; $('tabbody').scrollLeft = 0; }
}
function currentTab() { const b = document.querySelector('#tabs button.on'); return b ? b.dataset.tab : ''; }
document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => showTab(b.dataset.tab));
window.addEventListener('keydown', ev => {
  if ((ev.target.tagName === 'INPUT' && ev.target.type !== 'checkbox') || ev.target.tagName === 'SELECT') return;
  const span = st.v1 - st.v0;
  if (ev.key === 'ArrowLeft') setView(st.v0 - span * 0.2, st.v1 - span * 0.2);
  else if (ev.key === 'ArrowRight') setView(st.v0 + span * 0.2, st.v1 + span * 0.2);
  else if (ev.key === '+' || ev.key === '=') zoomAt((st.v0 + st.v1) / 2, 0.5);
  else if (ev.key === '-' || ev.key === '_') zoomAt((st.v0 + st.v1) / 2, 2);
  else if (ev.key === '0') $('bAll').click();
  else if (ev.key === 's') toggleSrc();
  else if (ev.key === 'n') stepOcc(1);
  else if (ev.key === 'p') stepOcc(-1);
  else if (ev.key === 'Backspace') $('bBack').click();
  else if (ev.key === 'Escape') {
    if (srcPane.open) { closeSrc(); return; }                 // when the source panel is open, Esc closes it first
    st.sel = null; st.selLine = -1; st.occK = -1; renderAsm(); renderInst(); requestDraw();
  }
  else return;
  ev.preventDefault();
});
// splitters
(function () {
  const hs = $('hsplit'), tp = $('tlpane'), bt = $('bottom'), vs = $('vsplit'), ap = $('asmpane'), sd = $('side');
  const ss = $('srcsplit'), dk = $('srcdock');
  let m = null;
  hs.onmousedown = ev => { m = {k: 'h', y: ev.clientY, h: tp.getBoundingClientRect().height}; ev.preventDefault(); };
  vs.onmousedown = ev => { m = {k: 'v', x: ev.clientX, w: ap.getBoundingClientRect().width}; ev.preventDefault(); };
  ss.onmousedown = ev => { m = {k: 's', x: ev.clientX, w: dk.getBoundingClientRect().width}; ev.preventDefault(); };
  window.addEventListener('mousemove', ev => {
    if (!m) return;
    if (m.k === 'h') { const h = Math.max(120, m.h + ev.clientY - m.y); tp.style.flex = '0 0 ' + h + 'px'; bt.style.flex = '1 1 0'; resizeAll(); }
    else if (m.k === 's') { dk.style.width = Math.max(280, Math.min(window.innerWidth - 560, m.w - (ev.clientX - m.x))) + 'px'; resizeAll(); }
    else { const w = Math.max(300, m.w + ev.clientX - m.x); ap.style.flex = '0 0 ' + w + 'px'; sd.style.flex = '1 1 0'; renderAsm(); }
  });
  window.addEventListener('mouseup', () => { m = null; });
})();
function resizeAll() { resizeCanvas(); drawOverviewCache(); requestDraw(); renderAsm(); }
window.addEventListener('resize', resizeAll);

// default counter track: the matrix pipeline's busy cycles of the traced CU, if the trace carries it
(function () {
  const r0 = DATA.runs[0];
  if (!r0 || !r0.views.length) return;
  const busyCounter = ((r0.mx || {}).counter || 'SQ_VALU_MFMA_BUSY_CYCLES');
  const has = (r0.series || []).some(s => s.names.includes(busyCounter));
  if (has) { st.trackCus = [r0.views[0].cu]; st.tracks.push({name: busyCounter, cu: r0.views[0].cu}); }
})();
buildLegend();
function ktraceUrlTarget(name) {
  if (!name) return null;
  let fallback = null;
  for (let ri = 0; ri < DATA.runs.length; ri++) {
    const run = DATA.runs[ri], views = run.views || [];
    for (let vi = 0; vi < Math.max(1, views.length); vi++) {
      const events = (((views[vi] || {}).ktrace || run.ktrace || {}).events) || [];
      for (let id = 0; id < events.length; id++) {
        const event = events[id];
        if (event.name !== name) continue;
        const target = {run: ri, view: vi, id};
        if (views[vi] && event.view_key === views[vi].key && Number.isInteger(event.wave) && event.wave >= 0)
          return target;
        if (!fallback) fallback = target;
      }
    }
  }
  return fallback;
}
const urlKtraceName = new URLSearchParams(location.search).get('ktrace');
const urlKtraceTarget = ktraceUrlTarget(urlKtraceName);
if (DATA.runs.length && urlKtraceTarget) {
  setRun(urlKtraceTarget.run, false, urlKtraceTarget.view, () => {
    const event = P.ktrace.events.find(e => e.id === urlKtraceTarget.id && e.name === urlKtraceName);
    if (!event) return;
    const index = P.ktrace.events.indexOf(event);
    renderMarks.ktraceLimit = Math.max(200, Math.ceil((index + 1) / 200) * 200);
    showTab('mark');
    selectKtrace(event, true);
  });
}
else if (DATA.runs.length) setRun(0);
else document.body.innerHTML = '<div style="padding:30px">这次运行没有被 trace 的 dispatch。</div>';
window.KPERF = {st, setRun, setView, selectLine, selectInstance, occOf, addMark, removeMark, DATA, LINES, CID,
  srcPane, openSrc, closeSrc, srcFrames, srcIndex,
  priorityStats, windowStats, mxSimdRows, mxCuRows, mxTotal, origins, originRows,
  rowOf: rowOfWave, rows: () => rows, get P() { return P; }, get R() { return R; }, get V() { return V; }};
