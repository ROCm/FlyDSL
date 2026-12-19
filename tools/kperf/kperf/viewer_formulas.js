"use strict";
/* Pure report calculations. The viewer passes decoded data and receives numbers/rows only. */
const KPERF_FORMULAS = (() => {
function lowerBound(a, v) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < v) lo = m + 1; else hi = m; } return lo; }
function matrixUtil(P, matrixClass) {
  // matrix pipeline utilisation of this view from the trace: per SIMD, pipeline clocks of its
  // matrix instructions over the span from the first one's start to the last one's end
  let util = 0, nutil = 0;
  P.groups.forEach(g => {
    let first = Infinity, last = -Infinity, busy = 0;
    g.waves.forEach(wi => { const w = P.waves[wi]; for (let i = 0; i < w.n; i++) if (w.C[i] === matrixClass) {
      const a = w.T[i] + w.S[i], b = w.T[i] + w.E[i]; busy += b - a; if (a < first) first = a; if (b > last) last = b; } });
    if (last > first) { util += Math.min(1, busy / (last - first)); nutil++; }
  });
  return nutil ? util / nutil : null;
}
function origins(P, R) {
  if (P._org) return P._org;
  const o = {};
  const cyc = (R.freq && R.ns != null) ? Math.round(R.ns * R.freq / 1e9) : null;
  if (cyc && R.first_wave != null && R.last_wave_end) {
    o.host = {cycles: cyc, ns: R.ns, lo: R.last_wave_end - cyc, hi: R.first_wave,
              endLo: R.last_wave_end, endHi: R.first_wave + cyc};
  }
  // "wave 0": the wave at software index 0 in the first workgroup; falls back to the earliest started when identity is unknown
  let best = null;
  for (const w of P.waves) {
    if (!w.n) continue;
    const k = [w.swave === 0 ? 0 : 1, w.wg == null ? 1e9 : w.wg, w.begin];
    if (!best || k < best.k) best = {k, w};
  }
  if (best) {
    const w = best.w;
    o.w0 = {w, t: w.T[0], exec: w.T[0] + w.S[0], begin: w.begin, named: w.swave === 0};
  }
  P._org = o;
  return o;
}
function windowStats(P, NCLS, nStates, a, b) {
  return P.groups.map(g => {
    const exec = new Array(NCLS).fill(0), stall = new Array(NCLS).fill(0), count = new Array(NCLS).fill(0), states = new Array(nStates).fill(0);
    let waveTime = 0, issue = 0;
    for (const wi of g.waves) {
      const w = P.waves[wi];
      if (w.end < a || w.begin > b) continue;
      waveTime += Math.max(0, Math.min(b, w.end) - Math.max(a, w.begin));
      let i = lowerBound(w.T, a - w.maxDur);
      for (; i < w.n && w.T[i] < b; i++) {
        const t = w.T[i], d = w.E[i], sl = w.S[i], c = w.C[i];
        const s0 = Math.max(t, a), s1 = Math.min(t + sl, b), e0 = Math.max(t + sl, a), e1 = Math.min(t + d, b);
        if (s1 > s0) stall[c] += s1 - s0;
        if (e1 > e0) { exec[c] += e1 - e0; count[c]++; }
        const i1 = Math.min(t + w.D[i], b);
        if (i1 > e0) issue += i1 - e0;
      }
      for (let k = 0; k < w.SV.length; k++) {
        const x0 = Math.max(w.ST[k], a), x1 = Math.min(w.ST[k + 1], b);
        if (x1 > x0) states[w.SV[k]] += x1 - x0;
      }
    }
    return {g, exec, stall, count, states, waveTime, issue, span: b - a};
  });
}
function priorityStats(P, NCLS, clsOn, a, b) {
  const tick = P.tick || 1;
  const n = Math.max(1, Math.ceil((b - a) / tick) + 1);
  const delta = [];
  for (let c = 0; c < NCLS; c++) delta.push(new Int32Array(n + 2));
  return P.groups.map(g => {
    for (let c = 0; c < NCLS; c++) delta[c].fill(0);
    const count = new Array(NCLS).fill(0), raw = new Array(NCLS).fill(0);
    let waveTime = 0;
    for (const wi of g.waves) {
      const w = P.waves[wi];
      if (w.end < a || w.begin > b) continue;
      waveTime += Math.max(0, Math.min(b, w.end) - Math.max(a, w.begin));
      let i = lowerBound(w.T, a - w.maxDur);
      for (; i < w.n && w.T[i] < b; i++) {
        const c = w.C[i];
        if (!clsOn[c]) continue;
        const e0 = Math.max(w.T[i] + w.S[i], a), e1 = Math.min(w.T[i] + w.E[i], b);
        if (e1 <= e0) continue;
        raw[c] += e1 - e0; count[c]++;
        const x0 = Math.floor((e0 - a) / tick), x1 = Math.max(x0 + 1, Math.ceil((e1 - a) / tick));
        delta[c][x0]++; delta[c][Math.min(x1, n)]--;
      }
    }
    const exec = new Array(NCLS).fill(0), active = new Array(NCLS).fill(0);
    let idle = 0;
    for (let x = 0; x < n; x++) {
      const w = Math.min(tick, b - (a + x * tick));          // the last bucket may be partially filled
      if (w <= 0) break;
      let top = -1;
      for (let c = 0; c < NCLS; c++) {
        active[c] += delta[c][x];
        if (top < 0 && active[c] > 0) top = c;
      }
      if (top >= 0) exec[top] += w; else idle += w;
    }
    return {g, exec, raw, count, idle, waveTime, span: b - a};
  });
}
function mxDerive(r) {
  const span = Math.max((r.last || 0) - (r.first || 0), 0), win = Math.max((r.we || 0) - (r.wb || 0), 0);
  return Object.assign({}, r, {
    span, win, cap1: span * r.pipes, cap2: win * r.pipes,
    u1: span > 0 ? r.busy / (span * r.pipes) : 0,
    u2: win > 0 ? r.busy / (win * r.pipes) : 0,
    pro: Math.max((r.first || 0) - (r.wb || 0), 0),
    epi: Math.max((r.we || 0) - (r.last || 0), 0),
  });
}
function mxTotal(rows) {
  const t = {busy: 0, cap1: 0, cap2: 0, pro: 0, epi: 0, win: 0, span: 0, n: 0, cnt: rows.length};
  rows.forEach(r => {
    t.busy += r.busy; t.cap1 += r.cap1; t.cap2 += r.cap2;
    t.pro += r.pro; t.epi += r.epi; t.win += r.win; t.span += r.span; t.n += r.n || 0;
  });
  t.u1 = t.cap1 ? t.busy / t.cap1 : 0;
  t.u2 = t.cap2 ? t.busy / t.cap2 : 0;
  return t;
}
function mxSimdRows(V) {
  return ((V && V.mx) || []).filter(m => m.first != null)
    .map(m => mxDerive({name: 'SIMD ' + m.simd, key: m.simd, busy: m.busy, n: m.n, first: m.first, last: m.last, wb: m.wb, we: m.we, pipes: 1}));
}
function mxCuRows(R) {
  const mx = R.mx || {};
  return (mx.cus || []).filter(c => c.wb != null && c.we != null)
    .map(c => mxDerive({name: 'SE' + c.se + ' CU' + c.cu, se: c.se, cu: c.cu, busy: c.busy, n: 0,
                        first: c.first, last: c.last, wb: c.wb, we: c.we, waves: c.waves,
                        traced: c.traced, pipes: mx.simd_per_cu || 4}));
}
return {matrixUtil, origins, windowStats, priorityStats, mxDerive, mxTotal, mxSimdRows, mxCuRows};
})();
