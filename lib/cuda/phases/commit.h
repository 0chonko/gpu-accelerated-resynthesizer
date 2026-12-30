#pragma once
/* Phases C, D and E: check every evaluated target, commit the valid prefix, choose what to evaluate next. */
#include "window.h"

/* C: validity of every evaluated window target: stored neighbour sources, R-map skip decisions and stream offset must equal
   the true ones.  kindf bits: 1 sources changed, 2 skip decision changed, 4 offset changed.  firstbad = first target that
   cannot commit (not evaluated or inconsistent).  Warp per target, lane-strided over neighbours. */
HD static inline void note_bad(Ctl &c, uint32_t k)
{
  if (k < ld32(&c.firstbad)) a_min32(&c.firstbad, k);
}
#ifdef __CUDA_ARCH__
/* up to 32 neighbours: one neighbour per lane, two dependent rounds of loads instead of a chain; duplicate candidates by shuffles */
__device__ __forceinline__ void c_warp(const Dev &d, uint32_t lane, uint32_t k, uint32_t q)
{
  Ctl &c = *d.ctl; const uint32_t r = k & d.wm, Pp = d.P, W = d.W; const int type = c.pass ? 1 : 0;
      const size_t b = (size_t)r * Pp; const bool ev = d.evald[r]; const uint32_t cnt = d.nc[type][k];
      int32_t j = -1, cp = -1, sp = 0;
      if (lane < Pp) { j = d.nj[type][(size_t)k * Pp + lane]; cp = d.cand[b + lane]; sp = d.srcp[b + lane]; }
      const uint32_t es = d.estop[r], pf = d.perf[r]; const uint64_t skw = d.skip[r]; const int64_t ou = d.offused[r]; const uint64_t ob = d.offB[q];
      const bool act = lane < cnt;
      int32_t cur = 0; uint64_t rp = 0; uint32_t fm = 0;
      if (act) { cur = src_of(d, j, k); }
      if (act && cp >= 0) { size_t ci = (size_t)uy(cp) * W + ux(cp); rp = d.rprob[ci]; if ((uint32_t)rp == k + 1) fm = d.fmW[ci]; }   /* fmW only matters when the stale entry names this target */
      if (!ev) { if (lane == 0) note_bad(c, k); return; }
      uint32_t bits = (act && cur != sp) ? 1u : 0u;
      if (!__any_sync(0xffffffffu, bits & 1)) {
        bool dup = false;
        for (uint32_t e2 = 0; e2 < cnt; e2++) { int32_t c2 = __shfl_sync(0xffffffffu, cp, e2); if (e2 < lane && c2 == cp) dup = true; }
        if (act && lane <= es && cp >= 0 && !dup) {
          const bool ext = (uint32_t)rp == k + 1 && fm >= k;
          if (ext != (bool)((skw >> lane) & 1)) bits |= 2; } }
      if (lane == 0 && !pf && ou != (int64_t)ob) bits |= 4;
      bits = __reduce_or_sync(0xffffffffu, bits);   /* sm_80+ */
      if (lane == 0 && bits) { a_or32(&d.kindf[r], bits); note_bad(c, k); }
}
#endif
HD static inline void c_lanes(const Dev &d, uint32_t lane, uint32_t k, uint32_t q)
{
  Ctl &c = *d.ctl; const uint32_t r = k & d.wm, Pp = d.P, W = d.W; const int type = c.pass ? 1 : 0;
    if (!d.evald[r]) { if (lane == 0) note_bad(c, k); return; }
    const uint32_t cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp; uint32_t bits = 0;
    for (uint32_t e = lane; e < cnt; e += 32) {
      int32_t j = d.nj[type][(size_t)k * Pp + e];
      int32_t cur = src_of(d, j, k);
      if (cur != d.srcp[b + e]) bits |= 1;
    }
    const uint32_t es = d.estop[r];
#ifdef __CUDA_ARCH__
    const bool srcchg = __any_sync(0xffffffffu, bits & 1);   /* changed sources already force a redo with the heuristic: the skip check cannot add information */
#else
    const bool srcchg = false;
#endif
    if (!srcchg)
    for (uint32_t e = lane; e <= es && e < cnt; e += 32) {
      int32_t cp = d.cand[b + e]; if (cp < 0) continue;   /* sources unchanged: the stored candidates are the current ones */
      bool dup = false; for (uint32_t e2 = 0; e2 < e; e2++) if (d.cand[b + e2] == cp) { dup = true; break; }
      if (dup) continue;
      size_t ci = (size_t)uy(cp) * W + ux(cp);
      bool ext = (uint32_t)d.rprob[ci] == k + 1 && d.fmW[ci] >= k;
      if (ext != (bool)((d.skip[r] >> e) & 1)) bits |= 2;
    }
    if (lane == 0 && !d.perf[r] && d.offused[r] != (int64_t)d.offB[q]) bits |= 4;
    if (bits) { a_or32(&d.kindf[r], bits); note_bad(c, k); }
}
HD static void ph_C(const Dev &d, uint32_t lane, uint32_t gw, uint32_t nw)
{
  const Ctl &c = *d.ctl; const uint32_t P0 = c.P, wend = wend_of(d, P0, c.E);
  for (uint32_t q = gw; q < wend - P0; q += nw) {
    const uint32_t k = P0 + q;
#ifdef __CUDA_ARCH__
    if (d.P <= 32) { c_warp(d, lane, k, q); continue; }
#endif
    c_lanes(d, lane, k, q);
  }
}

/* D: commit [P, firstbad) */
HD static void ph_D(const Dev &d, uint32_t gt, uint32_t nt)
{
  Ctl &c = *d.ctl; const uint32_t P0 = c.P, wend = wend_of(d, P0, c.E), Pp = d.P;
  uint32_t fb = ld32(&c.firstbad); if (fb > wend) fb = wend;
  for (uint32_t it = gt; it < (fb - P0) * Pp; it += nt) {
    uint32_t q = it / Pp, m = it % Pp, k = P0 + q, r = k & d.wm;
    if (m < d.nm[r]) { int32_t cc = d.marks[(size_t)r * Pp + m]; a_max64(&d.rprob[(size_t)uy(cc) * d.W + ux(cc)], ((uint64_t)(c.rounds + 1) << 32) | (k + 1)); }
    if (m == 0) {
      uint32_t dr = d.perf[r] ? 0u : d.rdraws[r];
      d.lastDraws[k] = (uint16_t)dr;
      if (d.sv[k] != d.old[k]) a_add32(&c.betters, 1);
      a_add64(&c.draws, dr); a_add64(&c.committed, 1);
      d.evald[r] = 0; d.rd[r] = 0; d.pdeps[r] = 255;
    }
  }
}

/* E: select the evaluation set among [P2, wend2). */
HD static void ph_E(const Dev &d, uint32_t gt, uint32_t nt)
{
  Ctl &c = *d.ctl; const uint32_t P0 = c.P, wend = wend_of(d, P0, c.E), Pp = d.P; const int type = c.pass ? 1 : 0;
  uint32_t fb = ld32(&c.firstbad); if (fb > wend) fb = wend;
  const uint32_t P2 = fb, wend2 = wend_of(d, P2, c.E);
  for (uint32_t k = P2 + gt; k < wend2; k += nt) {
    const uint32_t r = k & d.wm; uint32_t kd = 255;
    if (k < wend && d.evald[r]) {
      uint32_t bits = d.kindf[r]; if (!bits) continue;
      kd = (bits & 3) ? 1 : 3;
    } else {
      bool ready = true; const uint32_t cnt = d.nc[type][k]; uint32_t evd = 0;
      for (uint32_t e = 1; e < cnt; e++) {
        int32_t j = d.nj[type][(size_t)k * Pp + e];
        if (j >= 0 && (uint32_t)j >= P2 && (uint32_t)j < k) { if (d.evald[(uint32_t)j & d.wm]) evd++; else ready = false; }
      }
      if (ready) kd = 0;
      else if (evd != (k >= wend ? 255u : (uint32_t)d.pdeps[r])) { d.pdeps[r] = (uint8_t)evd; d.predlist[a_add32(&c.npred, 1)] = k; continue; }
      else continue;
    }
    if (kd != 255) {
      d.setlist[a_add32(&c.nset, 1)] = k; d.kindb[r] = (uint8_t)kd; d.rd[r] = 0;
      if (kd == 0) a_add64(&c.firstEv, 1); else if (kd == 1) a_add64(&c.redoH, 1); else a_add64(&c.redoR, 1);
    }
  }
}
