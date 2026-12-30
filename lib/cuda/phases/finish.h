#pragma once
/* Phases I and Z: store the results of the round and advance the window. */
#include "window.h"

/* I: finalize the set targets, clear the first-marker table and the consistency flags. */
HD static void ph_I(const Dev &d, uint32_t gt, uint32_t nt)
{
  Ctl &c = *d.ctl; const uint32_t ns = ld32(&c.nset), P2 = c.P2, nt_ = ld32(&c.ntouched);
  for (uint32_t q = gt; q < ns; q += nt) {
    uint32_t k = d.setlist[q], r = k & d.wm; int32_t win; uint32_t sc, draws; bool any;
    if (d.perf[r]) { win = d.hpt[r]; sc = 0; draws = 0; any = true; d.offused[r] = -1; }
    else {
      uint64_t key = ld64(&d.skey[r]); uint32_t idx = (uint32_t)key; sc = (uint32_t)(key >> 32);
      if (d.kb) { uint32_t ik = d.outk[d.rpos[r]]; uint32_t hb = d.hbest[r]; if (hb > INIT_CAP) hb = INIT_CAP;
        if (ik < (hb << JB)) { sc = ik >> JB; idx = (ik & 1023u) + 1; } else { sc = d.hbest[r]; idx = 0; } }
      any = !(sc == INF32 && idx == 0);
      win = idx ? d.cpts[d.stream[(d.offG[k - P2] + idx - 1) & d.smask]] : d.hpt[r];
      draws = (sc == 0 && idx > 0) ? idx : (uint32_t)d.probes;
      d.offused[r] = (int64_t)d.offG[k - P2];
    }
    int32_t ov = d.old[k];
    d.sv[k] = (any && win != ov) ? win : ov;
    d.rdraws[r] = draws; d.rd[r] = 1;
  }
  for (uint32_t i = gt; i < nt_; i += nt) d.fmW[d.touched[i]] = INF32;
  for (uint32_t r = gt; r < (uint32_t)d.Wn; r += nt) d.kindf[r] = 0;
}

/* Z: advance (one thread) */
HD static void ph_Z(const Dev &d)
{
  Ctl &c = *d.ctl;
  /* the window base feeds both the offsets used and the offsets they are checked against, so check it on its own: it must equal
     the number of draws committed so far */
  if (c.oP2 != ld64(&c.draws)) { c.status = ST_BROKEN; return; }
  c.rounds++; c.P = c.P2; c.oP = c.oP2;
  c.nset = 0; c.npred = 0; c.nr = 0; c.ntouched = 0; c.firstbad = INF32; c.cpold = 0;
  if (c.P >= c.E) {
    float frac = (float)c.betters / (uint32_t)d.N;     /* same expression as refiner.h */
    if (frac < 0.1 || c.pass + 1 >= (uint32_t)d.npass) { c.status = ST_DONE; return; }
    c.pass++; c.P = 0; c.betters = 0; c.E = (uint32_t)d.passN[c.pass]; c.cpold = 1;
  }
  if (c.gend < c.oP + 2ull * (d.Wn + 2) * d.probes)   /* a round commits up to Wn targets, then probes up to Wn targets ahead */ c.status = ST_NEED_CHUNK;
}
