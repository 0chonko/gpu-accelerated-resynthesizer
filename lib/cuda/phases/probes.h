#pragma once
/* Phases G and H: prepare and score the random probes. The order of the neighbours only decides how early a probe is rejected. */
#include <math.h>
#include "scoring.h"
#include "window.h"

HD static inline uint32_t pt_of_idx(const Dev &d, uint32_t idx)   /* corpus index -> point; rectangle corpora need no table (magic checked exhaustively at setup) */
{
  if (d.crect) { uint32_t q = (uint32_t)(((uint64_t)idx * d.cmagic) >> 40); return (uint32_t)(d.cx0 + (int)(idx - q * (uint32_t)d.cbw)) | ((uint32_t)(d.cy0 + (int)q) << 16); }
  return (uint32_t)d.cpts[idx];
}
HD static inline float color_weight(const Dev &d, uint32_t px)
{
  return d.wtab[px & 255] + d.wtab[256 + ((px >> 8) & 255)] + d.wtab[512 + ((px >> 16) & 255)];
}
/* 1..3 by the chance (4x2-pixel sector) that offset o shares a sector with offset of */
HD static inline float sector_boost(int32_t o, int32_t of)
{
  float dx = fabsf((float)((int16_t)(o & 0xffff) - (int16_t)(of & 0xffff))), dy = fabsf((float)((int16_t)((uint32_t)o >> 16) - (int16_t)((uint32_t)of >> 16)));
  return 1.f + 2.f * fmaxf(0.f, 1.f - dx * 0.25f) * fmaxf(0.f, 1.f - dy * 0.5f);
}
/* stores neighbour (o, px) at position rank of the reduced copy of slot base b */
HD static inline void put_reduced(const Dev &d, uint32_t q, size_t b, uint32_t rank, int32_t o, uint32_t px)
{
  d.rpix[b + rank] = px; d.roff[b + rank] = o;
  if (d.kb) { TInfo &in = d.tinfo[q]; in.ox[rank] = (int16_t)(o & 0xffff); in.oy[rank] = (int16_t)((uint32_t)o >> 16); in.col[rank] = px; }
}
/* rank of neighbour e, most discriminating first; with sord also weighted by sector_boost against the most discriminating
   neighbour (any order is exact) */
HD static inline uint32_t neighbor_rank(const Dev &d, size_t b, uint32_t e, uint32_t cnt)
{
  auto wgt = [&](uint32_t j) { return color_weight(d, d.pix[b + j]); };
  uint32_t rank = 0;
  if (!d.sord) {
    const float wi = wgt(e);
    for (uint32_t j = 1; j < cnt; j++) { float wj = wgt(j); if (j != e && (wj > wi || (wj == wi && j < e))) rank++; }
  } else {
    uint32_t fst = 1; float wf = wgt(1); for (uint32_t j = 2; j < cnt; j++) { float wj = wgt(j); if (wj > wf) { wf = wj; fst = j; } }
    auto key = [&](uint32_t j) { return j == fst ? wgt(j) : wgt(j) * sector_boost(d.soff[b + j], d.soff[b + fst]); };
    const float wi = key(e);
    for (uint32_t j = 1; j < cnt; j++) { float wj = key(j); if (j != e && (j == fst ? e != fst : (e != fst && (wj > wi || (wj == wi && j < e))))) rank++; }
  }
return rank;
}
/* G (non-scan part): per set target: init the probe key, queue it for probing, build the reduced neighbour copy (self dropped,
   most discriminating first). */
HD static void ph_G(const Dev &d, uint32_t gt, uint32_t nt)
{
  Ctl &c = *d.ctl; const uint32_t Pp = d.P, nr = ld32(&c.nr), PR = d.kb ? (uint32_t)d.probes : 0u, P2 = c.P2; const int type = c.pass ? 1 : 0;
  for (uint64_t it = gt; it < (uint64_t)nr * (Pp + PR); it += nt) {
    uint32_t q = (uint32_t)(it / (Pp + PR)), e = (uint32_t)(it % (Pp + PR)), k = d.rlist[q], r = k & d.wm;
    const uint32_t cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp;
    if (e >= Pp) { uint32_t j = e - Pp; d.idxb[(size_t)q * NPR + j] = pt_of_idx(d, d.stream[(d.offG[k - P2] + j) & d.smask]); continue; }
    if (e == 0) {
      d.skey[r] = (uint64_t)d.hbest[r] << 32; d.rnb[r] = (uint8_t)(cnt - 1);
      if (d.kb) { TInfo &in = d.tinfo[q]; uint32_t hb = d.hbest[r]; if (hb > INIT_CAP) hb = INIT_CAP; in.init_key = hb << JB; in.nb = (int)(cnt - 1); d.outk[q] = KEY_NONE; }
    }
    if (e >= 1 && e < cnt && (cnt > 16 || !d.worder))   /* with worder, ph_G_order handles up to 16 neighbours */
      put_reduced(d, q, b, neighbor_rank(d, b, e, cnt), d.soff[b + e], d.pix[b + e]);
  }
}

/* H: random probes, K1: one probe per lane (grid-stride). */
HD static void ph_H(const Dev &d, uint32_t lane, uint32_t nl)
{
  Ctl &c = *d.ctl; const uint32_t Pr = d.probes, nr = ld32(&c.nr), P2 = c.P2;
  for (uint64_t w = lane; w < (uint64_t)nr * Pr; w += nl) {
    uint32_t kk = (uint32_t)(w / Pr), j = (uint32_t)(w % Pr);
    uint32_t k = d.rlist[kk], r = k & d.wm;
    int32_t cp = d.cpts[d.stream[(d.offG[k - P2] + j) & d.smask]];
    uint64_t bk = ld64(&d.skey[r]);
    uint64_t thr = (bk >> 32) + (j + 1 < (uint32_t)bk ? 1u : 0u);
    uint32_t sum;
    if (evalr(d, r, ux(cp), uy(cp), thr, &sum)) a_min64(&d.skey[r], ((uint64_t)sum << 32) | (j + 1));
  }
}

#ifndef USE_CUDA
struct HBd { uint32_t b; uint32_t get() const { return b; } void upd(uint32_t k) { if (k < b) b = k; } };
struct HFe { const uint32_t *pix; int W, H; uint32_t operator()(int x, int y) const { return ((unsigned)x < (unsigned)W && (unsigned)y < (unsigned)H) ? pix[(size_t)y * W + x] : 0u; } };
struct HMe { const uint16_t *t; uint32_t operator()(int dd) const { return t[dd]; } };
static void ph_Hb_emu(const Dev &d)   /* host version of the probe kernel (shared bound, sequential probe order) */
{
  Ctl &c = *d.ctl; HFe f{d.cpix, d.W, d.H}; HMe m{d.metric256};
  for (uint32_t q = 0; q < c.nr; q++) {
    const TInfo &in = d.tinfo[q]; HBd bd{in.init_key};
    for (int j = 0; j < d.probes; j++) {
      uint32_t pt = d.idxb[(size_t)q * NPR + j]; uint32_t sum = 0;
      if (probe_range(f, m, in, pt & 0xffff, pt >> 16, 0, in.nb, sum, (uint32_t)j, bd)) bd.upd((sum << JB) | (uint32_t)j);
    }
    d.outk[q] = bd.b < in.init_key ? bd.b : KEY_NONE;
  }
}
#endif
