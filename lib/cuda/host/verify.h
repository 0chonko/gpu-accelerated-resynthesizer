#pragma once
/* CPU emulation only: recompute every target that is about to be committed with the plain sequential algorithm. */
#include <stdio.h>
#include <vector>
#include "../phases/scoring.h"
#include "../phases/window.h"

/* ENGINE_VERIFY=1 (emulation only): recompute every slot about to commit with the plain sequential algorithm, from the true
   state (sv/old, a shadow R-map, the true stream offset) and report the first slot whose stored result differs. */
static std::vector<uint32_t> g_shadow; static uint64_t g_voff = 0; static int g_vbad = 0;
/* the neighbourhood of target k as the sequential algorithm sees it */
struct RefPatch { uint32_t cnt; int32_t src[64], off[64]; uint32_t pix[64]; };
struct RefResult { uint32_t best, draws; int32_t win; bool perfect; std::vector<int32_t> marks; };

static RefPatch ref_gather(const Dev &d, uint32_t k)
{
  const int type = d.ctl->pass ? 1 : 0; const uint32_t Pp = d.P; const int32_t tp = d.tpos[k];
  RefPatch p; p.cnt = d.nc[type][k]; const uint32_t cnt = p.cnt; int32_t *src = p.src, *off = p.off; uint32_t *pix = p.pix;
    for (uint32_t e = 0; e < cnt; e++) {
      int32_t np = d.nb[type][(size_t)k * Pp + e], j = d.nj[type][(size_t)k * Pp + e];
      int dx = ux(np) - ux(tp), dy = uy(np) - uy(tp);
      src[e] = j < 0 ? -1 : ((uint32_t)j < k ? d.sv[j] : d.old[j]);
      pix[e] = j < 0 ? d.timg[(size_t)uy(np) * d.W + ux(np)] : (src[e] < 0 ? 0u : (d.cpix[(size_t)uy(src[e]) * d.W + ux(src[e])] & 0xffffffu));
      off[e] = (int32_t)(((uint32_t)dx & 0xffff) | ((uint32_t)dy << 16));
    }
  return p;
}
static uint32_t ref_score(const Dev &d, const RefPatch &p, int px, int py)
{
  const uint32_t cnt = p.cnt; const int32_t *off = p.off; const uint32_t *pix = p.pix;
        uint32_t s = 0;
      for (uint32_t i = 0; i < cnt; i++) { int nx = px + (int16_t)(off[i] & 0xffff), ny = py + (int16_t)((uint32_t)off[i] >> 16);
        if (nx < 0 || ny < 0 || nx >= d.W || ny >= d.H) { s += OUT_OF_CORPUS_COST; continue; }
        uint32_t cc = d.cpix[(size_t)ny * d.W + nx]; if ((cc >> 24) != 255) { s += OUT_OF_CORPUS_COST; continue; }
        if (i == 0) continue; uint32_t t = pix[i];
        s += d.metric[256 + (int)(t & 255) - (int)(cc & 255)] + d.metric[256 + (int)((t >> 8) & 255) - (int)((cc >> 8) & 255)] + d.metric[256 + (int)((t >> 16) & 255) - (int)((cc >> 16) & 255)]; }
      return s;
}
/* candidates proposed by the neighbours first, then random probes; a score of 0 ends the search */
static RefResult ref_search(const Dev &d, const RefPatch &p, uint32_t k)
{
  const uint32_t cnt = p.cnt; const int32_t *src = p.src, *off = p.off;
  auto score = [&](int px, int py) { return ref_score(d, p, px, py); };
    uint32_t best = INF32; int32_t win = -1; bool perfect = false; std::vector<int32_t> marks;
    for (uint32_t e = 0; e < cnt && best != 0; e++) {
      int32_t cp = cand_of(d, src[e], off[e]); if (cp < 0) continue;
      bool own = false; for (int32_t m : marks) if (m == cp) own = true; if (own) continue;
      size_t ci = (size_t)uy(cp) * d.W + ux(cp); if (g_shadow[ci] == k) continue;
      uint32_t sc = score(ux(cp), uy(cp));
      if (sc < best) { best = sc; win = cp; }
      if (sc == 0) { perfect = true; break; }
      marks.push_back(cp);
    }
    uint32_t draws = 0; uint32_t hbest = best;
    if (!perfect) { draws = d.probes;
      for (int t = 0; t < d.probes; t++) { int32_t cp = d.cpts[d.stream[(g_voff + t) & d.smask]]; uint32_t sc = score(ux(cp), uy(cp));
        if (sc < best) { best = sc; win = cp; } if (sc == 0) { draws = t + 1; break; } } }
  return RefResult{hbest, draws, win, perfect, marks};
}
static void report_mismatch(const Dev &d, const RefPatch &p, const RefResult &ref, uint32_t k, int32_t fin)
{
  const Ctl &c = *d.ctl; const uint32_t r = k & d.wm, cnt = p.cnt, Pp = d.P; const uint32_t *pix = p.pix; const int32_t *off = p.off;
  const uint32_t hbest = ref.best, best = ref.best, draws = ref.draws; const bool perfect = ref.perfect; const std::vector<int32_t> &marks = ref.marks;
      fprintf(stderr, "VERIFY pass %u target %u: ref fin=%d perfect=%d draws=%u hbest=%u marks=%zu | engine fin=%d perfect=%d draws=%u hbest=%u marks=%u offused=%lld true_off=%llu\n",
              c.pass, k, fin, (int)perfect, draws, hbest, marks.size(), d.sv[k], d.perf[r], d.rdraws[r], d.hbest[r], d.nm[r], (long long)d.offused[r], (unsigned long long)g_voff);
      fprintf(stderr, "  ref best=%u cnt=%u rnb=%u P2=%u\n", best, cnt, d.rnb[r], c.P2);
      for (uint32_t kk = 0; kk + 1 < cnt; kk++) fprintf(stderr, "   rneigh %u: rpix=%06x roff=%08x\n", kk, d.rpix[(size_t)r*Pp+kk], (uint32_t)d.roff[(size_t)r*Pp+kk]);
      for (uint32_t e = 0; e < cnt; e++) fprintf(stderr, "   neigh %u: pix=%06x off=%08x | ref pix=%06x off=%08x\n", e, d.pix[(size_t)r*Pp+e], (uint32_t)d.soff[(size_t)r*Pp+e], pix[e], (uint32_t)off[e]);
      { uint32_t mn = INF32; int mj = -1; for (int t = 0; t < d.probes; t++) { int32_t cp = d.cpts[d.stream[(g_voff + t) & d.smask]]; uint32_t sm; if (evalr(d, r, ux(cp), uy(cp), 1ull << 40, &sm) && sm < mn) { mn = sm; mj = t; } }
        fprintf(stderr, "  engine-style unpruned min=%u at j=%d; key now=%llx\n", mn, mj, (unsigned long long)d.skey[r]); }
      if (marks.size() == d.nm[r]) fprintf(stderr, "  marks equal; hbest differs? %d\n", hbest != d.hbest[r]); }
static void verify_commit(const Dev &d)
{
  const Ctl &c = *d.ctl; const uint32_t P0 = c.P, wend = wend_of(d, P0, c.E);
  if (g_shadow.empty()) g_shadow.assign((size_t)d.W * d.H, 0xffffffffu);
  uint32_t fb = c.firstbad < wend ? c.firstbad : wend;
  for (uint32_t k = P0; k < fb; k++) {
    const uint32_t r = k & d.wm; const RefPatch p = ref_gather(d, k); const RefResult ref = ref_search(d, p, k);
    int32_t ov = d.old[k]; int32_t fin = (ref.win >= 0 && ref.win != ov) ? ref.win : ov;
    bool bad = fin != d.sv[k] || (ref.perfect != (bool)d.perf[r]) || (!ref.perfect && ref.draws != d.rdraws[r]) || ref.marks.size() != d.nm[r];
    if (bad && g_vbad < 3) { g_vbad++; report_mismatch(d, p, ref, k, fin); }
    for (int32_t m : ref.marks) g_shadow[(size_t)uy(m) * d.W + ux(m)] = k;
    g_voff += ref.draws;
  }
}
