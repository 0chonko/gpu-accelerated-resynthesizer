#pragma once
/* Phase F: score the candidates proposed by the neighbours, in the order the CPU tries them, and find the first perfect match. */
#include "scoring.h"
#include "window.h"

/* F: heuristic phase of one set target; lane-strided over neighbours.  Steps are separated by __syncwarp in the kernel. */
HD static void h_s1(const Dev &d, uint32_t k, uint32_t lane)
{
  const uint32_t Pp = d.P, W = d.W, r = k & d.wm; const int type = d.ctl->pass ? 1 : 0;
  const uint32_t cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp; const int32_t tp = d.tpos[k];
  for (uint32_t e = lane; e < cnt; e += 32) {
    int32_t np = d.nb[type][(size_t)k * Pp + e], j = d.nj[type][(size_t)k * Pp + e];
    int dx = ux(np) - ux(tp), dy = uy(np) - uy(tp);
    int32_t src = src_of(d, j, k);
    uint32_t px = j < 0 ? d.timg[(size_t)uy(np) * W + ux(np)] : (src < 0 ? 0u : (d.cpix[(size_t)uy(src) * W + ux(src)] & 0xffffffu));
    int32_t off = (int32_t)(((uint32_t)dx & 0xffff) | ((uint32_t)dy << 16));
    d.srcp[b + e] = src; d.pix[b + e] = px; d.soff[b + e] = off; d.cand[b + e] = cand_of(d, src, off);
  }
}
HD static void h_s2(const Dev &d, uint32_t k, uint32_t lane)
{
  const uint32_t Pp = d.P, W = d.W, r = k & d.wm; const int type = d.ctl->pass ? 1 : 0;
  const uint32_t cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp;
  for (uint32_t e = lane; e < cnt; e += 32) {
    int32_t cp = d.cand[b + e]; uint32_t sc = INF32; uint8_t sk = 0;
    if (cp >= 0) {
      bool dup = false; for (uint32_t e2 = 0; e2 < e; e2++) if (d.cand[b + e2] == cp) { dup = true; break; }
      if (!dup) {
        size_t ci = (size_t)uy(cp) * W + ux(cp);
        if ((uint32_t)d.rprob[ci] == k + 1 && d.fmW[ci] >= k) sk = 1;
        else sc = 0;
      }
    }
    d.cskip[b + e] = sk; d.cscore[b + e] = sc;
  }
}
HD static void h_s2b(const Dev &d, uint32_t k, uint32_t lane)
{
  const uint32_t Pp = d.P, r = k & d.wm; const int type = d.ctl->pass ? 1 : 0;
  const uint32_t cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp;
  for (uint32_t it = lane; it < cnt * cnt; it += 32) {
    uint32_t e = it / cnt, i = it % cnt;
    if (d.cscore[b + e] == INF32) continue;
    int32_t cp = d.cand[b + e];
    a_add32(&d.cscore[b + e], pcost(d, r, i, ux(cp), uy(cp)));
  }
}
HD static void h_red(const Dev &d, uint32_t k)
{
  const uint32_t Pp = d.P, r = k & d.wm; const int type = d.ctl->pass ? 1 : 0;
  const uint32_t cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp;
  uint32_t best = INF32; int win = -1, z = -1, nm = 0; uint64_t sb = 0;
  for (uint32_t e = 0; e < cnt; e++) {
    uint32_t sc = d.cscore[b + e];
    if (sc != INF32) { if (sc < best) { best = sc; win = (int)e; } if (sc == 0 && z < 0) z = (int)e; }
  }
  const uint32_t es = z >= 0 ? (uint32_t)z : cnt - 1;
  for (uint32_t e = 0; e <= es; e++) {
    if (d.cskip[b + e]) sb |= 1ull << e;
    if ((z < 0 || (int)e < z) && d.cscore[b + e] != INF32) d.marks[b + nm++] = d.cand[b + e];
  }
  d.hbest[r] = best; d.hpt[r] = win >= 0 ? d.cand[b + win] : -1; d.perf[r] = z >= 0; d.nm[r] = (uint8_t)nm; d.estop[r] = (uint8_t)es; d.skip[r] = sb;
  d.evald[r] = 1;
  if (z >= 0) a_add64(&d.ctl->perfectEv, 1);
}
HD static void enlist(const Dev &d, uint32_t k)   /* non-perfect targets get a random phase: queue them */
{
  const uint32_t r = k & d.wm; if (d.perf[r]) return;
  uint32_t pos = a_add32(&d.ctl->nr, 1); d.rlist[pos] = k; d.rpos[r] = pos;
}
HD static void h_pred(const Dev &d, uint32_t k)
{
  const uint32_t r = k & d.wm; const int type = d.ctl->pass ? 1 : 0; const uint32_t cnt = d.nc[type][k]; const size_t b = (size_t)r * d.P;
  uint8_t z = 0; for (uint32_t e = 0; e < cnt; e++) if (d.cscore[b + e] == 0) z = 1;
  /* pass 0: a neighbour with no source yet is unknown, treat it as matching */
  if (!z && !d.ctl->pass) for (uint32_t e = 0; e < cnt && !z; e++) if (d.cscore[b + e] != INF32) {
    int32_t cp = d.cand[b + e]; uint32_t ks = 0;
    for (uint32_t i = 0; i < cnt; i++) { if (d.nj[0][(size_t)k * d.P + i] >= 0 && d.srcp[b + i] < 0) continue; ks += pcost(d, r, i, ux(cp), uy(cp)); }
    if (ks == 0) z = 1; }
  d.pperf[r] = z;
}
#ifdef USE_CUDA
/* ---- fused F, one warp per target, everything in shared memory ---- */
#ifndef F_LB
#define F_LB 1
#endif
#define FMAXC 64
struct FSh { int32_t off[FMAXC], cand[FMAXC]; uint32_t pix[FMAXC], sc[FMAXC]; uint8_t sk[FMAXC]; };
/* corpus word at (x,y) for F, 0 when outside the image or the corpus; from the tiled copy when it exists (same words, mask in the top byte) */
__device__ __forceinline__ uint32_t f_cfetch(const Dev &d, int x, int y)
{
  if (d.ctile) {
    unsigned X = x - d.cx0, Y = y - d.cy0; if (X >= (unsigned)d.cbw || Y >= (unsigned)d.cbh) return 0u;
    return __ldg(d.ctile + ((size_t)(Y >> 1) * d.ctw + (X >> 2)) * 8 + ((Y & 1) << 2) + (X & 3));
  }
  if (x < 0 || y < 0 || x >= d.W || y >= d.H) return 0u;
  return d.cpix[(size_t)y * d.W + x];
}
#ifndef F_CH
#define F_CH 8   /* neighbours per step between bound checks */
#endif
/* cost of a neighbour with colour p against corpus word c (0 = outside / masked -> out-of-corpus cost) */
#define F_WILD 0x80000000u   /* colour of a neighbour that has no source yet: predictions only, costs nothing (as in h_pred) */
__device__ __forceinline__ uint32_t f_term(uint32_t p, uint32_t c, const Dev &d)
{
  if (p & F_WILD) return 0;
  return (c >> 24) != 255 ? OUT_OF_CORPUS_COST : color_cost(d, p, c);
}
/* s1: neighbour data to shared; global copies only for evaluated targets (read by C, G) */
__device__ __forceinline__ void f_gather(const Dev &d, uint32_t k, uint32_t lane, bool pred, FSh &S, uint32_t cnt, int32_t tp, int32_t np0, int32_t nj0)
{
  const uint32_t Pp = d.P, W = d.W; const int type = d.ctl->pass ? 1 : 0;
  const size_t b = (size_t)(k & d.wm) * Pp;   /* first-level loads (nc, tpos, this lane's neighbour) were issued by the caller together with the kind test */
  for (uint32_t e = lane; e < cnt; e += 32) {
    int32_t np, j;
    if (e == lane) { np = np0; j = nj0; } else { np = d.nb[type][(size_t)k * Pp + e]; j = d.nj[type][(size_t)k * Pp + e]; }
    int dx = ux(np) - ux(tp), dy = uy(np) - uy(tp);
    int32_t src = src_of(d, j, k);
    uint32_t px = j < 0 ? d.timg[(size_t)uy(np) * W + ux(np)] : (src < 0 ? 0u : (f_cfetch(d, ux(src), uy(src)) & 0xffffffu));
    int32_t off = (int32_t)(((uint32_t)dx & 0xffff) | ((uint32_t)dy << 16)), cp = -1;
    uint8_t pre = 0;   /* skip-map test issued with the mask test (same level of the dependent loads); only used when the candidate is valid and not a duplicate */
    if (src >= 0) { const int cx = ux(src) - (int16_t)(off & 0xffff), cy = uy(src) - (int16_t)((uint32_t)off >> 16);
      if (cx >= 0 && cy >= 0 && cx < (int)W && cy < (int)d.H) {
        const size_t ci = (size_t)cy * W + cx; const uint64_t rp = d.rprob[ci]; const uint32_t fm = d.fmW[ci]; const uint32_t cw = f_cfetch(d, cx, cy);
        if ((cw >> 24) == 255) cp = pk(cx, cy);
        pre = ((uint32_t)rp == k + 1 && fm >= k); } }
    S.off[e] = off; S.pix[e] = (pred && type == 0 && j >= 0 && src < 0) ? F_WILD : (px & 0xffffffu); S.cand[e] = cp; S.sk[e] = pre;
    if (!pred) { d.srcp[b + e] = src; d.pix[b + e] = px; d.soff[b + e] = off; d.cand[b + e] = cp; }
  }
}
/* s2: duplicates against all earlier candidates, skip map (both map loads issued before the duplicate test) */
__device__ __forceinline__ void f_dedup(uint32_t lane, FSh &S, uint32_t cnt)
{
  for (uint32_t cb = 0; cb < cnt; cb += 32) {
    const uint32_t e = cb + lane; const bool in = e < cnt;
    int32_t cp = in ? S.cand[e] : -1; uint32_t sc = INF32; uint8_t sk = 0;
    const uint8_t pre = in ? S.sk[e] : 0;
    bool dup = false;
    if (cnt <= 32) { const uint32_t m = __match_any_sync(0xffffffffu, cp); dup = (m & ((1u << lane) - 1u)) != 0; }
    else if (cp >= 0) for (uint32_t e2 = 0; e2 < e; e2++) if (S.cand[e2] == cp) { dup = true; break; }
    if (cp >= 0 && !dup) { if (pre) sk = 1; else sc = 0; }
    if (in) { S.sk[e] = sk; S.sc[e] = sc; }
  }
}
/* sum over every step-th neighbour from first, F_CH loads at a time, stopping once it exceeds bnd */
__device__ __forceinline__ uint32_t f_sum(const Dev &d, const FSh &S, uint32_t cnt, int cx, int cy, uint32_t first, uint32_t step, uint32_t bnd)
{
  uint32_t sum = 0;
  for (uint32_t i0 = first; i0 < cnt; i0 += step * F_CH) {
    uint32_t cc[F_CH];
    #pragma unroll
    for (int u = 0; u < F_CH; u++) { const uint32_t i = i0 + step * u; cc[u] = 0;
      if (i < cnt) { const int32_t o = S.off[i]; cc[u] = f_cfetch(d, cx + (int16_t)(o & 0xffff), cy + (int16_t)((uint32_t)o >> 16)); } }
    #pragma unroll
    for (int u = 0; u < F_CH; u++) { const uint32_t i = i0 + step * u; if (i < cnt) sum += f_term(S.pix[i], cc[u], d); }
    if (sum > bnd) break;
  }
  return sum;
}
/* s2b: all (candidate, neighbour) pairs.  Bound: a candidate stops being summed once its partial sum exceeds bnd, a real score of
   another candidate (the first live one, summed in full across lanes) or 0 for predictions; it stays "scored", its value is > bnd,
   so best / first zero / marks are unchanged.  cnt<=16: lane = candidate, two neighbour halves; else lane = candidate. */
__device__ __forceinline__ void f_score(const Dev &d, uint32_t lane, FSh &S, uint32_t cnt, uint32_t bnd)
{
  const uint32_t ew = cnt <= 16 ? 16u : 32u, np2 = 32u / ew, e0 = lane & (ew - 1), part = lane / ew;
  for (uint32_t eb = 0; eb < cnt; eb += ew) {
    const uint32_t e = eb + e0; uint32_t sum = 0; const bool live = e < cnt && S.sc[e] != INF32;
    if (live) { const int32_t cp = S.cand[e]; sum = f_sum(d, S, cnt, ux(cp), uy(cp), 1 + part, np2, bnd); }
    if (np2 == 2) sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if (part == 0 && live) S.sc[e] = sum;
  }
}
/* best candidate, first perfect one, skip bits and marks of an evaluated target */
__device__ __forceinline__ void f_reduce(const Dev &d, uint32_t k, uint32_t lane, const FSh &S, uint32_t cnt)
{
  const uint32_t r = k & d.wm; const size_t b = (size_t)r * d.P;
  uint32_t best = INF32; int win = -1;
  for (uint32_t cb = 0; cb < cnt; cb += 32) {
    const uint32_t e = cb + lane; const uint32_t v = e < cnt ? S.sc[e] : INF32; uint32_t m = v;
    #pragma unroll
    for (int o = 16; o; o >>= 1) m = min(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (m < best) { best = m; win = (int)cb + __ffs(__ballot_sync(0xffffffffu, v == m)) - 1; }
  }
  const int z = best == 0 ? win : -1; const uint32_t es = z >= 0 ? (uint32_t)z : cnt - 1;
  uint64_t sb = 0; uint32_t nm = 0;
  for (uint32_t cb = 0; cb <= es; cb += 32) {
    const uint32_t e = cb + lane; const bool in = e <= es;
    sb |= (uint64_t)__ballot_sync(0xffffffffu, in && S.sk[e]) << cb;
    const bool mk = in && (z < 0 || (int)e < z) && S.sc[e] != INF32;
    const uint32_t mm = __ballot_sync(0xffffffffu, mk);
    if (mk) d.marks[b + nm + __popc(mm & ((1u << lane) - 1u))] = S.cand[e];
    nm += __popc(mm);
  }
  if (lane == 0) {
    d.hbest[r] = best; d.hpt[r] = win >= 0 ? S.cand[win] : -1; d.perf[r] = z >= 0; d.nm[r] = (uint8_t)nm; d.estop[r] = (uint8_t)es; d.skip[r] = sb;
    d.evald[r] = 1;
    if (z >= 0) a_add64(&d.ctl->perfectEv, 1);
    enlist(d, k);
  }
}
__device__ static void f_target(const Dev &d, uint32_t k, uint32_t lane, bool pred, FSh &S, uint32_t cnt, int32_t tp, int32_t np0, int32_t nj0)
{
  f_gather(d, k, lane, pred, S, cnt, tp, np0, nj0);
  SYNCW();
  f_dedup(lane, S, cnt);
  SYNCW();
  SYNCW();
  f_score(d, lane, S, cnt, pred ? 0u : 0xFFFFFFFFu);
  SYNCW();
  if (!pred) { f_reduce(d, k, lane, S, cnt); return; }
  uint32_t any = 0;
  for (uint32_t cb = 0; cb < cnt; cb += 32) { uint32_t e = cb + lane; any |= __ballot_sync(0xffffffffu, e < cnt && S.sc[e] == 0); }
  if (lane == 0) d.pperf[k & d.wm] = any != 0;
}
__device__ static void ph_F(const Dev &d, uint32_t lane, uint32_t gw, uint32_t nw)
{
  Ctl &c = *d.ctl; const uint32_t ns = ld32(&c.nset); const int type = c.pass ? 1 : 0;
  __shared__ FSh fsh[BS / 32]; FSh &S = fsh[threadIdx.x >> 5];
  const uint32_t k0 = gw < (uint32_t)d.Wn ? d.setlist[gw] : 0u;   /* speculative: same level as nset */
  const uint32_t np = ld32(&c.npred);
  for (uint32_t q = gw; q < ns + np; q += nw) {   /* set and predicted targets in one list: no second round of latency */
    const bool pr = q >= ns; const uint32_t k = (q == gw && !pr) ? k0 : pr ? d.predlist[q - ns] : d.setlist[q];
    const uint32_t kb_ = d.kindb[k & d.wm], cnt = d.nc[type][k]; const int32_t tp = d.tpos[k];
    int32_t np0 = 0, nj0 = -1; if (lane < d.P) { np0 = d.nb[type][(size_t)k * d.P + lane]; nj0 = d.nj[type][(size_t)k * d.P + lane]; }
    if (!pr && kb_ == 3) { if (lane == 0) enlist(d, k); continue; }
    if (cnt <= FMAXC) { f_target(d, k, lane, pr, S, cnt, tp, np0, nj0); SYNCW(); continue; }
    h_s1(d, k, lane); SYNCW();
    h_s2(d, k, lane); SYNCW();
    h_s2b(d, k, lane); SYNCW();
    if (lane == 0) { if (pr) h_pred(d, k); else { h_red(d, k); enlist(d, k); } }
    SYNCW();
  }
}
#else
static void ph_F_emu(const Dev &d)
{
  const uint32_t ns = d.ctl->nset;
  for (uint32_t q = 0; q < ns; q++) {
    const uint32_t k = d.setlist[q];
    if (d.kindb[k & d.wm] == 3) { enlist(d, k); continue; }
    for (uint32_t l = 0; l < 32; l++) h_s1(d, k, l);
    for (uint32_t l = 0; l < 32; l++) h_s2(d, k, l);
    for (uint32_t l = 0; l < 32; l++) h_s2b(d, k, l);
    h_red(d, k); enlist(d, k);
  }
  for (uint32_t q = 0; q < d.ctl->npred; q++) {
    const uint32_t k = d.predlist[q];
    for (uint32_t l = 0; l < 32; l++) h_s1(d, k, l);
    for (uint32_t l = 0; l < 32; l++) h_s2(d, k, l);
    for (uint32_t l = 0; l < 32; l++) h_s2b(d, k, l);
    h_pred(d, k);
  }
}
#endif
