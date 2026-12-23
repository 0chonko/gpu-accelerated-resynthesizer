/* Exact resynthesizer engine, round-based schedule.  One source, two builds:
     -DEMU   : CPU emulation, every phase is a __host__ __device__ function run by a loop over lanes
     -DUSE_CUDA : one persistent cooperative kernel, grid.sync between the same phases
   Semantics: byte-identical to the stock single-threaded engine.  See NOTES at the end of the file.

   Per round (a conflict-free run of consecutive targets, planned on the host from the target order):
     gather -> stale/conflict check -> heuristic -> prefix of draws -> random probes -> commit -> advance
*/
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "prep.h"
#ifdef USE_CUDA
#include "rng/mtstream.cuh"
#endif

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#define HD __host__ __device__
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(3); } } while (0)
#else
#define HD
#endif

/* Compile-time kernel choices for the random-probe phase:
   PROBE_ORDER=1  neighbours of the random probes sorted most-discriminating first (sum is order independent, exact)
   PROBE_REFILL=1 K2-style: every lane takes the next probe from a shared counter as soon as its probe is rejected/finished,
                  stepping one neighbour per iteration; =0 one probe per lane per grid-stride step (K1 style). */
#ifndef PROBE_ORDER
#define PROBE_ORDER 1
#endif
#ifndef PROBE_REFILL
#define PROBE_REFILL 1
#endif
#define INF32 0xFFFFFFFFu
#define OUT_OF_CORPUS_COST (65535u * 3u)   /* MAX_WEIGHT * img_match_bpp, map weight 0 */

enum { ST_RUN = 0, ST_NEED_CHUNK = 1, ST_DONE = 2 };

struct Ctl {
  uint32_t status;
  uint32_t pass, cur, n, partial, betters, nstale, blkdone;
  uint32_t nextw[2];                  /* probe refill counters, double buffered by round parity */
  uint64_t sbase, gend;               /* absolute stream index of next unconsumed draw / one past the last generated draw */
  uint64_t rounds, truncStale, truncPartial, heurPerfect, committed, draws;
};

struct Dev {
  int W, H, N, ncorp, P, probes, npass, maxs;
  int passN[6];
  uint64_t smask;                     /* random stream is a ring of smask+1 entries indexed by absolute position & smask */
  const uint32_t *cpix;
  uint32_t *timg;
  int32_t *src;
  uint32_t *rprob, *scratch;
  const int32_t *cpts, *tpos;
  const int32_t *nb[2]; const uint8_t *nc[2]; const int32_t *rend[2];
  uint32_t *stream;
  const float *wtab;   /* [3][256] expected cost of a neighbour channel value against the corpus (ordering only) */
  /* slot arrays */
  uint32_t *s_pix; int32_t *s_off, *s_src, *s_cand, *s_marks;
  uint32_t *s_tidx, *s_hbest, *s_cscore; float *s_w; uint8_t *s_stale; int32_t *s_hpt; uint8_t *s_cnt, *s_hperf, *s_nm, *s_changed;
  int32_t *s_tpos;
  uint32_t *s_rpix; int32_t *s_roff; uint8_t *s_rnb;   /* random-probe neighbour copy: self dropped, optionally reordered */
  uint64_t *s_key;
  Ctl *ctl;
  unsigned long long *prof;   /* PROF: [2 observers][7 phases][2] cycle sums (work, wait at grid.sync) + [2] round counts */
};

/* ---- atomics: real ones in device code; host code (emulation) loops lanes sequentially ---- */
HD static inline void a_min32(uint32_t *p, uint32_t v)
{
#ifdef __CUDA_ARCH__
  atomicMin(p, v);
#else
  if (v < *p) *p = v;
#endif
}
HD static inline void a_max32(uint32_t *p, uint32_t v)
{
#ifdef __CUDA_ARCH__
  atomicMax(p, v);
#else
  if (v > *p) *p = v;
#endif
}
HD static inline void a_min64(uint64_t *p, uint64_t v)
{
#ifdef __CUDA_ARCH__
  atomicMin((unsigned long long *)p, (unsigned long long)v);
#else
  if (v < *p) *p = v;
#endif
}
HD static inline uint32_t a_add32(uint32_t *p, uint32_t v)
{
#ifdef __CUDA_ARCH__
  return atomicAdd(p, v);
#else
  uint32_t o = *p; *p += v; return o;
#endif
}
HD static inline uint64_t ld64(const uint64_t *p)
{
#ifdef __CUDA_ARCH__
  return *(volatile const uint64_t *)p;
#else
  return *p;
#endif
}

HD static inline int ux(int32_t p) { return p & 0xffff; }
HD static inline int uy(int32_t p) { return (int)((uint32_t)p >> 16); }
HD static inline int32_t pk(int x, int y) { return (int32_t)((uint32_t)x | ((uint32_t)y << 16)); }

/* computeBestFit core: score of corpus point (px,py) against slot s, early-out when sum >= thr.
   Returns true if the loop completed (sum < thr at every check), score in *out. */
HD static inline bool eval(const Dev &d, const uint16_t *metric, uint32_t s, int px, int py, uint64_t thr, uint32_t *out)
{
  const int P = d.P, W = d.W, H = d.H;
  const uint32_t cnt = d.s_cnt[s];
  const uint32_t *pix = d.s_pix + (size_t)s * P;
  const int32_t *off = d.s_off + (size_t)s * P;
  uint32_t sum = 0;
  for (uint32_t i = 0; i < cnt; i++) {
    int32_t o = off[i];
    int nx = px + (int16_t)(o & 0xffff), ny = py + (int16_t)((uint32_t)o >> 16);
    bool bad = nx < 0 || ny < 0 || nx >= W || ny >= H;
    uint32_t c = 0;
    if (!bad) { c = d.cpix[(size_t)ny * W + nx]; bad = (c >> 24) != 255; }
    if (bad) sum += OUT_OF_CORPUS_COST;
    else if (i) {
      uint32_t t = pix[i];
      sum += metric[256 + (int)(t & 255) - (int)(c & 255)];
      sum += metric[256 + (int)((t >> 8) & 255) - (int)((c >> 8) & 255)];
      sum += metric[256 + (int)((t >> 16) & 255) - (int)((c >> 16) & 255)];
    }
    if ((uint64_t)sum >= thr) return false;
  }
  *out = sum;
  return true;
}

/* Random-probe scoring over the reduced neighbour copy (self dropped: a corpus point never scores out of corpus at offset 0). */
HD static inline uint32_t rcost(const Dev &d, const uint16_t *metric, uint32_t s, uint32_t k, int px, int py)
{
  const size_t q = (size_t)s * d.P + k;
  int32_t o = d.s_roff[q];
  int nx = px + (int16_t)(o & 0xffff), ny = py + (int16_t)((uint32_t)o >> 16);
  if (nx < 0 || ny < 0 || nx >= d.W || ny >= d.H) return OUT_OF_CORPUS_COST;
  uint32_t c = d.cpix[(size_t)ny * d.W + nx];
  if ((c >> 24) != 255) return OUT_OF_CORPUS_COST;
  uint32_t t = d.s_rpix[q];
  return (uint32_t)metric[256 + (int)(t & 255) - (int)(c & 255)] + metric[256 + (int)((t >> 8) & 255) - (int)((c >> 8) & 255)]
       + metric[256 + (int)((t >> 16) & 255) - (int)((c >> 16) & 255)];
}
HD static inline bool evalr(const Dev &d, const uint16_t *metric, uint32_t s, int px, int py, uint64_t thr, uint32_t *out)
{
  const uint32_t nb = d.s_rnb[s];
  uint32_t sum = 0;
  if (nb == 0) { if (thr == 0) return false; *out = 0; return true; }
  for (uint32_t k = 0; k < nb; k++) {
    sum += rcost(d, metric, s, k, px, py);
    if ((uint64_t)sum >= thr) return false;
  }
  *out = sum;
  return true;
}

/* ---------------- v2 round structure: 2 grid syncs per round ----------------
   Stage G (warp per slot, lanes = neighbours):  gather -> candidate scores -> reduce (heuristic result, marks, neighbour copy)
        grid.sync
   Stage P (all blocks): per-block round plan (conflict limit, prefix of draws), random probes,
        the last block to finish does commit + advance (threadfence-reduction pattern)
        grid.sync
   Hazards:
   - G reads timg/src/rprob written by the previous round's commit: separated by the closing grid.sync.
   - G writes slot arrays read by P: separated by the grid.sync between them.  Lanes of one warp exchange data through global
     slot arrays separated by __syncwarp (st1 -> st2 -> st3/reduce).
   - Heuristic candidates skipped because rprob[c]==target index (stale own entry) are decided against the committed map only
     (optimistic).  That is wrong only if an earlier target of the same round marked c (it would overwrite the entry).  The
     plan phase of every block checks, for slots flagged stale, the ACTUAL mark lists of earlier slots; the first conflicting
     slot cuts the round (limit).  Slots before the cut only depend on slots before them, so they are right by induction.
   - Probes of slots >= limit are never issued; probes read only slot arrays written in G.
   - Commit runs after every block has counted itself in blkdone (after its last probe atomic); the last block fences,
     reads keys with volatile loads, and no other block touches slot arrays or ctl until the closing grid.sync.
   - Marks: atomicMax(scratch, tidx+1) by all, block barrier, then winners write rprob and clear scratch (last writer wins). */
struct RoundPlan { uint32_t limit, nnp, nwork; uint32_t np[256]; uint64_t offs[256]; };

HD static inline uint64_t a_add64(uint64_t *p, uint64_t v)
{
#ifdef __CUDA_ARCH__
  return atomicAdd((unsigned long long *)p, (unsigned long long)v);
#else
  uint64_t o = *p; *p += v; return o;
#endif
}
HD static inline uint32_t ld32(const uint32_t *p)
{
#ifdef __CUDA_ARCH__
  return *(volatile const uint32_t *)p;
#else
  return *p;
#endif
}

/* G.1: gather neighbour i of slot s (value-dependent part; positions come from the host plan). */
HD static void g_st1(const Dev &d, uint32_t s, uint32_t i)
{
  const Ctl &c = *d.ctl; const int P = d.P, W = d.W, H = d.H;
  const int type = c.pass ? 1 : 0;
  uint32_t tidx = c.cur + s, cnt = d.nc[type][tidx];
  size_t k = (size_t)s * P + i;
  if (i == 0) { d.s_tidx[s] = tidx; d.s_cnt[s] = (uint8_t)cnt; d.s_tpos[s] = d.tpos[tidx]; d.s_stale[s] = 0; }
  d.s_cand[k] = -1;
  if (i >= cnt) return;
  int32_t tp = d.tpos[tidx];
  int32_t np = d.nb[type][(size_t)tidx * P + i];
  size_t ni = (size_t)uy(np) * W + ux(np);
  int dx = ux(np) - ux(tp), dy = uy(np) - uy(tp);
  d.s_pix[k] = d.timg[ni];
  d.s_off[k] = (int32_t)(((uint32_t)dx & 0xffff) | ((uint32_t)dy << 16));
  int32_t sp = d.src[ni];
  if (sp != -1) {
    int cx = ux(sp) - dx, cy = uy(sp) - dy;
    if (cx >= 0 && cy >= 0 && cx < W && cy < H && (d.cpix[(size_t)cy * W + cx] >> 24) == 255) d.s_cand[k] = pk(cx, cy);
  }
}
/* G.2: heuristic probe of candidate i, full score (no bound).  The sequential loop's result depends only on the
   candidates' scores (first occurrence of a corpus point, not stale), see g_reduce.  Also the ordering weight. */
HD static void g_st2(const Dev &d, const uint16_t *metric, uint32_t s, uint32_t i)
{
  const int P = d.P, W = d.W;
  const uint32_t cnt = d.s_cnt[s];
  size_t k = (size_t)s * P + i;
  uint32_t sc = INF32; float w = 0;
  if (i < cnt) {
    int32_t cp = d.s_cand[k];
    if (cp >= 0) {
      if (d.rprob[(size_t)uy(cp) * W + ux(cp)] == d.s_tidx[s]) d.s_stale[s] = 1;
      else {
        bool dup = false;
        for (uint32_t j = 0; j < i; j++) if (d.s_cand[(size_t)s * P + j] == cp) { dup = true; break; }
        if (!dup) eval(d, metric, s, ux(cp), uy(cp), 1ull << 40, &sc);
      }
    }
    uint32_t t = d.s_pix[k];
    w = d.wtab[t & 255] + d.wtab[256 + ((t >> 8) & 255)] + d.wtab[512 + ((t >> 16) & 255)];
  }
  d.s_cscore[k] = sc; d.s_w[k] = w;
}
/* G.3: place neighbour i (i>=1) into the random-probe copy at its rank. */
HD static void g_st3(const Dev &d, uint32_t s, uint32_t i)
{
  const int P = d.P; const uint32_t cnt = d.s_cnt[s];
  if (i < 1 || i >= cnt) return;
  size_t b = (size_t)s * P; uint32_t rank = i - 1;
#if PROBE_ORDER
  rank = 0; float wi = d.s_w[b + i];
  for (uint32_t j = 1; j < cnt; j++) { float wj = d.s_w[b + j]; if (j != i && (wj > wi || (wj == wi && j < i))) rank++; }
#endif
  d.s_rpix[b + rank] = d.s_pix[b + i]; d.s_roff[b + rank] = d.s_off[b + i];
}
/* G.4 (one lane): sequential-loop result from the candidate scores.
   best = earliest minimum; perfect = first score 0; marks = scored candidates strictly before the first 0 (all if none). */
HD static void g_reduce(const Dev &d, uint32_t s)
{
  const int P = d.P; const uint32_t cnt = d.s_cnt[s]; const size_t b = (size_t)s * P;
  uint32_t best = INF32; int win = -1, z = -1, nm = 0;
  for (uint32_t i = 0; i < cnt; i++) {
    uint32_t sc = d.s_cscore[b + i];
    if (sc != INF32) { if (sc < best) { best = sc; win = (int)i; } if (sc == 0 && z < 0) z = (int)i; }
  }
  for (uint32_t i = 0; i < cnt; i++) {
    if (z >= 0 && (int)i >= z) break;
    if (d.s_cscore[b + i] != INF32) d.s_marks[b + nm++] = d.s_cand[b + i];
  }
  d.s_hbest[s] = best; d.s_hpt[s] = win >= 0 ? d.s_cand[b + win] : -1; d.s_hperf[s] = z >= 0; d.s_nm[s] = (uint8_t)nm;
  d.s_key[s] = ((uint64_t)best << 32);
  d.s_rnb[s] = (uint8_t)(cnt - 1);
  if (d.s_stale[s]) a_add32(&d.ctl->nstale, 1);
}

/* plan: this slot, if its stale entry could have been overwritten by an earlier slot of the round (else INF32). */
HD static uint32_t slot_conflict(const Dev &d, uint32_t t)
{
  if (!d.s_stale[t]) return INF32;
  const int P = d.P, W = d.W; const uint32_t tidx = d.s_tidx[t], cnt = d.s_cnt[t];
  for (uint32_t i = 0; i < cnt; i++) {
    int32_t cp = d.s_cand[(size_t)t * P + i];
    if (cp < 0 || d.rprob[(size_t)uy(cp) * W + ux(cp)] != tidx) continue;
    for (uint32_t s2 = 0; s2 < t; s2++) for (uint32_t m = 0; m < d.s_nm[s2]; m++) if (d.s_marks[(size_t)s2 * P + m] == cp) return t;
  }
  return INF32;
}
#ifndef USE_CUDA
/* emulation: sequential equivalent of the block-parallel plan in k_engine */
static void plan_seq(const Dev &d, RoundPlan &pl)
{
  const Ctl &c = *d.ctl; uint32_t lim = c.n;
  if (c.nstale) for (uint32_t t = 0; t < c.n; t++) { uint32_t x = slot_conflict(d, t); if (x < lim) lim = x; }
  pl.limit = lim; pl.nnp = 0; uint64_t cum = c.sbase;
  for (uint32_t s = 0; s < lim; s++) { pl.offs[s] = cum; if (!d.s_hperf[s]) { cum += d.probes; pl.np[pl.nnp++] = s; } }
  pl.nwork = pl.nnp * (uint32_t)d.probes;
}
#endif

/* P: random probes. K1 (PROBE_REFILL=0): grid-stride one probe per lane.  K2: refill from a per-round counter. */
#if !PROBE_REFILL
HD static void p_probe(const Dev &d, const uint16_t *metric, const RoundPlan &pl, uint32_t lane, uint32_t nl)
{
  Ctl &c = *d.ctl; const uint32_t Pr = d.probes;
  for (uint64_t w = lane; w < pl.nwork; w += nl) {
    uint32_t k = (uint32_t)(w / Pr), j = (uint32_t)(w % Pr);
    uint32_t s = pl.np[k];
    int32_t cp = d.cpts[d.stream[(pl.offs[s] + j) & d.smask]];
    uint64_t bk = ld64(&d.s_key[s]);
    uint64_t thr = (bk >> 32) + (j + 1 < (uint32_t)bk ? 1u : 0u);
    uint32_t sum;
    if (evalr(d, metric, s, ux(cp), uy(cp), thr, &sum)) {
      a_min64(&d.s_key[s], ((uint64_t)sum << 32) | (j + 1));
      if (sum == 0 && j + 1 < Pr) a_min32(&c.partial, s);
    }
  }
}
#else
HD static void p_probe(const Dev &d, const uint16_t *metric, const RoundPlan &pl, uint32_t lane, uint32_t nl)
{
  (void)lane; (void)nl;
  Ctl &c = *d.ctl; const uint32_t Pr = d.probes; uint32_t *ctr = &c.nextw[c.rounds & 1];
  bool act = false; uint32_t s = 0, j = 0, k = 0, nb = 0, sum = 0; int px = 0, py = 0; uint64_t thr = 0;
  for (;;) {
    if (!act) {
      uint32_t w = a_add32(ctr, 1);
      if (w >= pl.nwork) break;
      uint32_t kk = w / Pr; j = w % Pr; s = pl.np[kk];
      int32_t cp = d.cpts[d.stream[(pl.offs[s] + j) & d.smask]];
      px = ux(cp); py = uy(cp);
      uint64_t bk = ld64(&d.s_key[s]);
      thr = (bk >> 32) + (j + 1 < (uint32_t)bk ? 1u : 0u);
      nb = d.s_rnb[s]; k = 0; sum = 0; act = true;
      if (nb == 0) { act = false; if (thr != 0) { a_min64(&d.s_key[s], (uint64_t)(j + 1)); if (j + 1 < Pr) a_min32(&c.partial, s); } continue; }
    }
    sum += rcost(d, metric, s, k, px, py); k++;
    if ((uint64_t)sum >= thr) { act = false; continue; }
    if (k == nb) {
      a_min64(&d.s_key[s], ((uint64_t)sum << 32) | (j + 1));
      if (sum == 0 && j + 1 < Pr) a_min32(&c.partial, s);
      act = false;
    }
  }
}
#endif

HD static inline uint32_t plan_end(const Dev &d, const RoundPlan &pl) { uint32_t e = pl.limit, p = ld32(&d.ctl->partial); if (p < e) e = p + 1; return e; }

/* commit part 1, slot t (< end): pixel/source write, draw count, betters, marks into scratch (atomic max). */
HD static void c_part1(const Dev &d, const RoundPlan &pl, uint32_t end, uint32_t t)
{
  Ctl &c = *d.ctl; const int P = d.P, W = d.W;
  if (t >= end) return;
  uint64_t key = ld64(&d.s_key[t]);
  uint32_t idx = (uint32_t)key, sc = (uint32_t)(key >> 32);
  uint32_t tid = d.s_tidx[t];
  for (uint32_t m = 0; m < d.s_nm[t]; m++) { int32_t cp = d.s_marks[(size_t)t * P + m]; a_max32(&d.scratch[(size_t)uy(cp) * W + ux(cp)], tid + 1); }
  uint32_t draws = 0;
  if (d.s_hperf[t]) a_add64(&c.heurPerfect, 1);
  else draws = (sc == 0 && idx > 0) ? idx : (uint32_t)d.probes;
  a_add64(&c.sbase, draws); a_add64(&c.draws, draws);
  if (!(sc == INF32 && idx == 0)) {
    int32_t win = idx ? d.cpts[d.stream[(pl.offs[t] + idx - 1) & d.smask]] : d.s_hpt[t];
    int32_t tp = d.s_tpos[t]; size_t ti = (size_t)uy(tp) * W + ux(tp);
    if (d.src[ti] != win) {
      d.timg[ti] = d.cpix[(size_t)uy(win) * W + ux(win)] & 0xffffffu; d.src[ti] = win; a_add32(&c.betters, 1);
    }
  }
}
/* commit part 2 (after a barrier): winners of the atomic max apply their marks; item = (slot, mark). */
HD static void c_part2(const Dev &d, uint32_t end, uint32_t item)
{
  const int P = d.P, W = d.W;
  uint32_t t = item / P, m = item % P;
  if (t >= end || m >= d.s_nm[t]) return;
  int32_t cp = d.s_marks[(size_t)t * P + m]; size_t ci = (size_t)uy(cp) * W + ux(cp);
  uint32_t tid = d.s_tidx[t];
  if (ld32(&d.scratch[ci]) == tid + 1) { d.rprob[ci] = tid; d.scratch[ci] = 0; }
}
/* advance (one thread): schedule, pass logic, next round size, chunk check, resets. */
HD static void c_advance(const Dev &d, const RoundPlan &pl, uint32_t end)
{
  Ctl &c = *d.ctl;
  c.rounds++; c.committed += end;
  if (pl.limit < c.n) c.truncStale++;
  if (end < pl.limit) c.truncPartial++;
  c.cur += end;
  c.partial = INF32; c.nstale = 0; c.blkdone = 0; c.nextw[c.rounds & 1] = 0;
  if (c.cur >= (uint32_t)d.passN[c.pass]) {
    /* same expression as refiner.h: (float) betters / targetPoints->len < IMAGE_SYNTH_TERMINATE_FRACTION */
    float frac = (float)c.betters / (uint32_t)d.N;
    if (frac < 0.1 || c.pass + 1 >= (uint32_t)d.npass) { c.status = ST_DONE; return; }
    c.pass++; c.cur = 0; c.betters = 0;
  }
  const int type = c.pass ? 1 : 0;
  uint32_t e = (uint32_t)d.rend[type][c.cur];
  if (e > (uint32_t)d.passN[c.pass]) e = (uint32_t)d.passN[c.pass];
  c.n = e - c.cur;
  if ((uint64_t)c.n * d.probes > c.gend - c.sbase) c.status = ST_NEED_CHUNK;
}

#ifdef USE_CUDA
__global__ void k_engine(Dev d, const uint16_t *metric_g)
{
  __shared__ uint16_t sm[512];
  __shared__ RoundPlan pl;
  __shared__ uint32_t scan[256]; __shared__ uint32_t is_last;
  for (int i = threadIdx.x; i < 512; i += blockDim.x) sm[i] = metric_g[i];
  __syncthreads();
  cg::grid_group g = cg::this_grid();
  Ctl &c = *d.ctl;
  const uint32_t tid = threadIdx.x, nl = gridDim.x * blockDim.x, lane = blockIdx.x * blockDim.x + tid;
  const uint32_t gw = lane >> 5, nw = nl >> 5, wl = tid & 31, P = d.P;
#ifdef PROF
  const int obs = (tid == 0) ? (blockIdx.x == 0 ? 0 : (blockIdx.x == gridDim.x - 1 ? 1 : -1)) : -1;
  long long t0 = clock64(), t1, t2; int ph;
  #define PSTAMP { t1 = clock64(); g.sync(); t2 = clock64(); if (obs >= 0) { d.prof[(obs * 7 + ph) * 2] += t1 - t0; d.prof[(obs * 7 + ph) * 2 + 1] += t2 - t1; } t0 = t2; ph++; }
  #define PSTAMP_NOSYNC { t1 = clock64(); if (obs >= 0) { d.prof[(obs * 7 + ph) * 2] += t1 - t0; } t0 = clock64(); ph++; }
#else
  #define PSTAMP g.sync();
  #define PSTAMP_NOSYNC
#endif
  while (true) {
#ifdef PROF
    ph = 0;
#endif
    /* ---- stage G ---- */
    const uint32_t n = ld32(&c.n);
    for (uint32_t s = gw; s < n; s += nw) {
      if (wl < P) g_st1(d, s, wl);
      __syncwarp();
      if (wl < P) g_st2(d, sm, s, wl);
      __syncwarp();
      if (wl < P) g_st3(d, s, wl);
      if (wl == 0) g_reduce(d, s);
      __syncwarp();
    }
    PSTAMP
    /* ---- stage P: plan ---- */
    if (tid == 0) pl.limit = n;
    __syncthreads();
    if (ld32(&c.nstale) && tid < n) { uint32_t x = slot_conflict(d, tid); if (x != INF32) atomicMin(&pl.limit, x); }
    __syncthreads();
    { uint32_t lim = pl.limit; uint32_t v = (tid < lim && !d.s_hperf[tid]) ? 1u : 0u; scan[tid] = v; __syncthreads();
      for (uint32_t o = 1; o < 256; o <<= 1) { uint32_t a = tid >= o ? scan[tid - o] : 0; __syncthreads(); scan[tid] += a; __syncthreads(); }
      uint32_t ex = scan[tid] - v;
      if (tid < lim) pl.offs[tid] = c.sbase + (uint64_t)ex * d.probes;
      if (v) pl.np[ex] = tid;
      if (tid == 255) { pl.nnp = scan[255]; pl.nwork = scan[255] * (uint32_t)d.probes; }
      __syncthreads(); }
    p_probe(d, sm, pl, lane, nl);
    __syncthreads();
    if (tid == 0) { __threadfence(); uint32_t old = atomicAdd(&c.blkdone, 1u); is_last = (old == gridDim.x - 1); }
    __syncthreads();
    if (is_last) {
      __threadfence();
      const uint32_t end = plan_end(d, pl);
      c_part1(d, pl, end, tid);
      __syncthreads(); __threadfence();
      for (uint32_t it = tid; it < 256u * P; it += blockDim.x) c_part2(d, end, it);
      __syncthreads(); __threadfence();
      if (tid == 0) c_advance(d, pl, end);
    }
    PSTAMP
#ifdef PROF
    if (obs >= 0) d.prof[28 + obs]++;   /* round counter: the per-round division in the report used 0 */
#endif
    if (*(volatile uint32_t *)&c.status != ST_RUN) break;
  }
}
#endif

/* ---------------- host driver ---------------- */
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static int read_exact(const char *path, uint8_t *dst, size_t n)
{
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); return 0; }
  size_t got = fread(dst, 1, n, f);
  int ok = (got == n && fgetc(f) == EOF);
  fclose(f);
  if (!ok) fprintf(stderr, "bad size %s (%zu/%zu)\n", path, got, n);
  return ok;
}

template <class T> static T *dalloc(size_t n, bool zero = true)
{
#ifdef USE_CUDA
  T *p; CK(cudaMalloc(&p, sizeof(T) * n)); if (zero) CK(cudaMemset(p, 0, sizeof(T) * n)); return p;
#else
  return (T *)(zero ? calloc(n, sizeof(T)) : malloc(sizeof(T) * n));
#endif
}
template <class T> static T *dup(const T *h, size_t n)
{
  T *p = dalloc<T>(n, false);
#ifdef USE_CUDA
  CK(cudaMemcpy(p, h, sizeof(T) * n, cudaMemcpyHostToDevice));
#else
  memcpy(p, h, sizeof(T) * n);
#endif
  return p;
}
template <class T> static void d2h(T *h, const T *d, size_t n)
{
#ifdef USE_CUDA
  CK(cudaMemcpy(h, d, sizeof(T) * n, cudaMemcpyDeviceToHost));
#else
  memcpy(h, d, sizeof(T) * n);
#endif
}

int main(int argc, char **argv)
{
  if (argc != 9) { fprintf(stderr, "usage: %s w h rgb.raw target.raw corpus.raw out.rgb patch probes\n", argv[0]); return 2; }
  int W = atoi(argv[1]), H = atoi(argv[2]), patch = atoi(argv[7]), probes = atoi(argv[8]);
  size_t pixels = (size_t)W * H;
  uint8_t *rgb = (uint8_t *)malloc(pixels * 3), *tm = (uint8_t *)malloc(pixels), *cm = (uint8_t *)malloc(pixels);
  if (!read_exact(argv[3], rgb, pixels * 3) || !read_exact(argv[4], tm, pixels) || !read_exact(argv[5], cm, pixels)) return 2;
  if (patch > 32) { fprintf(stderr, "engine2: patch > 32 not supported (use gpu/engine)\n"); return 2; }
  int maxs = getenv("ENGINE_MAXSLOTS") ? atoi(getenv("ENGINE_MAXSLOTS")) : 256;
  if (maxs > 256) maxs = 256;
  uint64_t ring = getenv("ENGINE_CHUNK") ? strtoull(getenv("ENGINE_CHUNK"), 0, 10) : (32ull << 20);   /* ring entries (4 B each) */
  if (ring < 2ull * maxs * probes) ring = 2ull * maxs * probes;
#ifndef USE_CUDA
  uint32_t nlanes = getenv("ENGINE_LANES") ? (uint32_t)atoi(getenv("ENGINE_LANES")) : 64;
#endif

  double t_init = 0;
#ifdef USE_CUDA
  { double a = now(); CK(cudaFree(0)); t_init = now() - a; }   /* context creation, counted in seconds */
#endif
  double T0 = now();
  PrepOut o;
  int err = prep_run(W, H, rgb, tm, cm, patch, probes, maxs, &o);
  if (err) { fprintf(stderr, "prep error %d\n", err); return 1; }
  double T1 = now();   /* prep_run includes target/corpus setup, offsets sort, ordering, plan */

  /* ---- device state ---- */
  { uint64_t ub = 0; for (int i = 0; i < o.npass; i++) ub += (uint64_t)o.passN[i] * probes; ub += (uint64_t)maxs * probes;
    if (ring > ub) ring = ub;                           /* never generate more than any run could draw */
    if (ring < 2ull * maxs * probes) ring = 2ull * maxs * probes;
    uint64_t r2 = 1; while (r2 < ring) r2 <<= 1; ring = r2; }
  double tU0 = now();
  Dev d; memset(&d, 0, sizeof d);
  d.W = W; d.H = H; d.N = o.N; d.ncorp = o.ncorp; d.P = patch; d.probes = probes; d.npass = o.npass; d.maxs = maxs; d.smask = ring - 1;
  for (int i = 0; i < 6; i++) d.passN[i] = o.passN[i];
  d.cpix = dup(o.cpix, pixels); d.timg = dup(o.timg, pixels);
  { int32_t *s0 = (int32_t *)malloc(4 * pixels); memset(s0, 0xff, 4 * pixels); d.src = dup(s0, pixels); free(s0);
    uint32_t *r0 = (uint32_t *)malloc(4 * pixels); memset(r0, 0xff, 4 * pixels); d.rprob = dup(r0, pixels); free(r0); }
  d.scratch = dalloc<uint32_t>(pixels);
  d.cpts = dup(o.cpts, o.ncorp); d.tpos = dup(o.tpos, o.N);
  for (int t = 0; t < 2; t++) { d.nb[t] = dup(o.nb[t], (size_t)o.N * patch); d.nc[t] = dup(o.nc[t], o.N); d.rend[t] = dup(o.rend[t], o.N); }
  d.stream = dalloc<uint32_t>(ring, false);
  size_t ns = (size_t)maxs * patch;
  d.s_pix = dalloc<uint32_t>(ns); d.s_off = dalloc<int32_t>(ns); d.s_src = dalloc<int32_t>(ns); d.s_cand = dalloc<int32_t>(ns);
  d.s_marks = dalloc<int32_t>(ns);
  d.s_tidx = dalloc<uint32_t>(maxs); d.s_cscore = dalloc<uint32_t>(ns); d.s_w = dalloc<float>(ns); d.s_stale = dalloc<uint8_t>(maxs); d.s_hbest = dalloc<uint32_t>(maxs); d.s_hpt = dalloc<int32_t>(maxs); d.s_tpos = dalloc<int32_t>(maxs);
  d.s_cnt = dalloc<uint8_t>(maxs); d.s_hperf = dalloc<uint8_t>(maxs); d.s_nm = dalloc<uint8_t>(maxs); d.s_changed = dalloc<uint8_t>(maxs);
  d.s_rpix = dalloc<uint32_t>(ns); d.s_roff = dalloc<int32_t>(ns); d.s_rnb = dalloc<uint8_t>(maxs);
  { /* ordering weights: expected metric cost of channel value v against the corpus colour histogram */
    double *hist = (double *)calloc(3 * 256, sizeof(double)); double nn = 0;
    for (size_t i = 0; i < pixels; i++) { uint32_t p = o.cpix[i]; if ((p >> 24) == 255) { hist[p & 255]++; hist[256 + ((p >> 8) & 255)]++; hist[512 + ((p >> 16) & 255)]++; nn++; } }
    float *wt = (float *)malloc(3 * 256 * sizeof(float));
    for (int ch = 0; ch < 3; ch++) for (int v = 0; v < 256; v++) { double e = 0; for (int u = 0; u < 256; u++) e += hist[ch * 256 + u] * o.metric[256 + v - u]; wt[ch * 256 + v] = (float)(e / (nn > 0 ? nn : 1)); }
    d.wtab = dup(wt, 768); free(wt); free(hist); }
  d.s_key = dalloc<uint64_t>(maxs);
  d.ctl = dalloc<Ctl>(1);
  d.prof = dalloc<unsigned long long>(32);
  uint16_t *metric_d = dup(o.metric, 512);
  Ctl hc; memset(&hc, 0, sizeof hc);
  hc.status = ST_RUN; hc.pass = 0; hc.cur = 0;
  { uint32_t e = (uint32_t)o.rend[0][0]; if (e > (uint32_t)o.passN[0]) e = (uint32_t)o.passN[0];
    hc.n = e; hc.partial = INF32; }
  hc.sbase = 0; hc.gend = 0;
#ifdef USE_CUDA
  CK(cudaMemcpy(d.ctl, &hc, sizeof hc, cudaMemcpyHostToDevice));
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  int bps = 0; const int BS = 256;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_engine, BS, 0));
  int grid = bps * prop.multiProcessorCount;
  if (!prop.cooperativeLaunch || grid == 0) { fprintf(stderr, "no cooperative launch\n"); return 4; }
  CK(cudaDeviceSynchronize());
#else
  memcpy(d.ctl, &hc, sizeof hc);
#endif
  double tU1 = now();

  /* ---- run; the random stream is a ring refilled between launches ---- */
  double t_rng = 0, t_up = 0, t_kern = 0, t_rng_init = 0;
  uint64_t gen_end = 0, rmask = ring - 1;
  int launches = 0;
  bool use_gpu_rng = false;
#ifdef USE_CUDA
  mts_stream *ms = nullptr;
  { const char *e = getenv("ENGINE_RNG"); use_gpu_rng = !(e && !strcmp(e, "host")); }
  if (use_gpu_rng) {
    double a0 = now();
    uint32_t mt[624], mti; rng_state(&o, mt, &mti);
    mts_jump *J = new mts_jump; bool ok = false;
    { const char *pth = getenv("ENGINE_JUMP_TABLE"); if (!pth) pth = JUMP_TABLE_PATH;
      FILE *jf = fopen(pth, "rb");
      if (jf) { uint64_t hdr[3]; ok = fread(hdr, 8, 3, jf) == 3 && hdr[0] == 0x4d544a554d50ull && hdr[1] == (1u << 17) && hdr[2] == 128;
        if (ok) { fread(&J->phi, sizeof(mts_poly), 1, jf); fread(&J->tL, sizeof(mts_poly), 1, jf); J->L = hdr[1]; J->g.resize(129);
                  for (int q = 0; q <= 128; q++) ok = ok && fread(&J->g[q], sizeof(mts_poly), 1, jf) == 1; }
        fclose(jf); }
      if (!ok) { fprintf(stderr, "jump table %s missing: computing it (about 2 s)\n", pth); ok = mts_jump_init(J, 1u << 17, 128); } }
    if (ok) ms = new mts_stream_ctl(mt, mti, o.ncorp, 1u << 17, 128, 4ull << 17, J, 0);
    if (!ms) { fprintf(stderr, "gpu rng unavailable, using host rng\n"); use_gpu_rng = false; }
    else if (getenv("ENGINE_RNG_CHECK")) {   /* first 4M accepted values against GLib on a copy of the generator */
      uint64_t n = 4u << 20; uint32_t *dd; CK(cudaMalloc(&dd, n * 4)); std::vector<uint32_t> hh(n), rr(n);
      mts_produce(ms, 0, n, dd); CK(cudaMemcpy(hh.data(), dd, n * 4, cudaMemcpyDeviceToHost)); rng_peek(&o, rr.data(), n);
      size_t bad = 0; for (uint64_t q = 0; q < n; q++) bad += hh[q] != rr[q];
      fprintf(stderr, "rng check: %llu draws, %zu mismatches vs GLib\n", (unsigned long long)n, bad); cudaFree(dd);
      { mts_jump *J2 = new mts_jump(*J); delete ms; ms = new mts_stream_ctl(mt, mti, o.ncorp, 1u << 17, 128, 4ull << 17, J2, 0); } }
    t_rng_init = now() - a0;
  }
#endif
  uint32_t *hring = use_gpu_rng ? nullptr : (uint32_t *)malloc(sizeof(uint32_t) * ring);
  auto fill = [&](uint64_t upto) {          /* generate stream positions [gen_end, upto) into the device ring */
    while (gen_end < upto) {
      uint64_t pos = gen_end & rmask, k1 = gen_end + (ring - pos); if (k1 > upto) k1 = upto;
#ifdef USE_CUDA
      if (use_gpu_rng) { mts_produce(ms, gen_end, k1, d.stream + pos); CK(cudaDeviceSynchronize()); }
      else
#endif
      { rng_fill(&o, hring + pos, k1 - gen_end);
#ifdef USE_CUDA
        CK(cudaMemcpy(d.stream + pos, hring + pos, (k1 - gen_end) * 4, cudaMemcpyHostToDevice));
#else
        memcpy(d.stream + pos, hring + pos, (k1 - gen_end) * 4);
#endif
      }
      gen_end = k1;
    }
  };
  Ctl hcur;
  while (true) {
    Ctl cur;
    d2h(&cur, d.ctl, 1);
    double a = now();
    fill(cur.sbase + ring);
    double b = now(); t_rng += b - a;
    cur.gend = gen_end; cur.status = ST_RUN;
#ifdef USE_CUDA
    CK(cudaMemcpy(d.ctl, &cur, sizeof cur, cudaMemcpyHostToDevice));
#else
    memcpy(d.ctl, &cur, sizeof cur);
#endif
    double c = now(); t_up += c - b;
#ifdef USE_CUDA
    { void *args[] = { &d, &metric_d };
      CK(cudaLaunchCooperativeKernel((void *)k_engine, grid, BS, args, 0, 0));
      CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
#else
    while (true) {
      const uint32_t n = d.ctl->n; const uint32_t P = (uint32_t)d.P;
      for (uint32_t sl = 0; sl < n; sl++) {
        for (uint32_t i = 0; i < P; i++) g_st1(d, sl, i);
        for (uint32_t i = 0; i < P; i++) g_st2(d, metric_d, sl, i);
        for (uint32_t i = 0; i < P; i++) g_st3(d, sl, i);
        g_reduce(d, sl);
      }
      RoundPlan pl; plan_seq(d, pl);
      for (uint32_t l = 0; l < nlanes; l++) p_probe(d, metric_d, pl, l, nlanes);
      const uint32_t end = plan_end(d, pl);
      if (getenv("ENGINE_TRACE"))
        for (uint32_t t = 0; t < end; t++) {
          uint64_t key = d.s_key[t]; uint32_t idx = (uint32_t)key;
          int32_t win = idx ? d.cpts[d.stream[(pl.offs[t] + idx - 1) & d.smask]] : d.s_hpt[t]; int32_t tp = d.s_tpos[t];
          fprintf(stderr, "T %u %u %d %d %d %d %u %u\n", d.ctl->pass, d.s_tidx[t], ux(tp), uy(tp), ux(win), uy(win), (uint32_t)(key >> 32),
                  d.s_hperf[t] ? 0u : ((((uint32_t)(key >> 32)) == 0 && idx > 0) ? idx : (uint32_t)d.probes));
        }
      for (uint32_t t = 0; t < 256; t++) c_part1(d, pl, end, t);
      for (uint32_t it = 0; it < 256u * P; it++) c_part2(d, end, it);
      c_advance(d, pl, end);
      if (d.ctl->status != ST_RUN) break;
    }
#endif
    launches++;
    t_kern += now() - c;
    d2h(&cur, d.ctl, 1);
    if (cur.status == ST_DONE) { hc = cur; break; }
  }
#ifdef PROF
  { unsigned long long hp[32]; d2h(hp, d.prof, 32);
    int clk = 0; CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));   /* kHz */
    const char *nm[2] = {"G:gather+heur", "P:plan+probe+commit"};
    for (int ob = 0; ob < 2; ob++) {
      fprintf(stderr, "PROF observer=%s rounds=%llu clock=%d kHz  (per round: work_us / sync_wait_us)\n", ob ? "last_block" : "block0", hp[28 + ob], clk);
      double tw = 0, ts = 0;
      for (int p = 0; p < 2; p++) { double r = hp[28 + ob] ? (double)hp[28 + ob] : 1;
        double w = hp[(ob * 7 + p) * 2] / r * 1000.0 / clk, y = hp[(ob * 7 + p) * 2 + 1] / r * 1000.0 / clk; tw += w; ts += y;
        fprintf(stderr, "PROF   %-8s work=%8.2f us  wait=%8.2f us\n", nm[p], w, y); }
      fprintf(stderr, "PROF   total/round work=%.2f us wait=%.2f us\n", tw, ts);
    } }
#endif
  double tD0 = now();
  uint32_t *ot = (uint32_t *)malloc(4 * pixels);
  d2h(ot, d.timg, pixels);
  double tD1 = now();
  double seconds = t_init + (T1 - T0) + (tU1 - tU0) + t_rng + t_rng_init + t_up + t_kern + (tD1 - tD0);

  FILE *f = fopen(argv[6], "wb");
  if (!f) { perror(argv[6]); return 2; }
  uint8_t *row = (uint8_t *)malloc((size_t)W * 3);
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) { uint32_t v = ot[(size_t)y * W + x]; row[x * 3] = v & 255; row[x * 3 + 1] = (v >> 8) & 255; row[x * 3 + 2] = (v >> 16) & 255; }
    fwrite(row, 1, (size_t)W * 3, f);
  }
  fclose(f);
  size_t tcount = 0, ccount = 0;
  for (size_t i = 0; i < pixels; i++) { tcount += tm[i] == 255; ccount += cm[i] == 255; }
#ifdef USE_CUDA
  const char *mode = "cuda";
#else
  const char *mode = "emu";
#endif
  printf("error=0 cancelled=0 dims=%dx%d targets=%zu corpus=%zu patch=%d probes=%d seconds=%.6f mode=%s\n",
         W, H, tcount, ccount, patch, probes, seconds, mode);
  fprintf(stderr,
    "stages: cuda_init=%.3f prep_total=%.3f (offsets_sort=%.3f order=%.3f plan=%.3f other=%.3f) device_setup=%.3f rng=%.3f upload=%.3f kernel=%.3f download=%.3f\n",
    t_init, T1 - T0, o.t_offsets, o.t_order, o.t_plan, (T1 - T0) - o.t_offsets - o.t_order - o.t_plan, tU1 - tU0, t_rng + t_rng_init, t_up, t_kern, tD1 - tD0);
  fprintf(stderr,
    "rounds=%llu (host plan: pass1 %d, later %d) committed=%llu heur_perfect=%llu trunc_stale=%llu trunc_partial=%llu draws=%llu launches=%d passes_run=%u\n",
    (unsigned long long)hc.rounds, o.rounds[0], o.rounds[1], (unsigned long long)hc.committed, (unsigned long long)hc.heurPerfect,
    (unsigned long long)hc.truncStale, (unsigned long long)hc.truncPartial, (unsigned long long)hc.draws, launches, hc.pass + 1);
  return 0;
}

/* NOTES
 - Exactness arguments: (1) rounds contain no target that reads a neighbour position belonging to an earlier target of
   the same round (host plan, sequential hasValue simulation), so the gather at round start equals the sequential
   state.  (2) recentProberMap: only entries equal to the reading target's own index matter; if such a stale entry
   could be overwritten by an earlier target of the round (candidate lists share the corpus point), the round is cut
   before that target.  Marks commit with last-writer-wins via atomicMax of (target index+1) in a scratch map.
   (3) a random probe that scores 0 before the last draw shortens that target's draw count: all later slots used wrong
   stream offsets, so the round is cut after that target.  (4) winner = min (score, order) with heuristic probes
   ordered first (key index 0); early-out compares full 64-bit keys so an earlier-index tie is never pruned.
*/
