/* Exact resynthesizer engine v7: sliding speculative window.  One source, two builds:
     -DEMU      : CPU emulation, every phase is a __host__ __device__ function run by loops over lanes
     -DUSE_CUDA : phases run either inside one cooperative kernel (grid.sync) or as ordinary queued launches
   Semantics: byte-identical to the stock single-threaded engine.  NOTES at the end of the file.

   Per round, window = targets [P, min(E, P+W)).  Every evaluated target stores the inputs of its evaluation (neighbour
   sources, R-map skip decisions, random stream offset).  A target commits only when all three equal the true ones, in index
   order (maximal consistent prefix).  Phases (each ends in a grid-wide barrier or a kernel boundary):
     A  scatter first-marker table fmW of the evaluated window targets (+ old=sv at a new pass)   | B scan offsets (block 0)
     C  consistency flags, firstbad = first target that cannot commit
     D  commit [P, firstbad): marks (atomicMax scratch), betters, draw counts
     E  apply marks to the R-map, select the evaluation set (redo + unevaluated-and-ready targets)
     F  heuristic phase of the set (warp per target)
     G  scan offsets with the new heuristic results (block 0) | build random-probe lists and neighbour copies
     H  random probes, one probe per lane (K1), packed 64-bit atomicMin keys
     I  finalize results, clear fmW   |  Z advance (one thread)
*/
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include "prep.h"
#include "score/common.h"   /* TInfo, probe_range: the standalone scoring kernel K1 */
#ifdef USE_CUDA
#include "rng/mtstream.cuh"   /* with sparse start windows */
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "score/kernels.cuh"
namespace cg = cooperative_groups;
#define HD __host__ __device__
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(3); } } while (0)
#ifdef __CUDA_ARCH__
#define BSYNC() __syncthreads()
#else
#define BSYNC()
#endif
#define SYNCW() __syncwarp()
#else
#define HD
#define BSYNC()
#define SYNCW()
#endif

/* PROBE_ORDER=1: neighbours of the random probes sorted most-discriminating first (sum is order independent, exact).
   H_ALLPAIRS=1 : heuristic phase scores all (candidate, neighbour) pairs in parallel (atomicAdd into the candidate's sum). */
#ifndef PROBE_ORDER
#define PROBE_ORDER 1
#endif
#ifndef H_ALLPAIRS
#define H_ALLPAIRS 1
#endif
#ifndef BS
#define BS 128
#endif
#define INF32 0xFFFFFFFFu
#define OUT_OF_CORPUS_COST (65535u * 3u)   /* MAX_WEIGHT * img_match_bpp, map weight 0 */

enum { ST_RUN = 0, ST_NEED_CHUNK = 1, ST_DONE = 2, ST_BROKEN = 3 };

struct Ctl {
  uint32_t status, pass, P, E, P2, firstbad, nset, nr, ntouched, betters, cpold, npred, blkdone, pad1;
  uint64_t oP, oP2, gend;
  uint64_t rounds, committed, firstEv, redoH, redoR, perfectEv, draws;
#ifdef TEST_BASE   /* test only: first round whose base offset differs from the number of committed draws */
  uint64_t bad[10];
#endif
#if defined(TEST_COUNT_STALE) || defined(TEST_CHECK_HEUR) || defined(TEST_CHECK_LATE)
  uint64_t stale[4];   /* test only: [0],[1] offB/offG scan loads differing from an uncached re-read; [2] heuristic scores differing from a recomputation, [3] of those, right when re-read uncached */
#endif
};

struct Dev {
  int W, H, N, ncorp, P, probes, npass, Wn;
  int passN[6];
  uint64_t smask;                     /* random stream ring: smask+1 entries indexed by absolute position & smask */
  uint32_t wm;                        /* Wn - 1 */
  const uint32_t *cpix, *timg;
  const int32_t *cpts, *tpos;
  const int32_t *nb[2], *nj[2]; const uint8_t *nc[2];
  const uint16_t *metric; const float *wtab; uint32_t *stream;
  /* per target */
  int32_t *sv, *old; uint16_t *lastDraws;
  /* maps (W*H) */
  uint64_t *rprob; uint32_t *fmW, *touched;   /* rprob: (round stamp << 32) | (last marker index + 1); atomicMax = last writer wins */
  /* window ring, per slot r = k & wm; arrays with stride P are indexed r*P+e */
  int32_t *srcp, *soff, *cand, *marks, *roff; uint32_t *pix, *rpix, *cscore; uint8_t *cskip;
  uint32_t *hbest, *rdraws, *kindf, *fsc; int32_t *hpt, *fwin;
  uint8_t *perf, *nm, *estop, *evald, *rd, *rnb, *kindb, *pdeps, *pperf;
  uint64_t *skip, *skey; int64_t *offused;
  uint32_t *gscr;                     /* scan scratch [Wn] */
  uint64_t *offB, *offG;              /* [Wn+1] offsets relative to the window start */
  uint32_t *setlist, *rlist, *predlist;
  /* probe-kernel probe path (queued driver): per set target a TInfo, 500 probe indices, one result key */
  int kb; TInfo *tinfo; uint32_t *idxb, *outk, *rpos; const uint16_t *metric256;   /* idxb[q*NPR+j]: probe POINT (x | y<<16) of probe j of set target q */
  int crect, cx0, cy0, cbw, cbh, ctw; uint64_t cmagic; const uint32_t *ctile; int ksel, sord, worder;   /* corpus bbox / rectangle arithmetic / tiled copy for K1; ksel: 0 k1_dyn(old) 1 k1_pp 2 k1_big; sord: sector-aware neighbour order */
  Ctl *ctl;
#ifdef TEST_LOG   /* test only: 4 words per commit (offset, heuristic score, final score, source), compared between runs afterwards */
  uint32_t *clog; uint64_t lbase[6];
#endif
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
HD static inline void a_max64(uint64_t *p, uint64_t v)
{
#ifdef __CUDA_ARCH__
  atomicMax((unsigned long long *)p, (unsigned long long)v);
#else
  if (v > *p) *p = v;
#endif
}
HD static inline uint32_t a_min32r(uint32_t *p, uint32_t v)
{
#ifdef __CUDA_ARCH__
  return atomicMin(p, v);
#else
  uint32_t o = *p; if (v < o) *p = v; return o;
#endif
}
HD static inline void a_or32(uint32_t *p, uint32_t v)
{
#ifdef __CUDA_ARCH__
  atomicOr(p, v);
#else
  *p |= v;
#endif
}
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

/* ---------------- scoring ---------------- */
/* cost of neighbour i of slot r against the corpus point (px,py): out of corpus -> max, self neighbour (i==0) no colour cost */
HD static inline uint32_t pcost(const Dev &d, uint32_t r, uint32_t i, int px, int py)
{
  const size_t q = (size_t)r * d.P + i;
  int32_t o = d.soff[q];
  int nx = px + (int16_t)(o & 0xffff), ny = py + (int16_t)((uint32_t)o >> 16);
  if (nx < 0 || ny < 0 || nx >= d.W || ny >= d.H) return OUT_OF_CORPUS_COST;
  uint32_t c = d.cpix[(size_t)ny * d.W + nx];
  if ((c >> 24) != 255) return OUT_OF_CORPUS_COST;
  if (i == 0) return 0;
  uint32_t t = d.pix[q];
  return (uint32_t)d.metric[256 + (int)(t & 255) - (int)(c & 255)] + d.metric[256 + (int)((t >> 8) & 255) - (int)((c >> 8) & 255)]
       + d.metric[256 + (int)((t >> 16) & 255) - (int)((c >> 16) & 255)];
}
/* heuristic candidate score, full (no bound) */
HD static inline uint32_t hscore(const Dev &d, uint32_t r, uint32_t cnt, int px, int py)
{
  uint32_t sum = 0;
  #pragma unroll 4
  for (uint32_t i = 0; i < cnt; i++) sum += pcost(d, r, i, px, py);
  return sum;
}
/* random-probe cost of reduced neighbour k (self dropped, optionally reordered) */
HD static inline uint32_t rcost(const Dev &d, uint32_t r, uint32_t k, int px, int py)
{
  const size_t q = (size_t)r * d.P + k;
  int32_t o = d.roff[q];
  int nx = px + (int16_t)(o & 0xffff), ny = py + (int16_t)((uint32_t)o >> 16);
  if (nx < 0 || ny < 0 || nx >= d.W || ny >= d.H) return OUT_OF_CORPUS_COST;
  uint32_t c = d.cpix[(size_t)ny * d.W + nx];
  if ((c >> 24) != 255) return OUT_OF_CORPUS_COST;
  uint32_t t = d.rpix[q];
  return (uint32_t)d.metric[256 + (int)(t & 255) - (int)(c & 255)] + d.metric[256 + (int)((t >> 8) & 255) - (int)((c >> 8) & 255)]
       + d.metric[256 + (int)((t >> 16) & 255) - (int)((c >> 16) & 255)];
}
HD static inline bool evalr(const Dev &d, uint32_t r, int px, int py, uint64_t thr, uint32_t *out)
{
  const uint32_t nb = d.rnb[r];
  uint32_t sum = 0;
  if (nb == 0) { if (thr == 0) return false; *out = 0; return true; }
  for (uint32_t k = 0; k < nb; k++) {
    sum += rcost(d, r, k, px, py);
    if ((uint64_t)sum >= thr) return false;
  }
  *out = sum;
  return true;
}
/* corpus point (packed) that source s of a neighbour with offset off proposes, or -1 if clipped / masked */
HD static inline int32_t cand_of(const Dev &d, int32_t s, int32_t off)
{
  if (s < 0) return -1;
  int cx = ux(s) - (int16_t)(off & 0xffff), cy = uy(s) - (int16_t)((uint32_t)off >> 16);
  if (cx < 0 || cy < 0 || cx >= d.W || cy >= d.H) return -1;
  if ((d.cpix[(size_t)cy * d.W + cx] >> 24) != 255) return -1;
  return pk(cx, cy);
}
HD static inline uint32_t wend_of(const Dev &d, uint32_t P, uint32_t E) { uint32_t e = P + (uint32_t)d.Wn; return e < E ? e : E; }
/* draws_of also runs in the last block of kernel F, right after other blocks wrote the values: uncached loads keep the guesses fresh.
   A stale value would only cost a redo, never change the output. */
#ifdef TEST_PLAIN_LOADS   /* test only: restore the cached loads */
#define VQ const
#else
#define VQ volatile const
#endif
HD static inline uint32_t draws_of(const Dev &d, uint32_t k)   /* actual draws if evaluated and random phase done, else prediction */
{
  const uint32_t r = k & d.wm;
  if (*(VQ uint8_t *)&d.evald[r]) {
    if (*(VQ uint8_t *)&d.perf[r]) return 0;
#ifdef OLDDRAWS
    if (d.rd[r]) return d.rdraws[r]; return d.lastDraws[k]; }
#else
    return *(VQ uint8_t *)&d.rd[r] ? *(VQ uint32_t *)&d.rdraws[r] : (uint32_t)d.probes; }
#endif
  if (*(VQ uint8_t *)&d.pdeps[r] != 255) return *(VQ uint8_t *)&d.pperf[r] ? 0u : (uint32_t)d.probes;     /* stale-heuristic prediction */
  return d.lastDraws[k];
}

#ifdef NOPRED
#define NOPRED_OFF 0
#else
#define NOPRED_OFF 1
#endif
/* ---------------- phases ---------------- */
/* A: new pass: old = sv.  Scatter the first-marker table of the evaluated window targets (atomicMin of the target index). */
HD static void ph_A(const Dev &d, uint32_t gt, uint32_t nt)
{
  Ctl &c = *d.ctl; const uint32_t P0 = c.P, wend = wend_of(d, P0, c.E), Pp = d.P;
  if (c.cpold) for (uint32_t i = gt; i < (uint32_t)d.N; i += nt) d.old[i] = d.sv[i];
  const uint32_t n = wend - P0;
  for (uint32_t it = gt; it < n * Pp; it += nt) {
    uint32_t q = it / Pp, m = it % Pp, k = P0 + q, r = k & d.wm;
    if (!d.evald[r] || m >= d.nm[r]) continue;
    int32_t cc = d.marks[(size_t)r * Pp + m]; uint32_t ci = (uint32_t)uy(cc) * d.W + ux(cc);
    if (a_min32r(&d.fmW[ci], k) == INF32) d.touched[a_add32(&c.ntouched, 1)] = ci;
  }
}

#ifdef TEST_BAD_GUESS
HD static inline uint32_t guess_of(const Dev &d, uint32_t k, int which, uint32_t salt)
{
  uint32_t v = draws_of(d, k); if (which == 0) return v;
  uint32_t h = (k * 2654435761u) ^ (d.ctl->rounds * 40503u) ^ (TEST_BAD_GUESS == 2 ? salt * 977u : 0u); h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
  return (h & 63) == 0 ? (v ? 0u : (uint32_t)d.probes) : v;
}
#else
#define guess_of(d, k, which, salt) SCAN_LOAD(d, k, which)
#endif
#ifdef TEST_COUNT_STALE   /* test only: draws_of has plain loads (needs TEST_PLAIN_LOADS); compare with uncached ones.  TEST_COUNT_STALE = bit mask of the scans that keep the plain value */
HD static inline uint32_t draws_vol(const Dev &d, uint32_t k)
{
  const uint32_t r = k & d.wm; typedef volatile const uint8_t V8; typedef volatile const uint32_t V32;
  if (*(V8 *)&d.evald[r]) { if (*(V8 *)&d.perf[r]) return 0; return *(V8 *)&d.rd[r] ? *(V32 *)&d.rdraws[r] : (uint32_t)d.probes; }
  if (*(V8 *)&d.pdeps[r] != 255) return *(V8 *)&d.pperf[r] ? 0u : (uint32_t)d.probes;
  return d.lastDraws[k];
}
HD static inline uint32_t scan_load(const Dev &d, uint32_t k, int which)
{
  uint32_t a = draws_of(d, k), b = draws_vol(d, k); if (a != b) a_add64(&d.ctl->stale[which], 1);
  return ((TEST_COUNT_STALE >> which) & 1) ? a : b;
}
#define SCAN_LOAD(d, k, which) scan_load(d, k, which)
#else
#define SCAN_LOAD(d, k, which) draws_of(d, k)
#endif
/* B/G: exclusive prefix of draws over the window (one block; chunked per thread).  which=0: window [P,wend) from oP, offsets
   used by the consistency check.  which=1: window after the commit, from oP2 (computes P2/oP2). */
#define SCAN_CACHE 64
HD static void ph_scan(const Dev &d, int which, uint32_t tid, uint32_t nt, uint64_t *sh)
{
  Ctl &c = *d.ctl; const uint32_t P0 = c.P, wend = wend_of(d, P0, c.E);
  uint32_t Ps; uint64_t o0; uint64_t *out;
  if (which == 0) { Ps = P0; o0 = c.oP; out = d.offB; }
  else {
    uint32_t fb = ld32(&c.firstbad); if (fb > wend) fb = wend;
    Ps = fb; o0 = d.offB[fb - P0];
    if (tid == 0) { c.P2 = Ps; c.oP2 = o0; }
    out = d.offG;
  }
  const uint32_t we = wend_of(d, Ps, c.E), n = we - Ps;
  const uint32_t cs = (n + nt - 1) / nt, s0 = tid * cs < n ? tid * cs : n, s1 = s0 + cs < n ? s0 + cs : n;
#if defined(__CUDA_ARCH__) && !defined(TEST_BAD_GUESS) && !defined(TEST_COUNT_STALE) && !defined(OLD_SCAN)
  /* load phase with all slots strided over the block (coalesced, independent loads in flight), then the prefix over the chunks */
  { uint32_t *gs = d.gscr; const uint32_t pr = (uint32_t)d.probes;
    for (uint32_t q0 = tid; q0 < n; q0 += 8 * nt) {   /* 8 slots per thread per batch: all loads issued before any use */
      uint32_t ev[8], pf[8], rdv[8], rdr[8], pd[8], pp[8], ld[8];
      #pragma unroll
      for (int u = 0; u < 8; u++) { const uint32_t q = q0 + u * nt; const bool in = q < n; const uint32_t k = Ps + (in ? q : 0), r = k & d.wm;
        ev[u] = *(VQ uint8_t *)&d.evald[r]; pf[u] = *(VQ uint8_t *)&d.perf[r]; rdv[u] = *(VQ uint8_t *)&d.rd[r]; rdr[u] = *(VQ uint32_t *)&d.rdraws[r];
        pd[u] = *(VQ uint8_t *)&d.pdeps[r]; pp[u] = *(VQ uint8_t *)&d.pperf[r]; ld[u] = d.lastDraws[k]; }
      #pragma unroll
      for (int u = 0; u < 8; u++) { const uint32_t q = q0 + u * nt; if (q < n) gs[q] = ev[u] ? (pf[u] ? 0u : (rdv[u] ? rdr[u] : pr)) : (pd[u] != 255 ? (pp[u] ? 0u : pr) : ld[u]); }
    }
    BSYNC();
    uint32_t gv[SCAN_CACHE]; uint64_t sum = 0;   /* chunk in registers: one batch of independent loads */
    if (s1 - s0 <= SCAN_CACHE) {
      #pragma unroll
      for (uint32_t i = 0; i < SCAN_CACHE; i++) { gv[i] = (s0 + i < s1) ? __ldcg(&gs[s0 + i]) : 0u; sum += gv[i]; }
    } else { for (uint32_t q = s0; q < s1; q++) sum += __ldcg(&gs[q]); }
    sh[tid] = sum; BSYNC();
    for (uint32_t o = 1; o < nt; o <<= 1) { uint64_t a = tid >= o ? sh[tid - o] : 0; BSYNC(); sh[tid] += a; BSYNC(); }
    uint64_t run = o0 + (tid ? sh[tid - 1] : 0);
    if (s1 - s0 <= SCAN_CACHE) {
      #pragma unroll
      for (uint32_t i = 0; i < SCAN_CACHE; i++) if (s0 + i < s1) { out[s0 + i] = run; run += gv[i]; }
    } else for (uint32_t q = s0; q < s1; q++) { out[q] = run; run += __ldcg(&gs[q]); }
    if (tid == nt - 1) out[n] = o0 + sh[tid];
  }
#else
  uint64_t sum = 0; uint32_t gv[SCAN_CACHE];   /* each guess is loaded once (5 uncached loads per target) */
  const bool cached = (s1 - s0) <= SCAN_CACHE;
  if (cached) for (uint32_t q = s0; q < s1; q++) { gv[q - s0] = guess_of(d, Ps + q, which, 1); sum += gv[q - s0]; }
  else for (uint32_t q = s0; q < s1; q++) sum += guess_of(d, Ps + q, which, 1);
  sh[tid] = sum; BSYNC();
  for (uint32_t o = 1; o < nt; o <<= 1) { uint64_t a = tid >= o ? sh[tid - o] : 0; BSYNC(); sh[tid] += a; BSYNC(); }
  uint64_t run = o0 + (tid ? sh[tid - 1] : 0);
  for (uint32_t q = s0; q < s1; q++) { out[q] = run; run += cached ? gv[q - s0] : guess_of(d, Ps + q, which, 2); }
  if (tid == nt - 1) out[n] = o0 + sh[tid];
#endif
}

/* C: validity of every evaluated window target: stored neighbour sources, R-map skip decisions and stream offset must equal
   the true ones.  kindf bits: 1 sources changed, 2 skip decision changed, 4 offset changed.  firstbad = first target that
   cannot commit (not evaluated or inconsistent).  Warp per target, lane-strided over neighbours. */
HD static void ph_C(const Dev &d, uint32_t lane, uint32_t gw, uint32_t nw)
{
  Ctl &c = *d.ctl; const uint32_t P0 = c.P, wend = wend_of(d, P0, c.E), Pp = d.P, W = d.W; const int type = c.pass ? 1 : 0;
  for (uint32_t q = gw; q < wend - P0; q += nw) {
    const uint32_t k = P0 + q, r = k & d.wm;
#ifdef __CUDA_ARCH__
    if (Pp <= 32) {   /* one neighbour per lane, two dependent rounds of loads instead of a chain; duplicate candidates by shuffles */
      const size_t b = (size_t)r * Pp; const bool ev = d.evald[r]; const uint32_t cnt = d.nc[type][k];
      int32_t j = -1, cp = -1, sp = 0;
      if (lane < Pp) { j = d.nj[type][(size_t)k * Pp + lane]; cp = d.cand[b + lane]; sp = d.srcp[b + lane]; }
      const uint32_t es = d.estop[r], pf = d.perf[r]; const uint64_t skw = d.skip[r]; const int64_t ou = d.offused[r]; const uint64_t ob = d.offB[q];
      const bool act = lane < cnt;
      int32_t cur = 0; uint64_t rp = 0; uint32_t fm = 0;
      if (act) { cur = j < 0 ? -1 : ((uint32_t)j < k ? d.sv[j] : d.old[j]); }
      if (act && cp >= 0) { size_t ci = (size_t)uy(cp) * W + ux(cp); rp = d.rprob[ci]; if ((uint32_t)rp == k + 1) fm = d.fmW[ci]; }   /* fmW only matters when the stale entry names this target */
      if (!ev) { if (lane == 0 && k < ld32(&c.firstbad)) a_min32(&c.firstbad, k); continue; }
      uint32_t bits = (act && cur != sp) ? 1u : 0u;
      if (!__any_sync(0xffffffffu, bits & 1)) {
        bool dup = false;
        for (uint32_t e2 = 0; e2 < cnt; e2++) { int32_t c2 = __shfl_sync(0xffffffffu, cp, e2); if (e2 < lane && c2 == cp) dup = true; }
        if (act && lane <= es && cp >= 0 && !dup) {
          const bool ext = (uint32_t)rp == k + 1 && fm >= k;
          if (ext != (bool)((skw >> lane) & 1)) bits |= 2; } }
      if (lane == 0 && !pf && ou != (int64_t)ob) bits |= 4;
      bits = __reduce_or_sync(0xffffffffu, bits);   /* sm_80+ */
      if (lane == 0 && bits) { a_or32(&d.kindf[r], bits); if (k < ld32(&c.firstbad)) a_min32(&c.firstbad, k); }
      continue;
    }
#endif
    if (!d.evald[r]) { if (lane == 0 && k < ld32(&c.firstbad)) a_min32(&c.firstbad, k); continue; }
    const uint32_t cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp; uint32_t bits = 0;
    for (uint32_t e = lane; e < cnt; e += 32) {
      int32_t j = d.nj[type][(size_t)k * Pp + e];
      int32_t cur = j < 0 ? -1 : ((uint32_t)j < k ? d.sv[j] : d.old[j]);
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
    if (bits) { a_or32(&d.kindf[r], bits); if (k < ld32(&c.firstbad)) a_min32(&c.firstbad, k); }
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
#ifdef TEST_LOG
      { uint32_t *l = d.clog + 4 * (d.lbase[c.pass] + k); l[0] = (uint32_t)d.offused[r]; l[1] = d.hbest[r]; l[2] = d.fsc[r]; l[3] = (uint32_t)d.fwin[r]; }
#endif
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
      else if (NOPRED_OFF && evd != (k >= wend ? 255u : (uint32_t)d.pdeps[r])) { d.pdeps[r] = (uint8_t)evd;
 d.predlist[a_add32(&c.npred, 1)] = k; continue; }
      else continue;
    }
    if (kd != 255) {
      d.setlist[a_add32(&c.nset, 1)] = k; d.kindb[r] = (uint8_t)kd; d.rd[r] = 0;
      if (kd == 0) a_add64(&c.firstEv, 1); else if (kd == 1) a_add64(&c.redoH, 1); else a_add64(&c.redoR, 1);
    }
  }
}

/* F: heuristic phase of one set target; lane-strided over neighbours.  Steps are separated by __syncwarp in the kernel. */
HD static void h_s1(const Dev &d, uint32_t k, uint32_t lane)
{
  const uint32_t Pp = d.P, W = d.W, r = k & d.wm; const int type = d.ctl->pass ? 1 : 0;
  const uint32_t cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp; const int32_t tp = d.tpos[k];
  for (uint32_t e = lane; e < cnt; e += 32) {
    int32_t np = d.nb[type][(size_t)k * Pp + e], j = d.nj[type][(size_t)k * Pp + e];
    int dx = ux(np) - ux(tp), dy = uy(np) - uy(tp);
    int32_t src = j < 0 ? -1 : ((uint32_t)j < k ? d.sv[j] : d.old[j]);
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
        else {
#if H_ALLPAIRS
          sc = 0;
#else
          sc = hscore(d, r, cnt, ux(cp), uy(cp));
#endif
        }
      }
    }
    d.cskip[b + e] = sk; d.cscore[b + e] = sc;
  }
}
#if H_ALLPAIRS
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
#endif
HD static void h_red(const Dev &d, uint32_t k)
{
  const uint32_t Pp = d.P, r = k & d.wm; const int type = d.ctl->pass ? 1 : 0;
  const uint32_t cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp;
  uint32_t best = INF32; int win = -1, z = -1, nm = 0; uint64_t sb = 0;
  for (uint32_t e = 0; e < cnt; e++) {
    uint32_t sc = d.cscore[b + e];
#ifdef TEST_CHECK_HEUR
    if (sc != INF32) { uint32_t t = hscore(d, r, cnt, ux(d.cand[b + e]), uy(d.cand[b + e]));
      if (t != sc) { a_add64(&d.ctl->stale[2], 1); if (*(volatile const uint32_t *)&d.cscore[b + e] == t) a_add64(&d.ctl->stale[3], 1); } }
#endif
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
#ifndef PRED_OFF
#define PRED_WILD 1
#endif
#if PRED_WILD   /* pass 0, a neighbour with no source yet (not evaluated) is unknown: treat it as matching */
  if (!z && !d.ctl->pass) for (uint32_t e = 0; e < cnt && !z; e++) if (d.cscore[b + e] != INF32) {
    int32_t cp = d.cand[b + e]; uint32_t ks = 0;
    for (uint32_t i = 0; i < cnt; i++) { if (d.nj[0][(size_t)k * d.P + i] >= 0 && d.srcp[b + i] < 0) continue; ks += pcost(d, r, i, ux(cp), uy(cp)); }
    if (ks == 0) z = 1; }
#endif
  d.pperf[r] = z;
}
#ifdef USE_CUDA
/* ---- fused F, one warp per target, everything in shared memory ---- */
#ifndef F_BPS
#define F_BPS 0
#endif
#ifndef F_LB
#define F_LB 1
#endif
#ifndef F_GM
#define F_GM 1   /* grid multiplier of the F kernel */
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
  return (c >> 24) != 255 ? OUT_OF_CORPUS_COST
    : (uint32_t)d.metric[256 + (int)(p & 255) - (int)(c & 255)] + d.metric[256 + (int)((p >> 8) & 255) - (int)((c >> 8) & 255)]
    + d.metric[256 + (int)((p >> 16) & 255) - (int)((c >> 16) & 255)];
}
__device__ static void f_target(const Dev &d, uint32_t k, uint32_t lane, bool pred, FSh &S, uint32_t cnt, int32_t tp, int32_t np0, int32_t nj0)
{
  const uint32_t Pp = d.P, W = d.W, H = d.H, r = k & d.wm; const int type = d.ctl->pass ? 1 : 0;
  const size_t b = (size_t)r * Pp;   /* first-level loads (nc, tpos, this lane's neighbour) were issued by the caller together with the kind test */
  /* s1: neighbour data to shared; global copies only for evaluated targets (read by C, G) */
  for (uint32_t e = lane; e < cnt; e += 32) {
    int32_t np, j;
    if (e == lane) { np = np0; j = nj0; } else { np = d.nb[type][(size_t)k * Pp + e]; j = d.nj[type][(size_t)k * Pp + e]; }
    int dx = ux(np) - ux(tp), dy = uy(np) - uy(tp);
    int32_t src = j < 0 ? -1 : ((uint32_t)j < k ? d.sv[j] : d.old[j]);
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
  SYNCW();
  /* s2: duplicates against all earlier candidates, skip map (both map loads issued before the duplicate test) */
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
  SYNCW();
  /* s2b: all (candidate, neighbour) pairs.  Bound: a candidate stops being summed once its partial sum exceeds BND, a real score of
     another candidate (the first live one, summed in full across lanes) or 0 for predictions; it stays "scored", its value is > BND,
     so best / first zero / marks are unchanged.  cnt<=16: lane = candidate, two neighbour halves; else lane = candidate. */
  const uint32_t BND = pred ? 0u : 0xFFFFFFFFu;
  SYNCW();
  const uint32_t ew = cnt <= 16 ? 16u : 32u, np2 = 32u / ew, e0 = lane & (ew - 1), part = lane / ew;
  for (uint32_t eb = 0; eb < cnt; eb += ew) {
    const uint32_t e = eb + e0; uint32_t sum = 0; const bool live = e < cnt && S.sc[e] != INF32;
    if (live) {
      const int32_t cp = S.cand[e]; const int cx = ux(cp), cy = uy(cp);
      if (np2 == 2) {   /* cnt<=16 */
        #pragma unroll
        for (int c0 = 0; c0 < 8; c0 += F_CH) {
          uint32_t cc[F_CH];
          #pragma unroll
          for (int u = 0; u < F_CH; u++) {
            const uint32_t i = 1 + part + 2 * (c0 + u); cc[u] = 0;
            if (i < cnt) { const int32_t o = S.off[i]; cc[u] = f_cfetch(d, cx + (int16_t)(o & 0xffff), cy + (int16_t)((uint32_t)o >> 16)); }
          }
          #pragma unroll
          for (int u = 0; u < F_CH; u++) { const uint32_t i = 1 + part + 2 * (c0 + u); if (i < cnt) sum += f_term(S.pix[i], cc[u], d); }
          if (sum > BND) break;
        }
      } else {
        for (uint32_t i0 = 1; i0 < cnt; i0 += F_CH) {
          uint32_t cc[F_CH];
          #pragma unroll
          for (int u = 0; u < F_CH; u++) { const uint32_t i = i0 + u; cc[u] = 0;
            if (i < cnt) { const int32_t o = S.off[i]; cc[u] = f_cfetch(d, cx + (int16_t)(o & 0xffff), cy + (int16_t)((uint32_t)o >> 16)); } }
          #pragma unroll
          for (int u = 0; u < F_CH; u++) { const uint32_t i = i0 + u; if (i < cnt) sum += f_term(S.pix[i], cc[u], d); }
          if (sum > BND) break;
        }
      }
    }
    if (np2 == 2) sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if (part == 0 && live) S.sc[e] = sum;
  }
  SYNCW();
  if (pred) {
    uint32_t any = 0;
    for (uint32_t cb = 0; cb < cnt; cb += 32) { uint32_t e = cb + lane; any |= __ballot_sync(0xffffffffu, e < cnt && S.sc[e] == 0); }
    if (lane == 0) d.pperf[r] = any != 0;
 return;
  }
  /* red */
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
#if H_ALLPAIRS
    for (uint32_t l = 0; l < 32; l++) h_s2b(d, k, l);
#endif
    h_red(d, k); enlist(d, k);
  }
  for (uint32_t q = 0; q < d.ctl->npred; q++) {
    const uint32_t k = d.predlist[q];
    for (uint32_t l = 0; l < 32; l++) h_s1(d, k, l);
    for (uint32_t l = 0; l < 32; l++) h_s2(d, k, l);
#if H_ALLPAIRS
    for (uint32_t l = 0; l < 32; l++) h_s2b(d, k, l);
#endif
    h_pred(d, k);
  }
}
#endif

HD static inline uint32_t pt_of_idx(const Dev &d, uint32_t idx)   /* corpus index -> point; rectangle corpora need no table (magic checked exhaustively at setup) */
{
  if (d.crect) { uint32_t q = (uint32_t)(((uint64_t)idx * d.cmagic) >> 40); return (uint32_t)(d.cx0 + (int)(idx - q * (uint32_t)d.cbw)) | ((uint32_t)(d.cy0 + (int)q) << 16); }
  return (uint32_t)d.cpts[idx];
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
#if PROBE_ORDER
    if (e >= 1 && e < cnt && cnt <= 16 && !d.worder) {   /* all weights of the target once per thread, in registers (unrolled), then this neighbour's rank by counting; any order is exact */
      float key[16]; uint32_t fst = 1; float wf = -1.f;
#pragma unroll
      for (uint32_t j = 1; j < 16; j++) { key[j] = -1.f; if (j < cnt) { uint32_t u = d.pix[b + j]; key[j] = d.wtab[u & 255] + d.wtab[256 + ((u >> 8) & 255)] + d.wtab[512 + ((u >> 16) & 255)]; if (key[j] > wf) { wf = key[j]; fst = j; } } }
      if (d.sord) {   /* weigh by the chance (4x2-pixel sector) of sharing a sector with the most discriminating neighbour */
        const int32_t of = d.soff[b + fst];
#pragma unroll
        for (uint32_t j = 1; j < 16; j++) if (j < cnt) { int32_t oj = d.soff[b + j];
          float dx = fabsf((float)((int16_t)(oj & 0xffff) - (int16_t)(of & 0xffff))), dy = fabsf((float)((int16_t)((uint32_t)oj >> 16) - (int16_t)((uint32_t)of >> 16)));
          key[j] *= 1.f + 2.f * fmaxf(0.f, 1.f - dx * 0.25f) * fmaxf(0.f, 1.f - dy * 0.5f); } }
#pragma unroll
      for (uint32_t j = 1; j < 16; j++) if (j == fst) key[j] = 3.0e38f;
      uint32_t rank = 0; float ke = 0.f;
#pragma unroll
      for (uint32_t j = 1; j < 16; j++) if (j == e) ke = key[j];
#pragma unroll
      for (uint32_t j = 1; j < 16; j++) if (j < cnt && j != e && (key[j] > ke || (key[j] == ke && j < e))) rank++;
      int32_t o = d.soff[b + e]; d.rpix[b + rank] = d.pix[b + e]; d.roff[b + rank] = o;
      if (d.kb) { TInfo &in = d.tinfo[q]; in.ox[rank] = (int16_t)(o & 0xffff); in.oy[rank] = (int16_t)((uint32_t)o >> 16); in.col[rank] = d.pix[b + e]; }
    }
#endif
    if (e >= 1 && e < cnt && (!PROBE_ORDER || (cnt > 16 && !d.worder) || (cnt > 16 && d.worder) )) {
      uint32_t rank = e - 1;
#if PROBE_ORDER
      rank = 0;
      if (!d.sord) {   /* most discriminating first */
        uint32_t t = d.pix[b + e]; float wi = d.wtab[t & 255] + d.wtab[256 + ((t >> 8) & 255)] + d.wtab[512 + ((t >> 16) & 255)];
        for (uint32_t j = 1; j < cnt; j++) { uint32_t u = d.pix[b + j]; float wj = d.wtab[u & 255] + d.wtab[256 + ((u >> 8) & 255)] + d.wtab[512 + ((u >> 16) & 255)];
          if (j != e && (wj > wi || (wj == wi && j < e))) rank++; }
      } else {
      /* most discriminating first; with sord also weighted by the chance (4x2-pixel sector) of sharing a sector with the most discriminating neighbour (any order is exact) */
      auto wgt = [&](uint32_t j) { uint32_t u = d.pix[b + j]; return d.wtab[u & 255] + d.wtab[256 + ((u >> 8) & 255)] + d.wtab[512 + ((u >> 16) & 255)]; };
      uint32_t fst = 1; float wf = wgt(1); for (uint32_t j = 2; j < cnt; j++) { float wj = wgt(j); if (wj > wf) { wf = wj; fst = j; } }
      auto key = [&](uint32_t j) { float wj = wgt(j); if (!d.sord || j == fst) return wj; int32_t oj = d.soff[b + j], of = d.soff[b + fst];
        float dx = fabsf((float)((int16_t)(oj & 0xffff) - (int16_t)(of & 0xffff))), dy = fabsf((float)((int16_t)((uint32_t)oj >> 16) - (int16_t)((uint32_t)of >> 16)));
        float sh = fmaxf(0.f, 1.f - dx * 0.25f) * fmaxf(0.f, 1.f - dy * 0.5f); return wj * (1.f + 2.f * sh); };
      const float wi = key(e);
      for (uint32_t j = 1; j < cnt; j++) { float wj = key(j); if (j != e && (j == fst ? e != fst : (e != fst && (wj > wi || (wj == wi && j < e))))) rank++; }
      }
#endif
      int32_t o = d.soff[b + e]; d.rpix[b + rank] = d.pix[b + e]; d.roff[b + rank] = o;
      if (d.kb) { TInfo &in = d.tinfo[q]; in.ox[rank] = (int16_t)(o & 0xffff); in.oy[rank] = (int16_t)((uint32_t)o >> 16); in.col[rank] = d.pix[b + e]; }
    }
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
static void ph_Hb_emu(const Dev &d)   /* host replica of the probe kernel k1 (shared bound, sequential probe order) */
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

/* I: finalize the set targets, clear the first-marker table and the consistency flags. */
HD static void ph_I(const Dev &d, uint32_t gt, uint32_t nt)
{
  Ctl &c = *d.ctl; const uint32_t ns = ld32(&c.nset), P2 = c.P2, nt_ = ld32(&c.ntouched);
  for (uint32_t q = gt; q < ns; q += nt) {
    uint32_t k = d.setlist[q], r = k & d.wm; int32_t win; uint32_t sc, draws; bool any;
#ifdef TEST_CHECK_LATE   /* test only: re-derive the heuristic result in a later kernel, leaving kernel F untouched */
    { const uint32_t cnt = d.nc[c.pass ? 1 : 0][k]; const size_t b = (size_t)r * d.P; uint32_t tb = INF32, mb = INF32; bool wrongmem = false;
      for (uint32_t e = 0; e < cnt; e++) { uint32_t m = d.cscore[b + e]; if (m == INF32) continue;
        uint32_t t = hscore(d, r, cnt, ux(d.cand[b + e]), uy(d.cand[b + e])); if (t != m) wrongmem = true; if (t < tb) tb = t; if (m < mb) mb = m; }
      if (tb != d.hbest[r]) a_add64(&c.stale[2], 1);
      if (tb != d.hbest[r] && mb == tb) a_add64(&c.stale[3], 1);
      if (wrongmem) a_add64(&c.stale[0], 1); }
#endif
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
    d.rdraws[r] = draws; d.rd[r] = 1; d.fwin[r] = win; d.fsc[r] = sc;
  }
  for (uint32_t i = gt; i < nt_; i += nt) d.fmW[d.touched[i]] = INF32;
  for (uint32_t r = gt; r < (uint32_t)d.Wn; r += nt) d.kindf[r] = 0;
}

/* Z: advance (one thread) */
HD static void ph_Z(const Dev &d)
{
  Ctl &c = *d.ctl;
#ifdef TEST_BASE
  { uint64_t pl = c.oP2, vo = ld64(&c.oP2), dr = ld64(&c.draws);
    if ((pl != dr || vo != dr) && !c.bad[0]) { c.bad[0] = 1; c.bad[1] = c.rounds; c.bad[2] = pl; c.bad[3] = vo; c.bad[4] = dr; c.bad[5] = ld64(&c.oP);
      c.bad[6] = ld64(&d.offB[ld32(&c.P2) - ld32(&c.P)]); c.bad[7] = ld64(&c.gend); c.bad[8] = ld32(&c.P2) - ld32(&c.P); c.bad[9] = ld64(&d.offB[0]); } }
#endif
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

#ifndef USE_CUDA
/* ENGINE_VERIFY=1 (emulation only): recompute every slot about to commit with the plain sequential algorithm, from the true
   state (sv/old, a shadow R-map, the true stream offset) and report the first slot whose stored result differs. */
static std::vector<uint32_t> g_shadow; static uint64_t g_voff = 0; static int g_vbad = 0;
static void verify_commit(const Dev &d)
{
  const Ctl &c = *d.ctl; const uint32_t P0 = c.P, wend = wend_of(d, P0, c.E), Pp = d.P; const int type = c.pass ? 1 : 0;
  if (g_shadow.empty()) g_shadow.assign((size_t)d.W * d.H, 0xffffffffu);
  uint32_t fb = c.firstbad < wend ? c.firstbad : wend;
  for (uint32_t k = P0; k < fb; k++) {
    const uint32_t r = k & d.wm, cnt = d.nc[type][k]; const int32_t tp = d.tpos[k];
    int32_t src[64], off[64]; uint32_t pix[64];
    for (uint32_t e = 0; e < cnt; e++) {
      int32_t np = d.nb[type][(size_t)k * Pp + e], j = d.nj[type][(size_t)k * Pp + e];
      int dx = ux(np) - ux(tp), dy = uy(np) - uy(tp);
      src[e] = j < 0 ? -1 : ((uint32_t)j < k ? d.sv[j] : d.old[j]);
      pix[e] = j < 0 ? d.timg[(size_t)uy(np) * d.W + ux(np)] : (src[e] < 0 ? 0u : (d.cpix[(size_t)uy(src[e]) * d.W + ux(src[e])] & 0xffffffu));
      off[e] = (int32_t)(((uint32_t)dx & 0xffff) | ((uint32_t)dy << 16));
    }
    auto score = [&](int px, int py) { uint32_t s = 0;
      for (uint32_t i = 0; i < cnt; i++) { int nx = px + (int16_t)(off[i] & 0xffff), ny = py + (int16_t)((uint32_t)off[i] >> 16);
        if (nx < 0 || ny < 0 || nx >= d.W || ny >= d.H) { s += OUT_OF_CORPUS_COST; continue; }
        uint32_t cc = d.cpix[(size_t)ny * d.W + nx]; if ((cc >> 24) != 255) { s += OUT_OF_CORPUS_COST; continue; }
        if (i == 0) continue; uint32_t t = pix[i];
        s += d.metric[256 + (int)(t & 255) - (int)(cc & 255)] + d.metric[256 + (int)((t >> 8) & 255) - (int)((cc >> 8) & 255)] + d.metric[256 + (int)((t >> 16) & 255) - (int)((cc >> 16) & 255)]; }
      return s; };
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
    int32_t ov = d.old[k]; int32_t fin = (win >= 0 && win != ov) ? win : ov;
    bool bad = fin != d.sv[k] || (perfect != (bool)d.perf[r]) || (!perfect && draws != d.rdraws[r]) || marks.size() != d.nm[r];
    if (bad && g_vbad < 3) { g_vbad++;
      fprintf(stderr, "VERIFY pass %u target %u: ref fin=%d perfect=%d draws=%u hbest=%u marks=%zu | engine fin=%d perfect=%d draws=%u hbest=%u marks=%u offused=%lld true_off=%llu\n",
              c.pass, k, fin, (int)perfect, draws, hbest, marks.size(), d.sv[k], d.perf[r], d.rdraws[r], d.hbest[r], d.nm[r], (long long)d.offused[r], (unsigned long long)g_voff);
      fprintf(stderr, "  ref best=%u engine fsc=%u cnt=%u rnb=%u P2=%u\n", best, d.fsc[r], cnt, d.rnb[r], c.P2);
      for (uint32_t kk = 0; kk + 1 < cnt; kk++) fprintf(stderr, "   rneigh %u: rpix=%06x roff=%08x\n", kk, d.rpix[(size_t)r*Pp+kk], (uint32_t)d.roff[(size_t)r*Pp+kk]);
      for (uint32_t e = 0; e < cnt; e++) fprintf(stderr, "   neigh %u: pix=%06x off=%08x | ref pix=%06x off=%08x\n", e, d.pix[(size_t)r*Pp+e], (uint32_t)d.soff[(size_t)r*Pp+e], pix[e], (uint32_t)off[e]);
      { uint32_t mn = INF32; int mj = -1; for (int t = 0; t < d.probes; t++) { int32_t cp = d.cpts[d.stream[(g_voff + t) & d.smask]]; uint32_t sm; if (evalr(d, r, ux(cp), uy(cp), 1ull << 40, &sm) && sm < mn) { mn = sm; mj = t; } }
        fprintf(stderr, "  engine-style unpruned min=%u at j=%d; key now=%llx\n", mn, mj, (unsigned long long)d.skey[r]); }
      if (marks.size() == d.nm[r]) fprintf(stderr, "  marks equal; hbest differs? %d\n", hbest != d.hbest[r]); }
    for (int32_t m : marks) g_shadow[(size_t)uy(m) * d.W + ux(m)] = k;
    g_voff += draws;
  }
}
#endif
/* ---------------- drivers ---------------- */
#ifdef USE_CUDA
__global__ void k_coop(Dev d)
{
  __shared__ uint64_t sh[BS];
  cg::grid_group g = cg::this_grid();
  Ctl &c = *d.ctl;
  const uint32_t tid = threadIdx.x, nl = gridDim.x * BS, lane = blockIdx.x * BS + tid, gw = lane >> 5, nw = nl >> 5, wl = tid & 31;
  while (true) {
    if (blockIdx.x == 0) ph_scan(d, 0, tid, BS, sh); else ph_A(d, lane - BS, nl - BS);
    g.sync();
    ph_C(d, wl, gw, nw);               g.sync();
    ph_D(d, lane, nl); ph_E(d, lane, nl);   g.sync();
    ph_F(d, wl, gw, nw);               g.sync();
    if (blockIdx.x == 0) ph_scan(d, 1, tid, BS, sh); else ph_G(d, lane - BS, nl - BS);
    g.sync();
    ph_H(d, lane, nl);                 g.sync();
    ph_I(d, lane, nl);                 g.sync();
    if (lane == 0) ph_Z(d);
    g.sync();
    if (ld32(&c.status) != ST_RUN) break;
  }
}
/* queued driver: the same phases as ordinary kernels; every kernel returns at once unless the run is live */
#define LIVE() if (ld32(&d.ctl->status) != ST_RUN) return
#define GT (blockIdx.x * BS + threadIdx.x)
#define NT (gridDim.x * BS)
__global__ void q_A(Dev d) { LIVE(); ph_A(d, GT, NT); }
__global__ void q_scan(Dev d, int which) { __shared__ uint64_t sh[BS]; if (ld32(&d.ctl->status) != ST_RUN) return; ph_scan(d, which, threadIdx.x, BS, sh); }
__global__ void q_C(Dev d) { LIVE(); ph_C(d, threadIdx.x & 31, GT >> 5, NT >> 5); }
__global__ void q_D(Dev d) { LIVE(); ph_D(d, GT, NT); }
__global__ void q_E(Dev d) { LIVE(); ph_E(d, GT, NT); }
__global__ void __launch_bounds__(BS, F_LB) q_F(Dev d) { LIVE(); ph_F(d, threadIdx.x & 31, GT >> 5, NT >> 5); }
#if PROBE_ORDER
/* neighbour order of every set target by one warp: lane e holds neighbour e, ranks by shuffles (queued driver; ph_G skips these targets when d.worder).
   Order only decides which neighbour is scored first, any order is exact. */
__device__ static void ph_G_order(const Dev &d, uint32_t gw, uint32_t nw)
{
  const Ctl &c = *d.ctl; const uint32_t nr = ld32(&c.nr), Pp = d.P, lane = threadIdx.x & 31; const int type = c.pass ? 1 : 0;
  for (uint32_t q = gw; q < nr; q += nw) {
    const uint32_t k = d.rlist[q], r = k & d.wm, cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp;
    if (cnt < 2 || cnt > 16) continue;
    const bool valid = lane >= 1 && lane < cnt; float w = -1.f; int32_t o = 0; uint32_t pxv = 0;
    if (valid) { pxv = d.pix[b + lane]; w = d.wtab[pxv & 255] + d.wtab[256 + ((pxv >> 8) & 255)] + d.wtab[512 + ((pxv >> 16) & 255)]; o = d.soff[b + lane]; }
    uint32_t fst = 1; float wf = __shfl_sync(0xffffffffu, w, 1);
    for (uint32_t j = 2; j < cnt; j++) { float wj = __shfl_sync(0xffffffffu, w, j); if (wj > wf) { wf = wj; fst = j; } }
    float key = w;
    const int32_t of = __shfl_sync(0xffffffffu, o, fst);
    if (d.sord && valid) {   /* weigh by the chance (4x2-pixel sector) of sharing a sector with the most discriminating neighbour */
      float dx = fabsf((float)((int16_t)(o & 0xffff) - (int16_t)(of & 0xffff))), dy = fabsf((float)((int16_t)((uint32_t)o >> 16) - (int16_t)((uint32_t)of >> 16)));
      key = w * (1.f + 2.f * fmaxf(0.f, 1.f - dx * 0.25f) * fmaxf(0.f, 1.f - dy * 0.5f)); }
    if (lane == fst) key = 3.0e38f;
    uint32_t rank = 0;
    for (uint32_t j = 1; j < cnt; j++) { float kj = __shfl_sync(0xffffffffu, key, j); if (valid && j != lane && (kj > key || (kj == key && j < lane))) rank++; }
    if (valid) { d.rpix[b + rank] = pxv; d.roff[b + rank] = o;
      if (d.kb) { TInfo &in = d.tinfo[q]; in.ox[rank] = (int16_t)(o & 0xffff); in.oy[rank] = (int16_t)((uint32_t)o >> 16); in.col[rank] = pxv; } }
  }
}
#endif
__global__ void q_G(Dev d) { LIVE();
#if PROBE_ORDER
  if (d.worder) ph_G_order(d, GT >> 5, NT >> 5);
#endif
  ph_G(d, GT, NT); }
__global__ void q_H(Dev d) { LIVE(); ph_H(d, GT, NT); }
#include "probe_k1.cuh"   /* k1_big / k1_pp: the random-probe kernels */
__global__ void q_I(Dev d) { LIVE(); ph_I(d, GT, NT); }
__global__ void q_Z(Dev d) { LIVE(); if (GT == 0) ph_Z(d); }
/* merged kernels: block 0 scans while the other blocks do the grid-wide part; the last block of I runs Z */
__global__ void q_AB(Dev d) { __shared__ uint64_t sh[BS]; LIVE(); if (blockIdx.x == 0) ph_scan(d, 0, threadIdx.x, BS, sh); else ph_A(d, GT - BS, NT - BS); }
__global__ void q_DE(Dev d) { LIVE(); ph_D(d, GT, NT); ph_E(d, GT, NT); }
__global__ void q_D2(Dev d) { LIVE(); ph_D(d, GT, NT); }
__global__ void q_E2(Dev d) { LIVE(); ph_E(d, GT, NT); }
__global__ void __launch_bounds__(BS, F_LB) q_FS(Dev d)   /* F; the last block to finish scans the offsets */
{
  __shared__ uint32_t last; __shared__ uint64_t sh[BS]; LIVE(); ph_F(d, threadIdx.x & 31, GT >> 5, NT >> 5);
  __threadfence(); __syncthreads();
  if (threadIdx.x == 0) last = (atomicAdd(&d.ctl->pad1, 1u) == gridDim.x - 1);
  __syncthreads();
  if (last) { __threadfence(); if (threadIdx.x == 0) d.ctl->pad1 = 0; __syncthreads(); ph_scan(d, 1, threadIdx.x, BS, sh); }
}
__global__ void q_IZ(Dev d)
{
  __shared__ uint32_t last; LIVE(); ph_I(d, GT, NT);
  __threadfence(); __syncthreads();
  if (threadIdx.x == 0) last = (atomicAdd(&d.ctl->blkdone, 1u) == gridDim.x - 1);
  __syncthreads();
  if (last && threadIdx.x == 0) { __threadfence(); d.ctl->blkdone = 0; ph_Z(d); }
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

#ifdef USE_CUDA
#include "plan_gpu.cuh"
#endif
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
  if (patch > 64 || patch < 1) { fprintf(stderr, "engine7: patch must be 1..64\n"); return 2; }
  size_t tcount_est = 0; for (size_t i = 0; i < pixels; i++) tcount_est += tm[i] == 255;
  int Wn = getenv("ENGINE_WINDOW") ? atoi(getenv("ENGINE_WINDOW")) : 1024;
  if (!getenv("ENGINE_WINDOW")) { double nt_ = 2.5 * sqrt((double)tcount_est); int e_ = (int)floor(log2(nt_) + 0.3); Wn = 1 << (e_ < 6 ? 6 : e_ > 13 ? 13 : e_); }
  { int w = 16; while (w < Wn && w < 8192) w <<= 1; Wn = w; }
  uint64_t ring = getenv("ENGINE_CHUNK") ? strtoull(getenv("ENGINE_CHUNK"), 0, 10) : (32ull << 20);   /* ring entries (4 B each) */
  const char *drv = getenv("ENGINE_DRIVER");
  bool queued = !(drv && !strcmp(drv, "coop"));   /* queued graph launches are the default and the verified driver */   /* emulation: selects the probe-kernel data path */


  double t_init = 0;
  const double Tw0 = now();   /* wall clock for `seconds`: host prep and CUDA context creation overlap */
#ifdef USE_CUDA
  std::thread cth([&]() { double a = now(); cudaFree(0); t_init = now() - a; });
#endif
  double T0 = now();
  PrepOut o;
#ifdef USE_CUDA
  const int host_plan = getenv("ENGINE_HOST_PLAN") != nullptr;   /* reference path: plan on the host with OpenMP and upload */
#else
  const int host_plan = 1;
#endif
  const int plan_check = getenv("ENGINE_PLAN_CHECK") != nullptr;   /* test: also plan on the host and compare every entry with the GPU plan */
  /* device setup that does not depend on the target order runs on a thread while the host sorts the order */
  struct Pre { std::thread th; std::thread *cth; size_t pixels; int patch; uint32_t *cpix = 0, *timg = 0; int32_t *cpts = 0; int32_t *pb[2] = {0, 0}, *pj[2] = {0, 0}; uint8_t *pc[2] = {0, 0}; bool on = false; } pre;
  pre.pixels = pixels; pre.patch = patch;
#ifdef USE_CUDA
  pre.cth = &cth;
  auto after_pack = [](PrepOut *op, void *c) {
    Pre *p = (Pre *)c; p->on = true;
    p->th = std::thread([op, p]() {
      p->cth->join();
      p->cpix = dup(op->cpix, p->pixels); p->timg = dup(op->timg, p->pixels); p->cpts = dup(op->cpts, op->ncorp);
      for (int t = 0; t < 2; t++) { p->pb[t] = dalloc<int32_t>((size_t)op->N * p->patch, false); p->pj[t] = dalloc<int32_t>((size_t)op->N * p->patch, false); p->pc[t] = dalloc<uint8_t>(op->N, false); }
    });
  };
  const bool overlap = !host_plan && !plan_check && !getenv("ENGINE_NO_OVERLAP");
#else
  const bool overlap = false; void (*after_pack)(PrepOut *, void *) = nullptr;
#endif
  int err = prep_run_ex(W, H, rgb, tm, cm, patch, probes, 256, host_plan || plan_check, &o, overlap ? after_pack : nullptr, &pre);
  if (err) { fprintf(stderr, "prep error %d\n", err); return 1; }
  double T1 = now();
#ifdef USE_CUDA
  if (pre.on) pre.th.join(); else cth.join();
#endif

  { uint64_t ub = 0; for (int i = 0; i < o.npass; i++) ub += (uint64_t)o.passN[i] * probes;
    uint64_t need = 4ull * (Wn + 2) * probes;
    if (ring > ub) ring = ub;                           /* never generate more than any run could draw */
    if (ring < need) ring = need;
    uint64_t r2 = 1; while (r2 < ring) r2 <<= 1; ring = r2; }
  double tU0 = now();
  Dev d; memset(&d, 0, sizeof d);
  d.W = W; d.H = H; d.N = o.N; d.ncorp = o.ncorp; d.P = patch; d.probes = probes; d.npass = o.npass; d.Wn = Wn; d.wm = Wn - 1; d.smask = ring - 1;
  for (int i = 0; i < 6; i++) d.passN[i] = o.passN[i];
  if (pre.on) { d.cpix = pre.cpix; d.timg = pre.timg; d.cpts = pre.cpts; }
  else { d.cpix = dup(o.cpix, pixels); d.timg = dup(o.timg, pixels); d.cpts = dup(o.cpts, o.ncorp); }
  d.tpos = dup(o.tpos, o.N);
  double t_gplan = 0;
#ifdef USE_CUDA
  if (!host_plan) {
    int32_t *pb[2], *pj[2]; uint8_t *pc[2];
    for (int t = 0; t < 2; t++) {
      if (pre.on) { pb[t] = pre.pb[t]; pj[t] = pre.pj[t]; pc[t] = pre.pc[t]; }
      else { pb[t] = dalloc<int32_t>((size_t)o.N * patch, false); pj[t] = dalloc<int32_t>((size_t)o.N * patch, false); pc[t] = dalloc<uint8_t>(o.N, false); } }
    t_gplan = gpu_plan(o, patch, d.tpos, pb, pj, pc);
    for (int t = 0; t < 2; t++) { d.nb[t] = pb[t]; d.nj[t] = pj[t]; d.nc[t] = pc[t]; }
    if (plan_check) {
      long bad = 0; size_t tot = 0;
      for (int t = 0; t < 2; t++) {
        std::vector<int32_t> hb((size_t)o.N * patch), hj((size_t)o.N * patch); std::vector<uint8_t> hc_(o.N);
        d2h(hb.data(), pb[t], hb.size()); d2h(hj.data(), pj[t], hj.size()); d2h(hc_.data(), pc[t], (size_t)o.N);
        for (int i = 0; i < o.N; i++) {
          if (hc_[i] != o.nc[t][i]) { bad++; continue; }
          for (int e = 0; e < hc_[i]; e++) { tot++; if (hb[(size_t)i * patch + e] != o.nb[t][(size_t)i * patch + e] || hj[(size_t)i * patch + e] != o.nj[t][(size_t)i * patch + e]) bad++; }
        }
      }
      fprintf(stderr, "PLANCHECK %s: %zu entries compared, %ld mismatches\n", bad ? "FAIL" : "ok", tot, bad); if (bad) return 5;
    }
  } else
#endif
  for (int t = 0; t < 2; t++) { d.nb[t] = dup(o.nb[t], (size_t)o.N * patch); d.nj[t] = dup(o.nj[t], (size_t)o.N * patch); d.nc[t] = dup(o.nc[t], o.N); }
  d.metric = dup(o.metric, 512);
  d.stream = dalloc<uint32_t>(ring, false);
  { std::vector<int32_t> m1(o.N, -1); d.sv = dup(m1.data(), o.N); d.old = dup(m1.data(), o.N);
    std::vector<uint16_t> l5(o.N, (uint16_t)probes); d.lastDraws = dup(l5.data(), o.N);
    std::vector<uint32_t> f1(pixels, 0xffffffffu); d.fmW = dup(f1.data(), pixels); d.rprob = dalloc<uint64_t>(pixels); }
  d.touched = dalloc<uint32_t>((size_t)Wn * patch);
  size_t ns = (size_t)Wn * patch;
  d.srcp = dalloc<int32_t>(ns); d.soff = dalloc<int32_t>(ns); d.cand = dalloc<int32_t>(ns); d.marks = dalloc<int32_t>(ns); d.roff = dalloc<int32_t>(ns);
  d.pix = dalloc<uint32_t>(ns); d.rpix = dalloc<uint32_t>(ns); d.cscore = dalloc<uint32_t>(ns); d.cskip = dalloc<uint8_t>(ns);
  d.hbest = dalloc<uint32_t>(Wn); d.rdraws = dalloc<uint32_t>(Wn); d.kindf = dalloc<uint32_t>(Wn); d.fsc = dalloc<uint32_t>(Wn);
  d.hpt = dalloc<int32_t>(Wn); d.fwin = dalloc<int32_t>(Wn);
  d.perf = dalloc<uint8_t>(Wn); d.nm = dalloc<uint8_t>(Wn); d.estop = dalloc<uint8_t>(Wn); d.evald = dalloc<uint8_t>(Wn); d.rd = dalloc<uint8_t>(Wn);
  d.rnb = dalloc<uint8_t>(Wn); d.kindb = dalloc<uint8_t>(Wn); d.pperf = dalloc<uint8_t>(Wn); d.predlist = dalloc<uint32_t>(Wn);
  { std::vector<uint8_t> ff(Wn, 255); d.pdeps = dup(ff.data(), (size_t)Wn); }
  d.skip = dalloc<uint64_t>(Wn); d.skey = dalloc<uint64_t>(Wn); d.offused = dalloc<int64_t>(Wn);

  d.gscr = dalloc<uint32_t>(Wn);
  d.offB = dalloc<uint64_t>(Wn + 1); d.offG = dalloc<uint64_t>(Wn + 1);
  d.setlist = dalloc<uint32_t>(Wn); d.rlist = dalloc<uint32_t>(Wn);
  { /* ordering weights: expected metric cost of channel value v against the corpus colour histogram */
    double *hist = (double *)calloc(3 * 256, sizeof(double)); double nn = (double)o.histn;
    for (int i = 0; i < 768; i++) hist[i] = (double)o.hist[i];
    float *wt = (float *)malloc(3 * 256 * sizeof(float));
    for (int ch = 0; ch < 3; ch++) for (int v = 0; v < 256; v++) { double e = 0; for (int u = 0; u < 256; u++) e += hist[ch * 256 + u] * o.metric[256 + v - u]; wt[ch * 256 + v] = (float)(e / (nn > 0 ? nn : 1)); }
    d.wtab = dup(wt, 768); free(wt); free(hist); }
  d.tinfo = dalloc<TInfo>(Wn); d.idxb = dalloc<uint32_t>((size_t)Wn * NPR); d.outk = dalloc<uint32_t>(Wn); d.rpos = dalloc<uint32_t>(Wn);
  d.metric256 = dup(o.metric + 256, 256);
  d.kb = (queued && patch <= 16 && probes <= NPR && !(getenv("ENGINE_PROBE") && !strcmp(getenv("ENGINE_PROBE"), "generic"))) ? 1 : 0;
#ifdef USE_CUDA
  d.worder = queued ? 1 : 0;
#endif
  if (d.kb) {   /* K1 corpus view: bbox-cropped copy tiled in 4x2-pixel sectors (extra 4*bbox bytes), rectangle arithmetic for corpus index -> point */
    int bx0 = 1 << 30, by0 = 1 << 30, bx1 = -1, by1 = -1; size_t nsel = 0;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if ((o.cpix[(size_t)y * W + x] >> 24) == 255) { nsel++; if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y; }
    if (nsel == 0) { bx0 = by0 = bx1 = by1 = 0; }
    d.cx0 = bx0; d.cy0 = by0; d.cbw = bx1 - bx0 + 1; d.cbh = by1 - by0 + 1; d.ctw = (d.cbw + 3) / 4;
    d.crect = (nsel == (size_t)d.cbw * d.cbh && nsel == (size_t)o.ncorp) ? 1 : 0; d.cmagic = ((uint64_t)1 << 40) / (uint64_t)d.cbw + 1;
    if (d.crect) for (uint32_t i = 0; i < (uint32_t)o.ncorp; i++) if ((uint32_t)(((uint64_t)i * d.cmagic) >> 40) != i / (uint32_t)d.cbw) { d.crect = 0; break; }
    std::vector<uint32_t> til((size_t)d.ctw * ((d.cbh + 1) / 2) * 8, 0);
    for (int y = 0; y < d.cbh; y++) for (int x = 0; x < d.cbw; x++) { uint32_t p = o.cpix[(size_t)(y + by0) * W + x + bx0]; if ((p >> 24) != 255) p = 0;
      til[((size_t)(y >> 1) * d.ctw + (x >> 2)) * 8 + ((y & 1) << 2) + (x & 3)] = p; }
    d.ctile = dup(til.data(), til.size());
    const size_t tbytes = til.size() * 4; const char *k1e = getenv("ENGINE_K1");
    d.ksel = k1e ? (!strcmp(k1e, "pp") ? 1 : 2) : (tbytes > (6u << 20) ? 2 : 1); d.sord = d.ksel == 2; if (getenv("ENGINE_SORD")) d.sord = atoi(getenv("ENGINE_SORD"));
  }
  d.ctl = dalloc<Ctl>(1);
#ifdef TEST_LOG
  uint64_t lt = 0; for (int i = 0; i < o.npass; i++) { d.lbase[i] = lt; lt += (uint64_t)o.passN[i]; }
  d.clog = dalloc<uint32_t>(4 * lt);
#endif
  Ctl hc; memset(&hc, 0, sizeof hc);
  hc.status = ST_RUN; hc.pass = 0; hc.P = 0; hc.E = (uint32_t)o.passN[0]; hc.firstbad = INF32;
#ifdef USE_CUDA
  CK(cudaMemcpy(d.ctl, &hc, sizeof hc, cudaMemcpyHostToDevice));
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  int bps = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_coop, BS, 0));
  if (queued) bps = 8;   /* the queued kernels' grid must not shrink when k_coop (which inlines everything) needs more registers; 8 = what k_coop gave with 64 registers */
  int grid = bps * prop.multiProcessorCount;
  if (getenv("ENGINE_GRID")) grid = atoi(getenv("ENGINE_GRID"));
  if (!queued && (!prop.cooperativeLaunch || grid < 2)) { fprintf(stderr, "no cooperative launch\n"); return 4; }
  if (queued && grid < 1) grid = 1;
  int fgrid = F_BPS ? F_BPS * prop.multiProcessorCount : grid * F_GM;   /* grid of the F kernel */
  CK(cudaDeviceSynchronize());
#else
  memcpy(d.ctl, &hc, sizeof hc);
#endif
  double tU1 = now();

  /* ---- run; the random stream is a ring refilled between launches / batches ---- */
  double t_rng = 0, t_up = 0, t_kern = 0, t_rng_init = 0;
  uint64_t gen_end = 0, rmask = ring - 1;
  int launches = 0;
  bool use_gpu_rng = false;
#ifdef USE_CUDA
  mts_stream *ms = nullptr; cudaStream_t gstream = 0;
  CK(cudaStreamCreateWithFlags(&gstream, cudaStreamNonBlocking));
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
    if (ok) ms = new mts_stream_ctl(mt, mti, o.ncorp, 1u << 17, 128, 1, J, gstream);
    if (!ms) { fprintf(stderr, "gpu rng unavailable, using host rng\n"); use_gpu_rng = false; }
    else if (getenv("ENGINE_RNG_CHECK")) {   /* first 4M accepted values against GLib on a copy of the generator */
      uint64_t n = 4u << 20; uint32_t *dd; CK(cudaMalloc(&dd, n * 4)); std::vector<uint32_t> hh(n), rr(n);
      mts_produce(ms, 0, n, dd); CK(cudaMemcpy(hh.data(), dd, n * 4, cudaMemcpyDeviceToHost)); rng_peek(&o, rr.data(), n);
      size_t bad = 0; for (uint64_t q = 0; q < n; q++) bad += hh[q] != rr[q];
      fprintf(stderr, "rng check: %llu draws, %zu mismatches vs GLib\n", (unsigned long long)n, bad); cudaFree(dd);
      { mts_jump *J2 = new mts_jump(*J); delete ms; ms = new mts_stream_ctl(mt, mti, o.ncorp, 1u << 17, 128, 1, J2, gstream); } }
    if (ms) { uint64_t ub = 0; for (int i = 0; i < o.npass; i++) ub += (uint64_t)o.passN[i] * probes;   /* kept start windows need 327M numbers of history before they pay */
      if (ub > (1ull << 30) && !getenv("ENGINE_RNG_DENSE")) ((mts_stream_ctl *)ms)->ops.enable_sparse(((mts_stream_ctl *)ms)->jump); }
    CK(cudaDeviceSynchronize());   /* the generator's state went up on the default stream, its kernels run on a non-blocking one */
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
        CK(cudaMemcpy(d.stream + pos, hring + pos, (k1 - gen_end) * 4, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());   /* order before the graph's non-blocking stream */
#else
        memcpy(d.stream + pos, hring + pos, (k1 - gen_end) * 4);
#endif
      }
      gen_end = k1;
    }
  };
  const bool trace = getenv("ENGINE_TRACE") != nullptr;
  (void)trace;
#ifdef USE_CUDA
  cudaGraph_t graph; cudaGraphExec_t gexec; cudaStream_t strm;
  int batch = getenv("ENGINE_BATCH") ? atoi(getenv("ENGINE_BATCH")) : 32;
  const bool ptime = getenv("ENGINE_PHASETIME") != nullptr;
  const char *pname[] = {"A+scanB", "C", "D", "E", "F+scanG", "G(+idx,tinfo)", "K1 probes", "I+Z", "-"};
  std::vector<cudaEvent_t> pev; double pacc[16] = {0}; long long prounds = 0;
  /* ENGINE_DUMP_PROBES=path,stride,cap (with ENGINE_PHASETIME): dump every stride-th round's probe batch (TInfo, 500 corpus indices, K1 result) */
  bool dump_on = false; FILE *dumpf = nullptr; long dstride = 1, dcap = 0, dcount = 0; Ctl *d_ctlsave = nullptr;
  if (getenv("ENGINE_DUMP_PROBES") && ptime) { char pth[512]; if (sscanf(getenv("ENGINE_DUMP_PROBES"), "%511[^,],%ld,%ld", pth, &dstride, &dcap) == 3) { dumpf = fopen(pth, "wb"); dump_on = dumpf != nullptr; d_ctlsave = dalloc<Ctl>(1); } }
  const int gridC = getenv("ENGINE_GRIDC") ? atoi(getenv("ENGINE_GRIDC")) : grid;   /* C is latency bound, one warp per target: more warps */
  const int k1s = probes > 448 ? 8 : (probes + 63) / 64;   /* k1_big blocks per target: at most 64 probes each, one per thread; extra blocks would sit idle */
  auto enqueue_round = [&](cudaStream_t st, bool timed) {
    int ph = 0;
    auto mark = [&]() { if (timed) CK(cudaEventRecord(pev[ph], st)); ph++; };
    if (timed) CK(cudaEventRecord(pev[0], st)); ph = 1;
    q_AB<<<grid, BS, 0, st>>>(d); mark();
    q_C<<<gridC, BS, 0, st>>>(d); mark(); 
#ifndef MERGED_DE
      q_D2<<<grid, BS, 0, st>>>(d); mark(); q_E2<<<grid, BS, 0, st>>>(d); mark();
#else
      q_DE<<<grid, BS, 0, st>>>(d); mark();
#endif

    q_FS<<<fgrid, BS, 0, st>>>(d); mark(); q_G<<<grid, BS, 0, st>>>(d); mark();
    if (d.kb) { PK pk{d.tinfo, d.idxb, d.outk, FeTile42{d.ctile, d.cx0, d.cy0, d.cbw, d.cbh, d.ctw}, d.metric256, probes, d.ctl};
      if (d.ksel == 2) k1_big<<<dim3(k1s, Wn < 1024 ? Wn : 1024), 64, 0, st>>>(pk); else k1_pp<<<16 * prop.multiProcessorCount, 256, 0, st>>>(pk); mark(); }
    else { q_H<<<grid, BS, 0, st>>>(d); mark(); }
    if (dump_on) CK(cudaMemcpyAsync(d_ctlsave, d.ctl, sizeof(Ctl), cudaMemcpyDeviceToDevice, st));
    q_IZ<<<grid, BS, 0, st>>>(d); mark();
  };
  if (queued) {
    CK(cudaStreamCreateWithFlags(&strm, cudaStreamNonBlocking));
    if (ptime) { pev.resize(16); for (auto &e : pev) CK(cudaEventCreate(&e)); batch = 1; }
    else { CK(cudaStreamBeginCapture(strm, cudaStreamCaptureModeGlobal)); enqueue_round(strm, false);
           CK(cudaStreamEndCapture(strm, &graph)); CK(cudaGraphInstantiate(&gexec, graph, 0)); }
  }
#endif
  /* the ring is refilled between batches of rounds (default).  ENGINE_RNG_ASYNC=1: a host thread keeps it filled on its own stream while
     rounds run; measured slower, the generator's kernels then take the GPU from the rounds */
  std::atomic<uint64_t> gen_pub(0); std::atomic<bool> pstop(false); std::thread prod;
  const bool async_rng = queued && use_gpu_rng && getenv("ENGINE_RNG_ASYNC");
  const uint64_t need_ahead = 2ull * (Wn + 2) * probes;
#ifdef USE_CUDA
  if (async_rng) prod = std::thread([&]() {
    uint64_t ge = 0; const uint64_t chunk = 2ull << 20;
    while (!pstop.load()) {
      uint64_t oP = 0; CK(cudaMemcpyAsync(&oP, &d.ctl->oP, 8, cudaMemcpyDeviceToHost, gstream)); CK(cudaStreamSynchronize(gstream));
      uint64_t target = oP + ring;
      if (ge + ring / 4 > target) { std::this_thread::sleep_for(std::chrono::microseconds(30)); continue; }
      uint64_t pos = ge & rmask, k1 = ge + (ring - pos); if (k1 > target) k1 = target; if (k1 > ge + chunk) k1 = ge + chunk;
      mts_produce(ms, ge, k1, d.stream + pos);
      ge = k1; CK(cudaMemcpyAsync(&d.ctl->gend, &ge, 8, cudaMemcpyHostToDevice, gstream)); CK(cudaStreamSynchronize(gstream)); gen_pub.store(ge);
    }
  });
#endif
  while (true) {
    Ctl cur;
    d2h(&cur, d.ctl, 1);
    double a = now();
    if (async_rng) { while (gen_pub.load() < cur.oP + need_ahead) std::this_thread::sleep_for(std::chrono::microseconds(20)); gen_end = gen_pub.load(); }
    else fill(cur.oP + ring);
    double b = now(); t_rng += b - a;
    cur.gend = gen_end; cur.status = ST_RUN;
#ifdef USE_CUDA
#ifndef TEST_UNORDERED_UPLOAD
    /* must be ordered before the graph launches: strm is non-blocking, so a plain cudaMemcpy (default stream, may return before the
       data lands) lets the first kernels still read the old status and skip their part of a round that the later ones execute */
    if (queued) { CK(cudaMemcpyAsync(d.ctl, &cur, sizeof cur, cudaMemcpyHostToDevice, strm)); CK(cudaStreamSynchronize(strm)); }
    else
#endif
    CK(cudaMemcpy(d.ctl, &cur, sizeof cur, cudaMemcpyHostToDevice));
#else
    memcpy(d.ctl, &cur, sizeof cur);
#endif
    double c = now(); t_up += c - b;
#ifdef USE_CUDA
    if (queued) {
      int nb = batch; Ctl kc; bool known = false;
      while (true) {
        { const Ctl &s = known ? kc : cur;   /* launch about as many rounds as the ring can feed (a paused round still costs a launch); only a guess */
          nb = batch; const uint64_t dr = s.rounds ? s.oP / s.rounds : 0;
          if (!async_rng && dr) { const uint64_t left = s.gend > s.oP + need_ahead ? s.gend - s.oP - need_ahead : 0; const uint64_t e = left / dr + 1; if (e < (uint64_t)nb) nb = (int)e; } }
        if (ptime) {   /* one round at a time, events between kernels (per-phase cost; includes launch gaps) */
          enqueue_round(strm, true); CK(cudaStreamSynchronize(strm));
          if (dump_on && dcount < dcap && (prounds % dstride) == 0) { Ctl sv; d2h(&sv, d_ctlsave, 1);
            if (sv.nr > 0 && d.kb) { uint32_t nr = sv.nr, hdr[4] = {nr, sv.pass, (uint32_t)probes, 0}; std::vector<TInfo> ti(nr); std::vector<uint32_t> ix((size_t)nr * NPR), ok(nr);
              d2h(ti.data(), d.tinfo, nr); d2h(ix.data(), d.idxb, (size_t)nr * NPR); d2h(ok.data(), d.outk, nr);
              fwrite(hdr, 4, 4, dumpf); fwrite(ti.data(), sizeof(TInfo), nr, dumpf); fwrite(ix.data(), 4, (size_t)nr * NPR, dumpf); fwrite(ok.data(), 4, nr, dumpf); dcount++; } }
          Ctl s0; d2h(&s0, d.ctl, 1); if (s0.status == ST_RUN || s0.status == ST_NEED_CHUNK) { prounds++; for (int p = 0; p < 8; p++) { float ms; CK(cudaEventElapsedTime(&ms, pev[p], pev[p + 1])); pacc[p] += ms; } }
        } else {
        for (int i = 0; i < nb; i++) CK(cudaGraphLaunch(gexec, strm));
        CK(cudaStreamSynchronize(strm)); }
        Ctl s; d2h(&s, d.ctl, 1); if (s.status != ST_RUN) break; kc = s; known = true;
      }
    } else {
      void *args[] = { &d };
      CK(cudaLaunchCooperativeKernel((void *)k_coop, grid, BS, args, 0, 0));
      CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    }
#else
    { std::vector<uint64_t> shv(1);
      while (d.ctl->status == ST_RUN) {
        ph_A(d, 0, 1); ph_scan(d, 0, 0, 1, shv.data());
        for (uint32_t l = 0; l < 32; l++) ph_C(d, l, 0, 1);
        if (getenv("ENGINE_VERIFY")) verify_commit(d);
        if (trace) {
          const Ctl &cc = *d.ctl; uint32_t wend = wend_of(d, cc.P, cc.E), fb = cc.firstbad < wend ? cc.firstbad : wend;
          for (uint32_t k = cc.P; k < fb; k++) { uint32_t r = k & d.wm; int32_t tp = d.tpos[k], win = d.fwin[r];
            fprintf(stderr, "T %u %u %d %d %d %d %u %u\n", cc.pass, k, ux(tp), uy(tp), ux(win), uy(win), d.fsc[r], d.perf[r] ? 0u : d.rdraws[r]); }
        }
        ph_D(d, 0, 1); ph_E(d, 0, 1); ph_F_emu(d);
        ph_scan(d, 1, 0, 1, shv.data()); ph_G(d, 0, 1);
        if (d.kb) ph_Hb_emu(d); else ph_H(d, 0, 1);
        if (getenv("ENGINE_VERIFY")) { static int nb_ = 0; const Ctl &cc = *d.ctl;
          for (uint32_t q = 0; q < cc.nr; q++) { uint32_t k = d.rlist[q], r = k & d.wm; uint32_t mn = d.hbest[r]; int mj = -1; uint64_t off = d.offG[k - cc.P2];
            for (int t = 0; t < d.probes; t++) { int32_t cp = d.cpts[d.stream[(off + t) & d.smask]]; uint32_t sm; if (evalr(d, r, ux(cp), uy(cp), 1ull << 40, &sm) && sm < mn) { mn = sm; mj = t; } }
            uint64_t key = d.skey[r]; if ((uint32_t)(key >> 32) != mn && nb_ < 3) { nb_++; fprintf(stderr, "HBAD round %llu slot %u r=%u: key score %u idx %u, unpruned %u at j=%d, off=%llu P2=%u nr=%u q=%u\n", (unsigned long long)cc.rounds, k, r, (uint32_t)(key >> 32), (uint32_t)key, mn, mj, (unsigned long long)off, cc.P2, cc.nr, q); } } }
        ph_I(d, 0, 1);
        if (getenv("ENGINE_VERIFY")) { const Ctl &cc = *d.ctl; static int nb2 = 0;
          for (uint32_t k = cc.P2; k < wend_of(d, cc.P2, cc.E); k++) { uint32_t r = k & d.wm; if (!d.evald[r] || d.perf[r] || !d.rd[r]) continue;
            uint32_t mn = d.hbest[r]; uint64_t off = (uint64_t)d.offused[r];
            for (int t = 0; t < d.probes; t++) { int32_t cp = d.cpts[d.stream[(off + t) & d.smask]]; uint32_t sm; if (evalr(d, r, ux(cp), uy(cp), 1ull << 40, &sm) && sm < mn) mn = sm; }
            uint64_t key = d.skey[r]; if ((uint32_t)(key >> 32) != mn && nb2 < 3) { nb2++; bool ins = false; for (uint32_t q = 0; q < cc.nset; q++) if (d.setlist[q] == k) ins = true;
              fprintf(stderr, "SBAD round %llu slot %u r=%u: key %u unpruned %u off=%llu gend=%llu oP=%llu P2=%u inset=%d kind=%u hbest=%u rnb=%u\n", (unsigned long long)cc.rounds, k, r, (uint32_t)(key >> 32), mn,
                      (unsigned long long)off, (unsigned long long)cc.gend, (unsigned long long)cc.oP, cc.P2, (int)ins, d.kindb[r], d.hbest[r], d.rnb[r]); } } }
        ph_Z(d);
      } }
#endif
    launches++;
    t_kern += now() - c;
    d2h(&cur, d.ctl, 1);
    if (cur.status == ST_BROKEN) {
      fprintf(stderr, "engine7: internal error, stream base %llu != committed draws %llu in round %llu; no output written\n",
              (unsigned long long)cur.oP2, (unsigned long long)cur.draws, (unsigned long long)cur.rounds);
#ifdef USE_CUDA
      pstop.store(true); if (prod.joinable()) prod.join();
#endif
      return 5;
    }
    if (cur.status == ST_DONE) { hc = cur; break; }
  }
#ifdef USE_CUDA
  pstop.store(true); if (prod.joinable()) prod.join();
  if (ptime) { double tot = 0; for (int p = 0; p < 8; p++) tot += pacc[p];
    fprintf(stderr, "PHASETIME rounds=%lld total/round=%.1f us (events between kernels, includes launch gaps; the first node includes the previous round's tail)\n", prounds, 1000.0 * tot / (prounds ? prounds : 1));
    for (int p = 0; p < 8; p++) fprintf(stderr, "PHASETIME  %-10s %7.1f us\n", pname[p], 1000.0 * pacc[p] / (prounds ? prounds : 1)); }
#endif
#ifdef TEST_BASE
  { Ctl z; d2h(&z, d.ctl, 1); int64_t D = (int64_t)z.bad[4];
    if (z.bad[0]) fprintf(stderr, "BASE broke in round %llu, relative to the true base %lld: oP2 cached %lld, oP2 uncached %lld, oP %lld, offB[P2-P] %lld, offB[0] %lld, gend %lld; targets committed %llu\n",
      (unsigned long long)z.bad[1], (long long)D, (long long)z.bad[2] - D, (long long)z.bad[3] - D, (long long)z.bad[5] - D, (long long)z.bad[6] - D, (long long)z.bad[9] - D, (long long)z.bad[7] - D, (unsigned long long)z.bad[8]);
    else fprintf(stderr, "BASE held in all rounds\n"); }
#endif
#ifdef TEST_LOG
  if (getenv("ENGINE_LOG")) { std::vector<uint32_t> h(4 * lt); d2h(h.data(), d.clog, 4 * lt); FILE *f = fopen(getenv("ENGINE_LOG"), "wb"); fwrite(h.data(), 4, 4 * lt, f); fclose(f);
    for (int i = 0; i < o.npass; i++) fprintf(stderr, "LOG pass %d base %llu n %d\n", i, (unsigned long long)d.lbase[i], o.passN[i]); }
#endif
#ifdef TEST_CHECK_LATE
  { Ctl zc; d2h(&zc, d.ctl, 1); fprintf(stderr, "LATE heur-wrong=%llu heur-stale=%llu score-mem-wrong=%llu\n", (unsigned long long)zc.stale[2], (unsigned long long)zc.stale[3], (unsigned long long)zc.stale[0]); }
#endif
#ifdef TEST_CHECK_HEUR
  { Ctl zc; d2h(&zc, d.ctl, 1); fprintf(stderr, "HEUR heur-wrong=%llu heur-stale=%llu\n", (unsigned long long)zc.stale[2], (unsigned long long)zc.stale[3]); }
#endif
#ifdef TEST_COUNT_STALE
  { Ctl zc; d2h(&zc, d.ctl, 1); fprintf(stderr, "STALE offB-scan=%llu offG-scan=%llu\n", (unsigned long long)zc.stale[0], (unsigned long long)zc.stale[1]); }
#endif
  double tD0 = now();
  std::vector<int32_t> svh(o.N); d2h(svh.data(), d.sv, (size_t)o.N);
  uint32_t *ot = (uint32_t *)malloc(4 * pixels);
  memcpy(ot, o.timg, 4 * pixels);
  for (int i = 0; i < o.N; i++) if (svh[i] >= 0) ot[(size_t)uy(o.tpos[i]) * W + ux(o.tpos[i])] = o.cpix[(size_t)uy(svh[i]) * W + ux(svh[i])] & 0xffffffu;
  double tD1 = now();
  double seconds = tD1 - Tw0;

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
    "stages: cuda_init=%.3f prep_total=%.3f (offsets_sort=%.3f order=%.3f plan=%.3f other=%.3f) device_setup=%.3f (gpu_plan=%.3f) rng=%.3f upload=%.3f kernel=%.3f download=%.3f pre_run=%.3f prep_threads=%d\n",
    t_init, T1 - T0, o.t_offsets, o.t_order, o.t_plan, (T1 - T0) - o.t_offsets - o.t_order - o.t_plan, tU1 - tU0, t_gplan, t_rng + t_rng_init, t_up, t_kern, tD1 - tD0, tU1 - Tw0, o.nthreads);
  fprintf(stderr,
    "v3 window=%d driver=%s rounds=%llu committed=%llu first_evals=%llu redoH=%llu redoR=%llu heur_perfect_evals=%llu draws=%llu launches=%d passes_run=%u\n",
    Wn, queued ? "queue" : "coop", (unsigned long long)hc.rounds, (unsigned long long)hc.committed, (unsigned long long)hc.firstEv,
    (unsigned long long)hc.redoH, (unsigned long long)hc.redoR, (unsigned long long)hc.perfectEv, (unsigned long long)hc.draws, launches, hc.pass + 1);
  return 0;
}

/* NOTES
 - Exactness: a target is committed only when (1) the sources of all its neighbours at evaluation equal the true current
   ones (sv of earlier targets, old of later ones, context), (2) every R-map skip decision of the heuristic phase (stale
   recentProberMap entry == own index and no earlier marker) equals the true one, and (3) for non-perfect targets the stream
   offset used by the random phase equals the true prefix sum of draws.  Commit is in index order over the maximal consistent
   prefix, so committed state is the sequential state.  The R-map is exact because marks of committed targets are applied
   last-writer-wins (atomicMax of target index + 1 in a scratch map) and skip decisions read the live map plus the first-marker
   table of the evaluated, uncommitted window targets.  Winner = lexicographic min (score, order), heuristic first, key atomicMin.
 - Speculation never crosses a pass boundary; the early stop test runs only when a pass is fully committed.
*/
