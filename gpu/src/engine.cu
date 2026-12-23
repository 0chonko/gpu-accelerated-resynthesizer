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
  uint32_t pass, cur, n, limit, partial, prevEnd, betters;
  uint32_t nnp, nwork, nextw;
  uint64_t sbase, cbase;              /* absolute stream index of next unconsumed draw / of stream[0] */
  uint64_t rounds, truncStale, truncPartial, heurPerfect, committed, draws;
};

struct Dev {
  int W, H, N, ncorp, P, probes, npass, maxs;
  int passN[6];
  uint64_t chunk;
  const uint32_t *cpix;
  uint32_t *timg;
  int32_t *src;
  uint32_t *rprob, *scratch;
  const int32_t *cpts, *tpos;
  const int32_t *nb[2]; const uint8_t *nc[2]; const int32_t *rend[2];
  const uint32_t *stream;
  const float *wtab;   /* [3][256] expected cost of a neighbour channel value against the corpus (ordering only) */
  /* slot arrays */
  uint32_t *s_pix; int32_t *s_off, *s_src, *s_cand, *s_marks;
  uint32_t *s_tidx, *s_mtid, *s_hbest; int32_t *s_hpt; uint8_t *s_cnt, *s_hperf, *s_nm, *s_changed;
  int32_t *s_tpos;
  uint32_t *s_rpix; int32_t *s_roff; uint8_t *s_rnb;   /* random-probe neighbour copy: self dropped, optionally reordered */
  uint64_t *s_key; uint64_t *s_offs; uint32_t *s_np;
  Ctl *ctl;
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

/* ---------------- phases ---------------- */

/* P1: apply the previous round's recentProber marks (last writer wins), then gather neighbours. */
HD static void ph_gather(const Dev &d, uint32_t lane, uint32_t nl)
{
  const Ctl &c = *d.ctl; const int P = d.P, W = d.W, H = d.H;
  const uint32_t prevEnd = c.prevEnd;
  for (uint64_t w = lane; w < (uint64_t)prevEnd * P; w += nl) {
    uint32_t s = (uint32_t)(w / P), m = (uint32_t)(w % P);
    if (m < d.s_nm[s]) {
      int32_t cp = d.s_marks[(size_t)s * P + m];
      size_t ci = (size_t)uy(cp) * W + ux(cp);
      uint32_t tid = d.s_mtid[s];
      if (d.scratch[ci] == tid + 1) { d.rprob[ci] = tid; d.scratch[ci] = 0; }
    }
  }
  const int type = c.pass ? 1 : 0;
  for (uint64_t w = lane; w < (uint64_t)c.n * P; w += nl) {
    uint32_t s = (uint32_t)(w / P); int i = (int)(w % P);
    uint32_t tidx = c.cur + s;
    uint32_t cnt = d.nc[type][tidx];
    size_t k = (size_t)s * P + i;
    if (i == 0) { d.s_tidx[s] = tidx; d.s_cnt[s] = (uint8_t)cnt; d.s_tpos[s] = d.tpos[tidx]; }
    if ((uint32_t)i >= cnt) continue;
    int32_t tp = d.tpos[tidx];
    int32_t np = d.nb[type][(size_t)tidx * P + i];
    size_t ni = (size_t)uy(np) * W + ux(np);
    int dx = ux(np) - ux(tp), dy = uy(np) - uy(tp);
    d.s_pix[k] = d.timg[ni];
    d.s_off[k] = (int32_t)(((uint32_t)dx & 0xffff) | ((uint32_t)dy << 16));
    int32_t sp = d.src[ni];
    d.s_src[k] = sp;
    int32_t cand = -1;
    if (sp != -1) {
      int cx = ux(sp) - dx, cy = uy(sp) - dy;
      if (cx >= 0 && cy >= 0 && cx < W && cy < H && (d.cpix[(size_t)cy * W + cx] >> 24) == 255) cand = pk(cx, cy);
    }
    d.s_cand[k] = cand;
  }
}

/* P2: a candidate whose recentProber entry equals this target's index (stale own entry) is only read correctly
   if no earlier target of the round could have overwritten it; otherwise cut the round before this target. */
HD static void ph_stale(const Dev &d, uint32_t lane, uint32_t nl)
{
  Ctl &c = *d.ctl; const int P = d.P, W = d.W;
  for (uint64_t w = lane; w < (uint64_t)c.n * P; w += nl) {
    uint32_t s = (uint32_t)(w / P); int i = (int)(w % P);
    if ((uint32_t)i >= d.s_cnt[s]) continue;
    int32_t cp = d.s_cand[(size_t)s * P + i];
    if (cp < 0) continue;
    if (d.rprob[(size_t)uy(cp) * W + ux(cp)] != d.s_tidx[s]) continue;
    bool hit = false;
    for (uint32_t s2 = 0; s2 < s && !hit; s2++) {
      uint32_t c2 = d.s_cnt[s2];
      for (uint32_t i2 = 0; i2 < c2; i2++) if (d.s_cand[(size_t)s2 * P + i2] == cp) { hit = true; break; }
    }
    if (hit) a_min32(&c.limit, s);
  }
}

/* P3: heuristic phase, one slot per lane, sequential over neighbours (strict <, stop on perfect). */
HD static void ph_heur(const Dev &d, const uint16_t *metric, uint32_t lane, uint32_t nl)
{
  const Ctl &c = *d.ctl; const int P = d.P, W = d.W;
  for (uint32_t s = lane; s < c.limit; s += nl) {
    uint32_t best = INF32, cnt = d.s_cnt[s], tidx = d.s_tidx[s], nm = 0;
    int32_t bestpt = -1; bool perf = false;
    int32_t *marks = d.s_marks + (size_t)s * P;
    for (uint32_t i = 0; i < cnt && best != 0; i++) {
      int32_t cp = d.s_cand[(size_t)s * P + i];       /* -1 if no source, clipped or masked */
      if (cp < 0) continue;
      if (d.rprob[(size_t)uy(cp) * W + ux(cp)] == tidx) continue;
      bool own = false;
      for (uint32_t m = 0; m < nm; m++) if (marks[m] == cp) { own = true; break; }
      if (own) continue;
      uint32_t sum;
      if (eval(d, metric, s, ux(cp), uy(cp), (uint64_t)best, &sum)) {
        best = sum; bestpt = cp;
        if (sum == 0) { perf = true; break; }
      }
      marks[nm++] = cp;
    }
    d.s_hbest[s] = best; d.s_hpt[s] = bestpt; d.s_hperf[s] = perf; d.s_nm[s] = (uint8_t)nm;
    d.s_key[s] = ((uint64_t)best << 32);
    if (!perf) {                                       /* neighbour copy for the random probes */
      uint32_t n = 0; float w[64]; int32_t ord[64];
      for (uint32_t i = 1; i < cnt; i++) {
        uint32_t t = d.s_pix[(size_t)s * P + i];
        w[n] = d.wtab[t & 255] + d.wtab[256 + ((t >> 8) & 255)] + d.wtab[512 + ((t >> 16) & 255)];
        ord[n] = (int32_t)i; n++;
      }
#if PROBE_ORDER
      for (uint32_t a = 1; a < n; a++) {             /* stable insertion sort, descending weight */
        float wa = w[a]; int32_t oa = ord[a]; int b = (int)a - 1;
        while (b >= 0 && w[b] < wa) { w[b + 1] = w[b]; ord[b + 1] = ord[b]; b--; }
        w[b + 1] = wa; ord[b + 1] = oa;
      }
#endif
      for (uint32_t k = 0; k < n; k++) {
        d.s_rpix[(size_t)s * P + k] = d.s_pix[(size_t)s * P + ord[k]];
        d.s_roff[(size_t)s * P + k] = d.s_off[(size_t)s * P + ord[k]];
      }
      d.s_rnb[s] = (uint8_t)n;
    }
  }
}

/* P4: prefix sum of draw counts over slots that need random probes (lane 0 only; <= maxs slots). */
HD static void ph_prefix(const Dev &d, uint32_t lane)
{
  if (lane) return;
  Ctl &c = *d.ctl;
  uint64_t cum = c.sbase; uint32_t nnp = 0;
  for (uint32_t s = 0; s < c.limit; s++) {
    d.s_offs[s] = cum;
    if (!d.s_hperf[s]) { cum += d.probes; d.s_np[nnp++] = s; }
  }
  c.nnp = nnp; c.nwork = nnp * (uint32_t)d.probes; c.nextw = 0;
}

/* P5: random probes of all slots over all lanes. Packed 64-bit key (score, probe index+1), atomicMin.
   The bound is read once per probe (a tighter shared bound saves only 4-6%). */
#if !PROBE_REFILL
HD static void ph_probe(const Dev &d, const uint16_t *metric, uint32_t lane, uint32_t nl)
{
  Ctl &c = *d.ctl; const uint32_t Pr = d.probes;
  for (uint64_t w = lane; w < c.nwork; w += nl) {
    uint32_t k = (uint32_t)(w / Pr), j = (uint32_t)(w % Pr);
    uint32_t s = d.s_np[k];
    uint32_t v = d.stream[d.s_offs[s] + j - c.cbase];
    int32_t cp = d.cpts[v];
    uint64_t bk = ld64(&d.s_key[s]);
    uint64_t bs = bk >> 32; uint32_t bi = (uint32_t)bk;
    uint64_t thr = bs + (j + 1 < bi ? 1u : 0u);
    uint32_t sum;
    if (evalr(d, metric, s, ux(cp), uy(cp), thr, &sum)) {
      a_min64(&d.s_key[s], ((uint64_t)sum << 32) | (j + 1));
      if (sum == 0 && j + 1 < Pr) a_min32(&c.partial, s);
    }
  }
}
#else
/* K2: lane state machine: one neighbour per iteration, refill from a shared counter. */
HD static void ph_probe(const Dev &d, const uint16_t *metric, uint32_t lane, uint32_t nl)
{
  (void)nl;
  Ctl &c = *d.ctl; const uint32_t Pr = d.probes;
  bool act = false; uint32_t s = 0, j = 0, k = 0, nb = 0, sum = 0; int px = 0, py = 0; uint64_t thr = 0;
  (void)lane;
  for (;;) {
    if (!act) {
      uint32_t w = a_add32(&c.nextw, 1);
      if (w >= c.nwork) break;
      uint32_t kk = w / Pr; j = w % Pr; s = d.s_np[kk];
      int32_t cp = d.cpts[d.stream[d.s_offs[s] + j - c.cbase]];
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

HD static inline uint32_t round_end(const Ctl &c) { uint32_t e = c.limit; if (c.partial < e) e = c.partial + 1; return e; }

/* P6: commit pixels, sources; marks go to scratch with atomic max (applied in the next gather). */
HD static void ph_commit(const Dev &d, uint32_t lane, uint32_t nl)
{
  const Ctl &c = *d.ctl; const int P = d.P, W = d.W;
  const uint32_t end = round_end(c);
  for (uint32_t s = lane; s < end; s += nl) {
    uint32_t tid = d.s_tidx[s];
    d.s_mtid[s] = tid;
    for (uint32_t m = 0; m < d.s_nm[s]; m++) {
      int32_t cp = d.s_marks[(size_t)s * P + m];
      a_max32(&d.scratch[(size_t)uy(cp) * W + ux(cp)], tid + 1);
    }
    uint64_t key = d.s_key[s];
    uint32_t idx = (uint32_t)key; uint32_t sc = (uint32_t)(key >> 32);
    uint8_t changed = 0;
    if (!(sc == INF32 && idx == 0)) {                 /* at least one probe completed */
      int32_t win = idx ? d.cpts[d.stream[d.s_offs[s] + idx - 1 - c.cbase]] : d.s_hpt[s];
      int32_t tp = d.s_tpos[s];
      size_t ti = (size_t)uy(tp) * W + ux(tp);
      if (d.src[ti] != win) {
        changed = 1;
        d.timg[ti] = d.cpix[(size_t)uy(win) * W + ux(win)] & 0xffffffu;
        d.src[ti] = win;
      }
    }
    d.s_changed[s] = changed;
  }
}

/* P7: lane 0 advances the schedule: stream offset, pass logic, next round size, chunk check. */
HD static void ph_advance(const Dev &d, uint32_t lane)
{
  if (lane) return;
  Ctl &c = *d.ctl;
  const uint32_t end = round_end(c);
  c.rounds++; c.committed += end;
  if (c.limit < c.n) c.truncStale++;
  if (end < c.limit) c.truncPartial++;
  uint64_t dr = 0; uint32_t bet = 0;
  for (uint32_t s = 0; s < end; s++) {
    if (d.s_hperf[s]) { c.heurPerfect++; }
    else {
      uint64_t key = d.s_key[s]; uint32_t idx = (uint32_t)key, sc = (uint32_t)(key >> 32);
      dr += (sc == 0 && idx > 0) ? idx : (uint32_t)d.probes;
    }
    bet += d.s_changed[s];
#ifdef EMU
    if (getenv("ENGINE_TRACE")) {
      uint64_t key = d.s_key[s]; uint32_t idx = (uint32_t)key;
      int32_t win = idx ? d.cpts[d.stream[d.s_offs[s] + idx - 1 - c.cbase]] : d.s_hpt[s];
      int32_t tp = d.s_tpos[s];
      fprintf(stderr, "T %u %u %d %d %d %d %u %u\n", c.pass, d.s_tidx[s], ux(tp), uy(tp), ux(win), uy(win), (uint32_t)(key >> 32),
              d.s_hperf[s] ? 0u : ((((uint32_t)(key >> 32)) == 0 && idx > 0) ? idx : (uint32_t)d.probes));
    }
#endif
  }
  c.sbase += dr; c.draws += dr; c.betters += bet;
  c.prevEnd = end;
  c.cur += end;
  if (c.cur >= (uint32_t)d.passN[c.pass]) {
    /* same expression as refiner.h: (float) betters / targetPoints->len < IMAGE_SYNTH_TERMINATE_FRACTION */
    float frac = (float)c.betters / (uint32_t)d.N;
    if (frac < 0.1 || c.pass + 1 >= (uint32_t)d.npass) { c.status = ST_DONE; return; }
    c.pass++; c.cur = 0; c.betters = 0;
  }
  const int type = c.pass ? 1 : 0;
  uint32_t e = (uint32_t)d.rend[type][c.cur];
  if (e > (uint32_t)d.passN[c.pass]) e = (uint32_t)d.passN[c.pass];
  c.n = e - c.cur; c.limit = c.n; c.partial = INF32;
  if ((uint64_t)c.n * d.probes > c.cbase + d.chunk - c.sbase) c.status = ST_NEED_CHUNK;
}

#ifdef USE_CUDA
__global__ void k_engine(Dev d, const uint16_t *metric_g)
{
  __shared__ uint16_t sm[512];
  for (int i = threadIdx.x; i < 512; i += blockDim.x) sm[i] = metric_g[i];
  __syncthreads();
  cg::grid_group g = cg::this_grid();
  const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x, nl = gridDim.x * blockDim.x;
  while (true) {
    ph_gather(d, lane, nl);              g.sync();
    ph_stale(d, lane, nl);               g.sync();
    ph_heur(d, sm, lane, nl);            g.sync();
    ph_prefix(d, lane);                  g.sync();
    ph_probe(d, sm, lane, nl);           g.sync();
    ph_commit(d, lane, nl);              g.sync();
    ph_advance(d, lane);                 g.sync();
    if (*(volatile uint32_t *)&d.ctl->status != ST_RUN) break;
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
  int maxs = getenv("ENGINE_MAXSLOTS") ? atoi(getenv("ENGINE_MAXSLOTS")) : 256;
  uint64_t chunk = getenv("ENGINE_CHUNK") ? strtoull(getenv("ENGINE_CHUNK"), 0, 10) : (24ull << 20);
  if (chunk < (uint64_t)maxs * probes) chunk = (uint64_t)maxs * probes;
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
    if (chunk > ub) chunk = ub; }                       /* never generate more than any run could draw */
  double tU0 = now();
  Dev d; memset(&d, 0, sizeof d);
  d.W = W; d.H = H; d.N = o.N; d.ncorp = o.ncorp; d.P = patch; d.probes = probes; d.npass = o.npass; d.maxs = maxs; d.chunk = chunk;
  for (int i = 0; i < 6; i++) d.passN[i] = o.passN[i];
  d.cpix = dup(o.cpix, pixels); d.timg = dup(o.timg, pixels);
  { int32_t *s0 = (int32_t *)malloc(4 * pixels); memset(s0, 0xff, 4 * pixels); d.src = dup(s0, pixels); free(s0);
    uint32_t *r0 = (uint32_t *)malloc(4 * pixels); memset(r0, 0xff, 4 * pixels); d.rprob = dup(r0, pixels); free(r0); }
  d.scratch = dalloc<uint32_t>(pixels);
  d.cpts = dup(o.cpts, o.ncorp); d.tpos = dup(o.tpos, o.N);
  for (int t = 0; t < 2; t++) { d.nb[t] = dup(o.nb[t], (size_t)o.N * patch); d.nc[t] = dup(o.nc[t], o.N); d.rend[t] = dup(o.rend[t], o.N); }
  uint32_t *stream = dalloc<uint32_t>(chunk, false); d.stream = stream;
  size_t ns = (size_t)maxs * patch;
  d.s_pix = dalloc<uint32_t>(ns); d.s_off = dalloc<int32_t>(ns); d.s_src = dalloc<int32_t>(ns); d.s_cand = dalloc<int32_t>(ns);
  d.s_marks = dalloc<int32_t>(ns);
  d.s_tidx = dalloc<uint32_t>(maxs); d.s_mtid = dalloc<uint32_t>(maxs); d.s_hbest = dalloc<uint32_t>(maxs); d.s_hpt = dalloc<int32_t>(maxs); d.s_tpos = dalloc<int32_t>(maxs);
  d.s_cnt = dalloc<uint8_t>(maxs); d.s_hperf = dalloc<uint8_t>(maxs); d.s_nm = dalloc<uint8_t>(maxs); d.s_changed = dalloc<uint8_t>(maxs);
  d.s_rpix = dalloc<uint32_t>(ns); d.s_roff = dalloc<int32_t>(ns); d.s_rnb = dalloc<uint8_t>(maxs);
  { /* ordering weights: expected metric cost of channel value v against the corpus colour histogram */
    double *hist = (double *)calloc(3 * 256, sizeof(double)); double nn = 0;
    for (size_t i = 0; i < pixels; i++) { uint32_t p = o.cpix[i]; if ((p >> 24) == 255) { hist[p & 255]++; hist[256 + ((p >> 8) & 255)]++; hist[512 + ((p >> 16) & 255)]++; nn++; } }
    float *wt = (float *)malloc(3 * 256 * sizeof(float));
    for (int ch = 0; ch < 3; ch++) for (int v = 0; v < 256; v++) { double e = 0; for (int u = 0; u < 256; u++) e += hist[ch * 256 + u] * o.metric[256 + v - u]; wt[ch * 256 + v] = (float)(e / (nn > 0 ? nn : 1)); }
    d.wtab = dup(wt, 768); free(wt); free(hist); }
  d.s_key = dalloc<uint64_t>(maxs); d.s_offs = dalloc<uint64_t>(maxs); d.s_np = dalloc<uint32_t>(maxs);
  d.ctl = dalloc<Ctl>(1);
  uint16_t *metric_d = dup(o.metric, 512);
  Ctl hc; memset(&hc, 0, sizeof hc);
  hc.status = ST_RUN; hc.pass = 0; hc.cur = 0;
  { uint32_t e = (uint32_t)o.rend[0][0]; if (e > (uint32_t)o.passN[0]) e = (uint32_t)o.passN[0];
    hc.n = e; hc.limit = e; hc.partial = INF32; }
  hc.sbase = 0; hc.cbase = 0;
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

  /* ---- run, refilling the random stream in chunks ---- */
  double t_rng = 0, t_up = 0, t_kern = 0;
  uint32_t *hstream = (uint32_t *)malloc(sizeof(uint32_t) * chunk);
  uint64_t gen_end = 0;   /* absolute index one past the last generated value; hstream holds [hbase, gen_end) */
  uint64_t hbase = 0;
  int launches = 0;
  while (true) {
    Ctl cur;
    d2h(&cur, d.ctl, 1);
    /* ensure stream covers [sbase, sbase+chunk) */
    uint64_t want_base = cur.sbase;
    double a = now();
    if (launches == 0 || want_base != hbase) {
      uint64_t keep = gen_end > want_base ? gen_end - want_base : 0;
      if (keep) memmove(hstream, hstream + (want_base - hbase), sizeof(uint32_t) * keep);
      hbase = want_base;
      rng_fill(&o, hstream + keep, chunk - keep);
      gen_end = hbase + chunk;
    }
    double b = now(); t_rng += b - a;
#ifdef USE_CUDA
    CK(cudaMemcpy(stream, hstream, sizeof(uint32_t) * chunk, cudaMemcpyHostToDevice));
#else
    memcpy(stream, hstream, sizeof(uint32_t) * chunk);
#endif
    cur.cbase = hbase; cur.status = ST_RUN;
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
      for (uint32_t l = 0; l < nlanes; l++) ph_gather(d, l, nlanes);
      for (uint32_t l = 0; l < nlanes; l++) ph_stale(d, l, nlanes);
      for (uint32_t l = 0; l < nlanes; l++) ph_heur(d, metric_d, l, nlanes);
      for (uint32_t l = 0; l < nlanes; l++) ph_prefix(d, l);
      for (uint32_t l = 0; l < nlanes; l++) ph_probe(d, metric_d, l, nlanes);
      for (uint32_t l = 0; l < nlanes; l++) ph_commit(d, l, nlanes);
      for (uint32_t l = 0; l < nlanes; l++) ph_advance(d, l);
      if (d.ctl->status != ST_RUN) break;
    }
#endif
    launches++;
    t_kern += now() - c;
    d2h(&cur, d.ctl, 1);
    if (cur.status == ST_DONE) { hc = cur; break; }
  }
  double tD0 = now();
  uint32_t *ot = (uint32_t *)malloc(4 * pixels);
  d2h(ot, d.timg, pixels);
  double tD1 = now();
  double seconds = t_init + (T1 - T0) + (tU1 - tU0) + t_rng + t_up + t_kern + (tD1 - tD0);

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
    t_init, T1 - T0, o.t_offsets, o.t_order, o.t_plan, (T1 - T0) - o.t_offsets - o.t_order - o.t_plan, tU1 - tU0, t_rng, t_up, t_kern, tD1 - tD0);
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
