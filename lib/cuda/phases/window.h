#pragma once
/* Phases A and B: the speculative window, the guessed number of draws per target, and their prefix sum (stream offsets). */
#include "../core/atomics.h"
#include "../core/state.h"

/* source of neighbour j (-1: it has none) as target k sees it: already updated if j comes before k in this pass */
HD static inline int32_t src_of(const Dev &d, int32_t j, uint32_t k)
{
  return j < 0 ? -1 : ((uint32_t)j < k ? d.sv[j] : d.old[j]);
}

HD static inline uint32_t wend_of(const Dev &d, uint32_t P, uint32_t E) { uint32_t e = P + (uint32_t)d.Wn; return e < E ? e : E; }
/* draws_of also runs in the last block of kernel F, right after other blocks wrote the values: uncached loads keep the guesses fresh.
   A stale value would only cost a redo, never change the output. */
#define VQ volatile const
HD static inline uint32_t draws_of(const Dev &d, uint32_t k)   /* actual draws if evaluated and random phase done, else prediction */
{
  const uint32_t r = k & d.wm;
  if (*(VQ uint8_t *)&d.evald[r]) {
    if (*(VQ uint8_t *)&d.perf[r]) return 0;
    return *(VQ uint8_t *)&d.rd[r] ? *(VQ uint32_t *)&d.rdraws[r] : (uint32_t)d.probes; }
  if (*(VQ uint8_t *)&d.pdeps[r] != 255) return *(VQ uint8_t *)&d.pperf[r] ? 0u : (uint32_t)d.probes;     /* stale-heuristic prediction */
  return d.lastDraws[k];
}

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

#ifdef TEST_BAD_GUESS   /* fault injection: some guesses are wrong on purpose; costs rounds, must not change the output */
HD static inline uint32_t guess_of(const Dev &d, uint32_t k, int which, uint32_t salt)
{
  uint32_t v = draws_of(d, k); if (which == 0) return v;
  uint32_t h = (k * 2654435761u) ^ (d.ctl->rounds * 40503u) ^ (TEST_BAD_GUESS == 2 ? salt * 977u : 0u); h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
  return (h & 63) == 0 ? (v ? 0u : (uint32_t)d.probes) : v;
}
#else
#define guess_of(d, k, which, salt) draws_of(d, k)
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
#if defined(__CUDA_ARCH__) && !defined(TEST_BAD_GUESS)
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
