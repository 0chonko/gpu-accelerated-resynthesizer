#pragma once
/* Data format and scoring of one batch of random probes, shared by the probe kernels and the CPU emulation.
   A result key is (score << JB) | probe number, so the smallest key is the best score with ties going to the first probe, as on the CPU. */
#include "platform.h"
typedef uint32_t u32;
enum { NPR = 500, JB = 10 };                 /* most probes per target in this format; bits of the probe number */
static const u32 KEY_NONE = 0xFFFFFFFFu;     /* no probe beat the best neighbour candidate */
static const u32 INIT_CAP = (1u << 22) - 1;  /* the largest sum is 15 * 196605 < 2^22, so capping the start value keeps "score < start" exact */

/* one target: start bound and its neighbours (the target itself dropped) */
struct TInfo { u32 init_key; int nb; int16_t ox[16], oy[16]; u32 col[16]; };

template <class M> HD inline u32 nbcost(const M &m, u32 cp, u32 col) {
  if (!(cp >> 24)) return OUT_OF_CORPUS_COST;
  int d0 = (int)(col & 255) - (int)(cp & 255);
  int d1 = (int)((col >> 8) & 255) - (int)((cp >> 8) & 255);
  int d2 = (int)((col >> 16) & 255) - (int)((cp >> 16) & 255);
  return m(d0 < 0 ? -d0 : d0) + m(d1 < 0 ? -d1 : d1) + m(d2 < 0 ? -d2 : d2);
}
/* Scores neighbours k0..k1-1 of probe j at (px,py); false as soon as (sum, j) reaches the bound. Exact, because (sum, j) only grows
   and the bound is always the start value or the key of a real probe: a rejected probe can never be the smallest key. */
template <class F, class M, class B>
HD inline bool probe_range(const F &f, const M &m, const TInfo &in, int px, int py, int k0, int k1, u32 &sum, u32 j, B &bd) {
  for (int k = k0; k < k1; k++) {
    sum += nbcost(m, f(px + in.ox[k], py + in.oy[k]), in.col[k]);
    if (((sum << JB) | j) >= bd.get()) return false;
  }
  return true;
}
