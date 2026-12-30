#pragma once
/* Patch scores: a neighbour outside the image or the corpus costs the maximum, neighbour 0 (the target itself) has no colour cost. */
#include "../core/atomics.h"
#include "../core/state.h"

/* colour difference of two packed pixels */
HD static inline uint32_t color_cost(const Dev &d, uint32_t t, uint32_t c)
{
  return (uint32_t)d.metric[256 + (int)(t & 255) - (int)(c & 255)] + d.metric[256 + (int)((t >> 8) & 255) - (int)((c >> 8) & 255)]
       + d.metric[256 + (int)((t >> 16) & 255) - (int)((c >> 16) & 255)];
}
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
  return color_cost(d, t, c);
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
  return color_cost(d, t, c);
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
