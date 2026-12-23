/* Host preparation (C, links the original lib/): problem load, target order, sorted offsets, metric table,
   neighbour/round plan, and the GLib random stream.  Used by both engine builds. */
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct PrepOut {
  int W, H, N, ncorp, patch, probes, maxslots;
  int npass, passN[6];
  uint32_t *cpix;      /* W*H: r | g<<8 | b<<16 | mask<<24 (corpus map) */
  uint32_t *timg;      /* W*H: r | g<<8 | b<<16 (target map after prepareTargetPixels; target pixels black) */
  int32_t *tpos;       /* N: ordered targets, x | y<<16 */
  int32_t *cpts;       /* ncorp: corpus points, x | y<<16, raster order */
  uint16_t metric[512];
  int32_t *nb[2];      /* [type] N*patch neighbour positions (x|y<<16), self first; type0 = pass 1, type1 = later passes */
  int32_t *nj[2];      /* [type] N*patch: target index of the neighbour (or -1 for context) */
  uint8_t *nc[2];     /* [type] N neighbour counts */
  int32_t *rend[2];    /* [type] N: exclusive end index of the round containing target i */
  int rounds[2];       /* host-planned rounds per pass type */
  double t_load, t_prep, t_order, t_offsets, t_plan; /* seconds */
  void *priv;
} PrepOut;

/* Returns 0 on success.  rgb: W*H*3, tmask/cmask: W*H (255/0). */
int prep_run(int W, int H, const uint8_t *rgb, const uint8_t *tmask, const uint8_t *cmask,
             int patch, int probes, int maxslots, PrepOut *o);
/* Next n accepted values of g_rand_int_range(prng, 0, ncorp), sequentially (continues after the order shuffle). */
void rng_fill(PrepOut *o, uint32_t *dst, uint64_t n);
void rng_state(PrepOut *o, uint32_t *mt, uint32_t *mti);
void rng_peek(PrepOut *o, uint32_t *dst, uint64_t n);
void prep_free(PrepOut *o);
#ifdef __cplusplus
}
#endif
