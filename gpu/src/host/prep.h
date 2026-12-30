/* Host preparation (C, links the original lib/): problem load, target order, sorted offsets, metric table,
   neighbour/round plan, and the GLib random stream.  Used by both engine builds. */
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct PrepOut {
  int W, H, N, ncorp, patch, probes;
  int npass, passN[6];
  uint32_t *cpix;      /* W*H: r | g<<8 | b<<16 | mask<<24 (corpus map) */
  uint32_t *timg;      /* W*H: r | g<<8 | b<<16 (target map after prepareTargetPixels; target pixels black) */
  int32_t *tpos;       /* N: ordered targets, x | y<<16 */
  int32_t *cpts;       /* ncorp: corpus points, x | y<<16, raster order */
  uint16_t metric[512];
  int32_t *nb[2];      /* [type] N*patch neighbour positions (x|y<<16), self first; type0 = pass 1, type1 = later passes */
  int32_t *nj[2];      /* [type] N*patch: target index of the neighbour (or -1 for context) */
  uint8_t *nc[2];     /* [type] N neighbour counts */
  double t_order, t_offsets, t_plan; /* seconds */
  void *priv;
  uint8_t *hv0;        /* W*H: 1 = context pixel that has a value from the start (not target, not transparent) */
  uint32_t hist[768];  /* corpus colour histogram (mask==255): r[256], g[256], b[256] */
  uint64_t histn;      /* number of corpus pixels counted */
  int nthreads;        /* host threads used by preparation */
} PrepOut;

/* Reads the masks and colours, builds the maps, the corpus list and the metric table, and orders the targets.
   rgb: W*H*3, tmask/cmask: W*H (255/0).  Returns 0 on success.
   want_plan=0 leaves nb/nj/nc NULL: the caller plans on the GPU.
   after_pack (optional) is called once everything except tpos is final, so device setup can overlap with the ordering. */
int prep_run(int W, int H, const uint8_t *rgb, const uint8_t *tmask, const uint8_t *cmask,
             int patch, int probes, int want_plan, PrepOut *o,
             void (*after_pack)(PrepOut *, void *), void *ctx);
/* The sorted neighbour offsets up to radius R as interleaved x,y pairs (malloc'd, caller frees); *complete=1 when it is the whole list. */
int prep_offsets(const PrepOut *o, long R, int32_t **xy, int *K, int *complete);
long prep_initial_radius(void);
/* Next n accepted values of g_rand_int_range(prng, 0, ncorp), continuing after the target ordering. */
void rng_fill(PrepOut *o, uint32_t *dst, uint64_t n);
/* The generator state at that point, for the GPU stream. */
void rng_state(PrepOut *o, uint32_t *mt, uint32_t *mti);
/* As rng_fill, on a copy: the generator does not advance. */
void rng_peek(PrepOut *o, uint32_t *dst, uint64_t n);
void prep_free(PrepOut *o);
#ifdef __cplusplus
}
#endif
