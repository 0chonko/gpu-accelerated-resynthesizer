/* Host preparation. Compiled together with lib/engine.c (included below) so the original
   prepareTargetPoints / prepareCorpusPoints / prepareSortedOffsets / quantizeMetricFuncs /
   orderTargetPoints / GRand code is used verbatim. */
#include "engine.c"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "prep.h"

void store_betterment_stats(tBettermentKind kind) { (void)kind; }
void reset_color_change(void) {}
void integrate_color_change(Coordinates p, TFormatIndices *i, Map *t, Map *c, Coordinates b)
{ (void)p; (void)i; (void)t; (void)c; (void)b; }
void print_pass_stats(gint pass, gint targets, gint improved) { (void)pass; (void)targets; (void)improved; }
void print_processor_time(void) {}

typedef struct { GRand *prng; guint ncorp; } Priv;

/* Bounded offsets: all (x,y) with x^2+y^2 <= R2 in the same domain as createSortedOffsetsInput, ordered by
   (distance^2 ascending, original raster index DESCENDING).  Why this equals the GLib order: lessCartesian returns -1 or 1
   (never 0), so in GLib's merge a tie takes the element of the right run first; by induction over the merge tree
   (contiguous index ranges) equal-distance elements come out in descending original index.  All elements with smaller
   distance precede a class, so a prefix made of whole classes is identical to the prefix of the full sort.
   Verified at run time on request (ENGINE_CHECK_OFFSETS=1) against the real g_array_sort. */
static int cmp_bounded(const void *pa, const void *pb)
{
  const long long *a = pa, *b = pb;               /* {d2, idx, x, y} */
  if (a[0] != b[0]) return a[0] < b[0] ? -1 : 1;
  return a[1] > b[1] ? -1 : 1;
}
static PointVector bounded_offsets(int w, int h, long R2)
{
  size_t cap = 0; for (long y = -h + 1; y < h; y++) for (long x = -w + 1; x < w; x++) if (x * x + y * y <= R2) cap++;
  long long (*t)[4] = malloc(sizeof(long long[4]) * cap); size_t n = 0;
  for (long y = -h + 1; y < h; y++) for (long x = -w + 1; x < w; x++) if (x * x + y * y <= R2) {
    t[n][0] = x * x + y * y; t[n][1] = (long long)(y + h - 1) * (2 * w - 1) + (x + w - 1); t[n][2] = x; t[n][3] = y; n++; }
  qsort(t, n, sizeof t[0], cmp_bounded);
  PointVector v = g_array_sized_new(FALSE, TRUE, sizeof(Coordinates), n);
  for (size_t i = 0; i < n; i++) { Coordinates c = { (gint)t[i][2], (gint)t[i][3] }; g_array_append_val(v, c); }
  free(t); return v;
}

static double now(void)
{ struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

#define ux_(p) ((p) & 0xffff)
#define uy_(p) ((int)((uint32_t)(p) >> 16))
#define PACK(x, y) ((int32_t)(((uint32_t)(x)) | ((uint32_t)(y) << 16)))

/* Sequential simulation of hasValue to build neighbour position lists and conflict-free rounds.
   type 0: pass 1 (hasValue grows as targets are processed). type 1: later passes (everything has value). */
static int plan_type(PrepOut *o, int type, const guint8 *hv0, PointVector so, const int32_t *tpos, int so_complete, const int32_t *pos2t)
{
  int exhausted = 0;
  const int W = o->W, H = o->H, P = o->patch, N = o->N;
  guint8 *hv = malloc((size_t)W * H);
  int32_t *stamp = malloc(sizeof(int32_t) * (size_t)W * H);
  for (size_t i = 0; i < (size_t)W * H; i++) { hv[i] = type ? 1 : hv0[i]; stamp[i] = -1; }
  o->nb[type] = malloc(sizeof(int32_t) * (size_t)N * P);
  o->nj[type] = malloc(sizeof(int32_t) * (size_t)N * P);
  o->nc[type] = malloc((size_t)N);
  o->rend[type] = malloc(sizeof(int32_t) * (size_t)N);
  int round = 0, rstart = 0;
  const guint K = so->len;
  for (int t = 0; t < N; t++) {
    int px = tpos[t] & 0xffff, py = (uint32_t)tpos[t] >> 16;
    int32_t *list = o->nb[type] + (size_t)t * P;
    int cnt = 0, conflict = 0;
    int32_t *jl = o->nj[type] + (size_t)t * P;
    jl[0] = t; list[cnt++] = tpos[t];            /* self first, always */
    for (guint j = 1; j < K; j++) {
      Coordinates off = g_array_index(so, Coordinates, j);
      int x = px + off.x, y = py + off.y;
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      size_t pi = (size_t)y * W + x;
      if (!hv[pi]) continue;
      if (stamp[pi] == round) conflict = 1;
      jl[cnt] = pos2t[pi]; list[cnt++] = PACK(x, y);
      if (cnt >= P) break;
    }
    if (cnt < P && !so_complete) exhausted = 1;      /* ran out of the bounded prefix before filling the patch */
    if (conflict || t - rstart >= o->maxslots) {
      for (int u = rstart; u < t; u++) o->rend[type][u] = t;
      round++; rstart = t;
    }
    o->nc[type][t] = (uint8_t)cnt;
    stamp[(size_t)py * W + px] = round;
    hv[(size_t)py * W + px] = 1;
  }
  for (int u = rstart; u < N; u++) o->rend[type][u] = N;
  o->rounds[type] = round + 1;
  free(hv); free(stamp);
  return exhausted;
}

int prep_run(int W, int H, const uint8_t *rgb, const uint8_t *tmask, const uint8_t *cmask,
             int patch, int probes, int maxslots, PrepOut *o)
{
  double t0 = now();
  memset(o, 0, sizeof *o);
  o->W = W; o->H = H; o->patch = patch; o->probes = probes; o->maxslots = maxslots;
  size_t pixels = (size_t)W * H;
  Map target_map, corpus_map;
  new_pixmap(&target_map, W, H, 4);
  new_pixmap(&corpus_map, W, H, 4);
  for (size_t i = 0; i < pixels; ++i) {
    Pixelel *tp = (Pixelel *)(void *)target_map.data->data + i * 4;
    Pixelel *cp = (Pixelel *)(void *)corpus_map.data->data + i * 4;
    tp[0] = tmask[i]; cp[0] = cmask[i];
    for (unsigned c = 0; c < 3; ++c) { tp[c + 1] = rgb[i * 3 + c]; cp[c + 1] = rgb[i * 3 + c]; }
  }
  TFormatIndices indices;
  if (prepareImageFormatIndicesFromFormatType(&indices, T_RGB)) return 1;
  TImageSynthParameters p;
  setDefaultParams(&p);
  p.matchContextType = 5; p.mapWeight = 0.0f; p.sensitivityToOutliers = 0.117f;
  p.patchSize = patch; p.maxProbeCount = probes;
  if (patch > IMAGE_SYNTH_MAX_NEIGHBORS) return IMAGE_SYNTH_ERROR_PATCH_SIZE_EXCEEDED;

  /* ---- same order of operations as engine() ---- */
  Map hasValueMap; PointVector targetPoints, corpusPoints, sortedOffsets;
  prepareTargetPoints(p.matchContextType, &indices, &target_map, &hasValueMap, &targetPoints);
  prepareTargetPixels(indices.colorEndBip, target_map);
  if (!targetPoints->len) return IMAGE_SYNTH_ERROR_EMPTY_TARGET;
  prepareCorpusPoints(&indices, &corpus_map, &corpusPoints);
  if (!corpusPoints->len) return IMAGE_SYNTH_ERROR_EMPTY_CORPUS;
  double t1 = now();
  int ow = corpus_map.width < target_map.width ? corpus_map.width : target_map.width;
  int oh = corpus_map.height < target_map.height ? corpus_map.height : target_map.height;
  long R2 = getenv("ENGINE_OFFSET_R") ? atol(getenv("ENGINE_OFFSET_R")) : 40;  R2 *= R2;
  int complete = (R2 >= (long)(ow - 1) * (ow - 1) + (long)(oh - 1) * (oh - 1)) || getenv("ENGINE_FULLSORT");
  if (complete) prepareSortedOffsets(&target_map, &corpus_map, &sortedOffsets); else sortedOffsets = bounded_offsets(ow, oh, R2);
  if (!complete && getenv("ENGINE_CHECK_OFFSETS")) {
    PointVector full; prepareSortedOffsets(&target_map, &corpus_map, &full); int bad = 0;
    for (guint i = 0; i < sortedOffsets->len; i++) if (memcmp(&g_array_index(full, Coordinates, i), &g_array_index(sortedOffsets, Coordinates, i), sizeof(Coordinates))) { bad++; if (bad < 4) fprintf(stderr, "offset mismatch at %u\n", i); }
    fprintf(stderr, "offset check: prefix %u entries, mismatches %d\n", sortedOffsets->len, bad); g_array_free(full, TRUE);
  }
  double t2 = now();
  TPixelelMetricFunc ctm; TMapPixelelMetricFunc mm;
  quantizeMetricFuncs(p.sensitivityToOutliers, p.mapWeight, ctm, mm);
  for (int i = 0; i < 512; i++) o->metric[i] = ctm[i];
  /* out-of-corpus cost MAX_WEIGHT*3 + mm[0]*0 is hard-coded on device (mapWeight 0, no maps) */
  GRand *prng = g_rand_new_with_seed(1198472);
  double t3 = now();
  int error = orderTargetPoints(&p, targetPoints, prng);
  if (error) return error;
  double t4 = now();

  o->N = (int)targetPoints->len; o->ncorp = (int)corpusPoints->len;
  o->cpix = malloc(4 * pixels); o->timg = malloc(4 * pixels);
  for (size_t i = 0; i < pixels; ++i) {
    Pixelel *tp = (Pixelel *)(void *)target_map.data->data + i * 4;
    Pixelel *cp = (Pixelel *)(void *)corpus_map.data->data + i * 4;
    o->cpix[i] = (uint32_t)cp[1] | ((uint32_t)cp[2] << 8) | ((uint32_t)cp[3] << 16) | ((uint32_t)cp[0] << 24);
    o->timg[i] = (uint32_t)tp[1] | ((uint32_t)tp[2] << 8) | ((uint32_t)tp[3] << 16);
  }
  o->tpos = malloc(4 * (size_t)o->N); o->cpts = malloc(4 * (size_t)o->ncorp);
  for (int i = 0; i < o->N; i++) { Coordinates c = g_array_index(targetPoints, Coordinates, i); o->tpos[i] = PACK(c.x, c.y); }
  for (int i = 0; i < o->ncorp; i++) { Coordinates c = g_array_index(corpusPoints, Coordinates, i); o->cpts[i] = PACK(c.x, c.y); }
  guint n = (guint)o->N;
  o->npass = 6;
  o->passN[0] = (int)n;                     /* as passes.h: pass 1 and 2 cover everything, then 3/4 each */
  for (int i = 1; i < 6; i++) { o->passN[i] = (int)n; n = (guint)n * 3 / 4; }

  int32_t *pos2t = malloc(4 * pixels); for (size_t i = 0; i < pixels; i++) pos2t[i] = -1;
  for (int i = 0; i < o->N; i++) pos2t[(size_t)uy_(o->tpos[i]) * W + ux_(o->tpos[i])] = i;
  double t5 = now();
  int ex = plan_type(o, 0, (const guint8 *)hasValueMap.data->data, sortedOffsets, o->tpos, complete, pos2t);
  if (!ex) { ex = plan_type(o, 1, NULL, sortedOffsets, o->tpos, complete, pos2t); }
  if (ex) {   /* some target needed more neighbours than the bounded prefix holds: redo with the full GLib sort */
    free(o->nb[0]); free(o->nc[0]); free(o->rend[0]); free(o->nj[0]);
    if (o->nb[1]) { free(o->nb[1]); free(o->nc[1]); free(o->rend[1]); free(o->nj[1]); }
    g_array_free(sortedOffsets, TRUE);
    double tf = now(); prepareSortedOffsets(&target_map, &corpus_map, &sortedOffsets); o->t_offsets += now() - tf;
    plan_type(o, 0, (const guint8 *)hasValueMap.data->data, sortedOffsets, o->tpos, 1, pos2t);
    plan_type(o, 1, NULL, sortedOffsets, o->tpos, 1, pos2t);
    fprintf(stderr, "offsets: bounded prefix exhausted, fell back to the full sort\n");
  }
  free(pos2t);
  double t6 = now();
  o->t_prep = (t1 - t0) + (t5 - t4);   /* load maps + points + packing (not in reference timing: maps) */
  o->t_offsets = t2 - t1; o->t_order = t4 - t3; o->t_plan = t6 - t5;
  o->t_load = 0;

  Priv *pv = malloc(sizeof *pv); pv->prng = prng; pv->ncorp = (guint)o->ncorp; o->priv = pv;
  free_map(&target_map); free_map(&corpus_map); free_map(&hasValueMap);
  g_array_free(targetPoints, TRUE); g_array_free(corpusPoints, TRUE); g_array_free(sortedOffsets, TRUE);
  return 0;
}

void rng_fill(PrepOut *o, uint32_t *dst, uint64_t n)
{
  Priv *pv = (Priv *)o->priv;
  for (uint64_t i = 0; i < n; i++) dst[i] = (uint32_t)g_rand_int_range(pv->prng, 0, pv->ncorp);
}

/* GLib's GRand is { guint32 mt[624]; guint mti; } (glib/grand.c); exposed for the GPU stream generator. */
typedef struct { uint32_t mt[624]; unsigned mti; } GRandView;
void rng_state(PrepOut *o, uint32_t *mt, uint32_t *mti)
{
  GRandView *v = (GRandView *)((Priv *)o->priv)->prng;
  memcpy(mt, v->mt, sizeof v->mt); *mti = v->mti;
}
/* Next n values from a COPY of the generator (does not advance it): reference for checks. */
void rng_peek(PrepOut *o, uint32_t *dst, uint64_t n)
{
  Priv *pv = (Priv *)o->priv; GRand *c = g_rand_copy(pv->prng);
  for (uint64_t i = 0; i < n; i++) dst[i] = (uint32_t)g_rand_int_range(c, 0, pv->ncorp);
  g_rand_free(c);
}
void prep_free(PrepOut *o)
{
  Priv *pv = (Priv *)o->priv;
  if (pv) { g_rand_free(pv->prng); free(pv); }
  free(o->cpix); free(o->timg); free(o->tpos); free(o->cpts);
  for (int t = 0; t < 2; t++) { free(o->nj[t]); free(o->nb[t]); free(o->nc[t]); free(o->rend[t]); }
}
