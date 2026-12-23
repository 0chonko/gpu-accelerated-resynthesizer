/* Host preparation. Compiled together with lib/engine.c (included below) so the original
   prepareTargetPoints / prepareCorpusPoints / prepareSortedOffsets / quantizeMetricFuncs /
   orderTargetPoints / GRand code is used verbatim. */
#include "engine.c"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>
#include <pthread.h>
#include "prep.h"

void store_betterment_stats(tBettermentKind kind) { (void)kind; }
void reset_color_change(void) {}
void integrate_color_change(Coordinates p, TFormatIndices *i, Map *t, Map *c, Coordinates b)
{ (void)p; (void)i; (void)t; (void)c; (void)b; }
void print_pass_stats(gint pass, gint targets, gint improved) { (void)pass; (void)targets; (void)improved; }
void print_processor_time(void) {}

typedef struct { GRand *prng; guint ncorp; } Priv;


static int cmp_u64(const void *pa, const void *pb) { uint64_t a = *(const uint64_t *)pa, b = *(const uint64_t *)pb; return a < b ? -1 : a > b; }
static int cmp_bounded(const void *pa, const void *pb)
{
  const long long *a = pa, *b = pb;               /* {d2, idx, x, y} */
  if (a[0] != b[0]) return a[0] < b[0] ? -1 : 1;
  return a[1] > b[1] ? -1 : 1;
}
/* Offsets with x^2+y^2 <= R2 inside the offset domain, ordered (distance^2 ascending, raster index DESCENDING); see the long
   comment in orig/prep.c for why this is the prefix of the GLib sort.  Enumerates only the box |x|,|y| <= R (the original
   scanned the whole (2w-1)(2h-1) domain, 50 ms on the page). */
static PointVector bounded_offsets(int w, int h, long R2)
{
  long R = 0; while (R * R < R2) R++;
  long x0 = R < w - 1 ? -R : -(w - 1), x1 = R < w - 1 ? R : w - 1, y0 = R < h - 1 ? -R : -(h - 1), y1 = R < h - 1 ? R : h - 1;
  size_t cap = 0; for (long y = y0; y <= y1; y++) for (long x = x0; x <= x1; x++) if (x * x + y * y <= R2) cap++;
  PointVector v = g_array_sized_new(FALSE, TRUE, sizeof(Coordinates), cap);
  if (R < 32000) {   /* key = d2 | descending (y, x): the raster index is monotone in (y, x) */
    uint64_t *k = malloc(sizeof(uint64_t) * (cap ? cap : 1)); size_t n = 0;
    for (long y = y0; y <= y1; y++) for (long x = x0; x <= x1; x++) if (x * x + y * y <= R2)
      k[n++] = ((uint64_t)(x * x + y * y) << 32) | ((uint64_t)(0xffff - (y + 0x7fff)) << 16) | (uint64_t)(0xffff - (x + 0x7fff));
    qsort(k, n, 8, cmp_u64);
    for (size_t i = 0; i < n; i++) { Coordinates c = { (gint)(0xffff - (int)(k[i] & 0xffff)) - 0x7fff, (gint)(0xffff - (int)((k[i] >> 16) & 0xffff)) - 0x7fff }; g_array_append_val(v, c); }
    free(k); return v;
  }
  long long (*t)[4] = malloc(sizeof(long long[4]) * cap); size_t n = 0;
  for (long y = y0; y <= y1; y++) for (long x = x0; x <= x1; x++) if (x * x + y * y <= R2) {
    t[n][0] = x * x + y * y; t[n][1] = (long long)(y + h - 1) * (2 * w - 1) + (x + w - 1); t[n][2] = x; t[n][3] = y; n++; }
  qsort(t, n, sizeof t[0], cmp_bounded);
  for (size_t i = 0; i < n; i++) { Coordinates c = { (gint)t[i][2], (gint)t[i][3] }; g_array_append_val(v, c); }
  free(t); return v;
}

static double now(void)
{ struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

#define ux_(p) ((p) & 0xffff)
#define uy_(p) ((int)((uint32_t)(p) >> 16))
#define PACK(x, y) ((int32_t)(((uint32_t)(x)) | ((uint32_t)(y) << 16)))

static int prep_nthreads(void)
{
  const char *e = getenv("ENGINE_PREP_THREADS"); int n = e ? atoi(e) : 4;
  return n < 1 ? 1 : n > 16 ? 16 : n;
}

/* ---------------------------------------------------------------------------------------------------------------------
   Target order = orderTargetPointsRandomBrushfire(lessInward) reproduced without GArray/g_array_sort:
     key(point) = (gfloat)(dx*dx+dy*dy) / max over all points on the same ray (ray = atan2 sector, 401 of them), offsets from the
     centre of the bounding box; stable merge sort with a comparator that never returns 0 and returns +1 on equal keys, i.e. in GLib's
     merge a tie takes the RIGHT run first: equal keys come out in DESCENDING original (raster) index.  So: a stable LSD radix sort of
     the points listed in descending raster order.  Then randomizeBandsTargetPoints: its random draws do not depend on the data
     (only on the index and the band size), so they are drawn on a second thread while the keys are computed and sorted, then the
     swaps are applied to the packed array.  A NaN key (a lone point at the centre of its ray, 0/0) makes the comparator
     inconsistent: that case falls back to the original code path.
   --------------------------------------------------------------------------------------------------------------------- */
static guint grad_(int x, int y) { return (guint)(atan2((gfloat)y, (gfloat)x) * 200 / G_PI + 200); }

typedef struct { GRand *prng; gint half; guint n; int32_t *jarr; } DrawJob;
static void *draw_thread(void *arg)
{
  DrawJob *d = arg; gint last = (gint)d->n - 1;
  for (gint i = 0; i <= last; i++) {
    gint bs = MAX(i - d->half, 0), be = MIN(i + d->half, last);
    d->jarr[i] = bs + g_rand_int_range(d->prng, 0, be - bs);
  }
  return NULL;
}

/* stable LSD radix on bits 32..63 of the 64-bit elements (key in the high word); returns the buffer holding the result */
static uint64_t *radix_hi32(uint64_t *a, uint64_t *b, size_t n, int nt)
{
  enum { B = 2048 }; static uint32_t *cnt; cnt = malloc(sizeof(uint32_t) * (size_t)B * 16);
  uint64_t *src = a, *dst = b;
  for (int pass = 0; pass < 3; pass++) {
    int shift = 32 + 11 * pass; uint32_t mask = pass == 2 ? 1023u : 2047u;
    #pragma omp parallel num_threads(nt)
    {
      int T = omp_get_num_threads(), t = omp_get_thread_num();
      size_t lo = n * t / T, hi = n * (t + 1) / T; uint32_t *c = cnt + (size_t)t * B;
      memset(c, 0, sizeof(uint32_t) * B);
      for (size_t i = lo; i < hi; i++) c[(src[i] >> shift) & mask]++;
      #pragma omp barrier
      #pragma omp single
      { uint64_t run = 0; for (int dgt = 0; dgt < B; dgt++) for (int u = 0; u < T; u++) { uint32_t v = cnt[(size_t)u * B + dgt]; cnt[(size_t)u * B + dgt] = (uint32_t)run; run += v; } }
      for (size_t i = lo; i < hi; i++) { uint64_t v = src[i]; dst[c[(v >> shift) & mask]++] = v; }
    }
    uint64_t *tmp = src; src = dst; dst = tmp;
  }
  free(cnt); return src;
}

/* returns 0 ok, 1 = NaN key present (caller falls back).  pts: raster-ordered packed targets (N); out: ordered packed targets. */
static int order_fast(const int32_t *pts, guint N, GRand *prng, int32_t *out, int nt)
{
  double q0 = now(), q1, q2, q3, q4;
  int32_t ulx = G_MAXINT, uly = G_MAXINT, lrx = 0, lry = 0;
  #pragma omp parallel for num_threads(nt) reduction(min:ulx,uly) reduction(max:lrx,lry)
  for (guint i = 0; i < N; i++) { int x = ux_(pts[i]), y = uy_(pts[i]); if (x < ulx) ulx = x; if (y < uly) uly = y; if (x > lrx) lrx = x; if (y > lry) lry = y; }
  int cx = (lrx - ulx) / 2 + ulx, cy = (lry - uly) / 2 + uly;
  uint8_t *ray = malloc(N ? N : 1); uint16_t *rayw = malloc(sizeof(uint16_t) * (size_t)(N ? N : 1)); (void)ray;
  q1 = now();
  guint mx[401]; memset(mx, 0, sizeof mx);
  /* second thread: the data independent band draws */
  DrawJob dj = { prng, (gint)(N * IMAGE_SYNTH_BAND_FRACTION), N, malloc(sizeof(int32_t) * (size_t)(N ? N : 1)) };
  pthread_t th; pthread_create(&th, NULL, draw_thread, &dj);
  int nt2 = nt > 1 ? nt - 1 : 1;                       /* the draw thread is the fourth thread */
  #pragma omp parallel num_threads(nt2)
  {
    guint lm[401]; memset(lm, 0, sizeof lm);
    #pragma omp for schedule(static)
    for (guint i = 0; i < N; i++) {
      int x = ux_(pts[i]) - cx, y = uy_(pts[i]) - cy; guint cart = x * x + y * y; guint r = grad_(x, y);
      rayw[i] = (uint16_t)r; if (cart > lm[r]) lm[r] = cart;
    }
    #pragma omp critical
    for (int r = 0; r < 401; r++) if (lm[r] > mx[r]) mx[r] = lm[r];
  }
  q2 = now();
  uint64_t *A = malloc(sizeof(uint64_t) * (size_t)(N ? N : 1)), *Bf = malloc(sizeof(uint64_t) * (size_t)(N ? N : 1));
  int nan = 0;
  #pragma omp parallel for num_threads(nt2) reduction(|:nan) schedule(static)
  for (guint i = 0; i < N; i++) {
    int x = ux_(pts[i]) - cx, y = uy_(pts[i]) - cy; guint m = mx[rayw[i]];
    gfloat k = (gfloat)((y * y) + (x * x)) / m; uint32_t kb; memcpy(&kb, &k, 4);
    if (k != k) nan = 1;
    A[N - 1 - i] = ((uint64_t)kb << 32) | (uint32_t)pts[i];      /* descending raster index */
  }
  q3 = now();
  uint64_t *res = nan ? A : radix_hi32(A, Bf, N, nt2);
  q4 = now();
  pthread_join(th, NULL);
  double q5 = now();
  if (!nan) {
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (guint i = 0; i < N; i++) out[i] = (int32_t)(uint32_t)res[i];
    for (guint i = 0; i < N; i++) { int32_t j = dj.jarr[i]; int32_t t = out[i]; out[i] = out[j]; out[j] = t; }
  }
  if (getenv("ENGINE_PREP_TIMING")) fprintf(stderr, "order: bounds %.3f rays %.3f keys %.3f radix %.3f wait-draws %.3f swaps %.3f\n", q1 - q0, q2 - q1, q3 - q2, q4 - q3, q5 - q4, now() - q5);
  free(A); free(Bf); free(dj.jarr); free(rayw); free(ray);
  return nan;
}

/* Fallback / reference: the original library path (GArray + g_array_sort + GLib draws). */
static int order_ref(const int32_t *pts, guint N, TImageSynthParameters *p, GRand *prng, int32_t *out)
{
  PointVector tp = g_array_sized_new(FALSE, TRUE, sizeof(Coordinates), N);
  for (guint i = 0; i < N; i++) { Coordinates c = { ux_(pts[i]), uy_(pts[i]) }; g_array_append_val(tp, c); }
  int e = orderTargetPoints(p, tp, prng);
  for (guint i = 0; i < N; i++) { Coordinates c = g_array_index(tp, Coordinates, i); out[i] = PACK(c.x, c.y); }
  g_array_free(tp, TRUE); return e;
}

/* Neighbour lists: for target t the nearest sorted offsets that have a value when t is processed (context, or a target earlier in
   the order; in later passes everything).  Independent per target, so parallel (OpenMP).  type 0: pass 1; type 1: later passes. */
static int plan_type(PrepOut *o, int type, const guint8 *hv0, PointVector so, const int32_t *tpos, int so_complete, const int32_t *pos2t)
{
  int exhausted = 0;
  const int W = o->W, H = o->H, P = o->patch, N = o->N;
  o->nb[type] = malloc(sizeof(int32_t) * (size_t)N * P);
  o->nj[type] = malloc(sizeof(int32_t) * (size_t)N * P);
  o->nc[type] = malloc((size_t)N);
  o->rend[type] = NULL; o->rounds[type] = 0;
  const guint K = so->len; const Coordinates *sov = (const Coordinates *)so->data;
  #pragma omp parallel for num_threads(o->nthreads ? o->nthreads : 4) schedule(static, 4096) reduction(|:exhausted)
  for (int t = 0; t < N; t++) {
    int px = tpos[t] & 0xffff, py = (uint32_t)tpos[t] >> 16;
    int32_t *list = o->nb[type] + (size_t)t * P;
    int32_t *jl = o->nj[type] + (size_t)t * P;
    int cnt = 0;
    jl[0] = t; list[cnt++] = tpos[t];            /* self first, always */
    for (guint j = 1; j < K; j++) {
      Coordinates off = sov[j];
      int x = px + off.x, y = py + off.y;
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      size_t pi = (size_t)y * W + x;
      int32_t pt = pos2t[pi];
      if (type == 0 && !(hv0[pi] || (pt >= 0 && pt < t))) continue;
      jl[cnt] = pt; list[cnt++] = PACK(x, y);
      if (cnt >= P) break;
    }
    if (cnt < P && !so_complete) exhausted = 1;      /* ran out of the bounded prefix before filling the patch */
    o->nc[type][t] = (uint8_t)cnt;
  }
  return exhausted;
}


long prep_initial_radius(void) { return getenv("ENGINE_OFFSET_R") ? atol(getenv("ENGINE_OFFSET_R")) : 40; }

static PointVector offsets_vec(int W, int H, long R, int *complete)
{
  long R2 = R * R; PointVector so;
  *complete = (R2 >= (long)(W - 1) * (W - 1) + (long)(H - 1) * (H - 1)) || getenv("ENGINE_FULLSORT");
  if (*complete) prepareSortedOffsetsReference(W, H, &so); else so = bounded_offsets(W, H, R2);
  return so;
}

int prep_offsets(const PrepOut *o, long R, int32_t **xy, int *K, int *complete)
{
  PointVector so = offsets_vec(o->W, o->H, R, complete);
  *K = (int)so->len; *xy = malloc(sizeof(int32_t) * 2 * (size_t)(so->len ? so->len : 1));
  for (guint i = 0; i < so->len; i++) { Coordinates c = g_array_index(so, Coordinates, i); (*xy)[2 * i] = c.x; (*xy)[2 * i + 1] = c.y; }
  g_array_free(so, TRUE); return 0;
}

int prep_run_ex(int W, int H, const uint8_t *rgb, const uint8_t *tmask, const uint8_t *cmask,
                int patch, int probes, int maxslots, int want_plan, PrepOut *o,
                void (*after_pack)(PrepOut *, void *), void *ctx)
{
  double t0 = now();
  memset(o, 0, sizeof *o);
  o->W = W; o->H = H; o->patch = patch; o->probes = probes; o->maxslots = maxslots;
  const int nt = prep_nthreads(); o->nthreads = nt;
  const size_t pixels = (size_t)W * H;
  if (patch > IMAGE_SYNTH_MAX_NEIGHBORS) return IMAGE_SYNTH_ERROR_PATCH_SIZE_EXCEEDED;
  TImageSynthParameters p;
  setDefaultParams(&p);
  p.matchContextType = 5; p.mapWeight = 0.0f; p.sensitivityToOutliers = 0.117f;
  p.patchSize = patch; p.maxProbeCount = probes;

  /* ---- raster scan (prepareTargetPoints / prepareCorpusPoints / prepareTargetPixels / map packing), parallel over rows ---- */
  guint *rowT = calloc((size_t)H + 1, sizeof(guint)), *rowC = calloc((size_t)H + 1, sizeof(guint));
  #pragma omp parallel for num_threads(nt) schedule(static)
  for (int y = 0; y < H; y++) {
    guint a = 0, b = 0; const uint8_t *tm = tmask + (size_t)y * W, *cm = cmask + (size_t)y * W;
    for (int x = 0; x < W; x++) { a += tm[x] != MASK_UNSELECTED; b += cm[x] == MASK_TOTALLY_SELECTED; }
    rowT[y + 1] = a; rowC[y + 1] = b;
  }
  for (int y = 0; y < H; y++) { rowT[y + 1] += rowT[y]; rowC[y + 1] += rowC[y]; }
  o->N = (int)rowT[H];
  if (!o->N) { free(rowT); free(rowC); return IMAGE_SYNTH_ERROR_EMPTY_TARGET; }
  o->ncorp = (int)rowC[H];
  if (!o->ncorp) { free(rowT); free(rowC); return IMAGE_SYNTH_ERROR_EMPTY_CORPUS; }
  o->cpix = malloc(4 * pixels); o->timg = malloc(4 * pixels); o->hv0 = malloc(pixels);
  int32_t *pts = malloc(4 * (size_t)o->N); o->cpts = malloc(4 * (size_t)o->ncorp);
  uint32_t hist[768]; memset(hist, 0, sizeof hist);
  #pragma omp parallel num_threads(nt)
  {
    uint32_t lh[768]; memset(lh, 0, sizeof lh);
    #pragma omp for schedule(static)
    for (int y = 0; y < H; y++) {
      guint ti = rowT[y], ci = rowC[y];
      for (int x = 0; x < W; x++) {
        size_t i = (size_t)y * W + x; uint32_t r = rgb[i * 3], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2];
        int ts = tmask[i] != MASK_UNSELECTED;
        o->cpix[i] = r | (g << 8) | (b << 16) | ((uint32_t)cmask[i] << 24);
        o->timg[i] = ts ? 0u : (r | (g << 8) | (b << 16));        /* selected target pixels are cleared to black */
        o->hv0[i] = !ts;                                           /* context (use_context set, no alpha channel) */
        if (ts) pts[ti++] = PACK(x, y);
        if (cmask[i] == MASK_TOTALLY_SELECTED) { o->cpts[ci++] = PACK(x, y); lh[r]++; lh[256 + g]++; lh[512 + b]++; }
      }
    }
    #pragma omp critical
    for (int k = 0; k < 768; k++) hist[k] += lh[k];
  }
  memcpy(o->hist, hist, sizeof hist); o->histn = o->ncorp;
  free(rowT); free(rowC);
  double t1 = now();

  TPixelelMetricFunc ctm; TMapPixelelMetricFunc mm;
  quantizeMetricFuncs(p.sensitivityToOutliers, p.mapWeight, ctm, mm);
  for (int i = 0; i < 512; i++) o->metric[i] = ctm[i];
  GRand *prng = g_rand_new_with_seed(1198472);
  { guint n0 = (guint)o->N; o->npass = 6; o->passN[0] = (int)n0; for (int i = 1; i < 6; i++) { o->passN[i] = (int)n0; n0 = n0 * 3 / 4; } }
  if (after_pack) after_pack(o, ctx);   /* everything but the target order is final here: lets the caller start device setup */

  /* ---- target order ---- */
  double t3 = now();
  o->tpos = malloc(4 * (size_t)o->N);
  if (getenv("ENGINE_ORDER_REF") || order_fast(pts, (guint)o->N, prng, o->tpos, nt)) {
    g_rand_free(prng); prng = g_rand_new_with_seed(1198472);
    int e = order_ref(pts, (guint)o->N, &p, prng, o->tpos); if (e) return e;
  }
  double t4 = now();
  free(pts);

  double t5 = now(), toff = 0;
  if (want_plan) {
    int32_t *pos2t = malloc(4 * pixels);
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (size_t i = 0; i < pixels; i++) pos2t[i] = -1;
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (int i = 0; i < o->N; i++) pos2t[(size_t)uy_(o->tpos[i]) * W + ux_(o->tpos[i])] = i;
    double ta = now(); int complete;
    long Rk = prep_initial_radius(); PointVector sortedOffsets = offsets_vec(W, H, Rk, &complete); toff = now() - ta;
    t5 = now();
    int ex = plan_type(o, 0, o->hv0, sortedOffsets, o->tpos, complete, pos2t);
    if (!ex) ex = plan_type(o, 1, NULL, sortedOffsets, o->tpos, complete, pos2t);
    while (ex) {
      free(o->nb[0]); free(o->nc[0]); free(o->nj[0]);
      if (o->nb[1]) { free(o->nb[1]); free(o->nc[1]); free(o->nj[1]); o->nb[1] = NULL; }
      g_array_free(sortedOffsets, TRUE);
      Rk *= 2; double tf = now(); sortedOffsets = offsets_vec(W, H, Rk, &complete); toff += now() - tf;
      ex = plan_type(o, 0, o->hv0, sortedOffsets, o->tpos, complete, pos2t);
      if (!ex) ex = plan_type(o, 1, NULL, sortedOffsets, o->tpos, complete, pos2t);
      fprintf(stderr, "offsets: bounded prefix exhausted, radius now %ld%s\n", Rk, complete ? " (full sort)" : "");
    }
    free(pos2t); g_array_free(sortedOffsets, TRUE);
  }
  double t6 = now();
  o->t_pack = t1 - t0; o->t_prep = t1 - t0;
  o->t_offsets = toff; o->t_order = t4 - t3; o->t_plan = t6 - t5 - toff;
  o->t_load = 0;
  Priv *pv = malloc(sizeof *pv); pv->prng = prng; pv->ncorp = (guint)o->ncorp; o->priv = pv;
  return 0;
}

int prep_run(int W, int H, const uint8_t *rgb, const uint8_t *tmask, const uint8_t *cmask,
             int patch, int probes, int maxslots, PrepOut *o)
{ return prep_run_ex(W, H, rgb, tmask, cmask, patch, probes, maxslots, 1, o, NULL, NULL); }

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
  free(o->cpix); free(o->timg); free(o->hv0); free(o->tpos); free(o->cpts);
  for (int t = 0; t < 2; t++) { free(o->nj[t]); free(o->nb[t]); free(o->nc[t]); free(o->rend[t]); }
}
