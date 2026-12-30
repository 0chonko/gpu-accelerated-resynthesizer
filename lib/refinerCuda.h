/*
refiner() on the GPU, with byte-identical results.  Included by engine.c when built with synth-cuda.

refinerCuda() takes what engine() has prepared (ordered targets, maps, offsets, random generator) and returns TRUE when it has
filled the target.  On FALSE nothing was modified and the caller runs the CPU refiner: unsupported job, no usable GPU, or an error.

RESYNTH_CUDA=0 turns it off, RESYNTH_CUDA=force also uses it for small jobs, RESYNTH_CUDA_LOG=1 says which engine ran.
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cuda/api.h"

#define RESYNTH_CUDA_MIN_TARGETS 5000     // below this, starting CUDA costs more than it saves
#define RESYNTH_PACK(x, y) ((gint32)((guint32)(x) | ((guint32)(y) << 16)))

typedef struct {
  PointVector sortedOffsets;
  GRand *prng;                            // a copy: the CPU generator must not move if we fall back
  guint corpusCount;
  guint64 totalVisits;
  void (*progressCallback)(int, void*);
  void *contextInfo;
  int *cancelFlag;
  } TCudaRun;


// ---- what the CUDA code asks of the host, see cuda/host/prep.h ----

long prep_initial_radius(void) { return 40; }

// The offsets are sorted by distance, so those within radius R are a prefix.
int prep_offsets(const PrepOut *o, long R, int32_t **xy, int *K, int *complete)
{
  PointVector offsets = ((TCudaRun*) o->priv)->sortedOffsets;
  guint n = 0;
  for (; n < offsets->len; n++) {
    Coordinates c = g_array_index(offsets, Coordinates, n);
    if ((gint64) c.x * c.x + (gint64) c.y * c.y > (gint64) R * R) break;
    }
  *K = (int) n;
  *complete = n == offsets->len;
  *xy = malloc(sizeof(int32_t) * 2 * n);
  for (guint i = 0; i < n; i++) {
    Coordinates c = g_array_index(offsets, Coordinates, i);
    (*xy)[2*i] = c.x;
    (*xy)[2*i+1] = c.y;
    }
  return 0;
}

static void fillRandom(GRand *prng, guint count, uint32_t *dst, uint64_t n)
{
  for (uint64_t i = 0; i < n; i++) dst[i] = (uint32_t) g_rand_int_range(prng, 0, count);
}

void rng_fill(PrepOut *o, uint32_t *dst, uint64_t n)
{
  TCudaRun *run = (TCudaRun*) o->priv;
  fillRandom(run->prng, run->corpusCount, dst, n);
}

void rng_peek(PrepOut *o, uint32_t *dst, uint64_t n)
{
  TCudaRun *run = (TCudaRun*) o->priv;
  GRand *copy = g_rand_copy(run->prng);
  fillRandom(copy, run->corpusCount, dst, n);
  g_rand_free(copy);
}

// GLib's GRand is { guint32 mt[624]; guint mti; } (glib/grand.c)
void rng_state(PrepOut *o, uint32_t *mt, uint32_t *mti)
{
  struct { guint32 mt[624]; guint mti; } *state = (void*) ((TCudaRun*) o->priv)->prng;
  memcpy(mt, state->mt, sizeof state->mt);
  *mti = state->mti;
}


// ---- the adapter ----

static int cudaTick(void *context, uint64_t done)
{
  TCudaRun *run = context;
  run->progressCallback((int) (done * 100 / run->totalVisits), run->contextInfo);
  return !*run->cancelFlag;
}

static const char *cudaUnsupportedSettings(const TImageSynthParameters *, const TFormatIndices *);

// Why the GPU engine cannot do this job, or NULL.
static const char *
cudaUnsupported(
  const TImageSynthParameters *parameters,
  const TFormatIndices *indices,
  guint width,
  guint height,
  guint countTargets
  )
{
  const char *setting = getenv("RESYNTH_CUDA");
  if (setting && !strcmp(setting, "0")) return "turned off";
  if (countTargets < RESYNTH_CUDA_MIN_TARGETS && !(setting && !strcmp(setting, "force"))) return "small job";
  if (width > 32767 || height > 32767) return "image too large";
  return cudaUnsupportedSettings(parameters, indices);
}

static const char *
cudaUnsupportedSettings(
  const TImageSynthParameters *parameters,
  const TFormatIndices *indices
  )
{
  if (indices->img_match_bpp != 3 || indices->isAlphaTarget || indices->isAlphaSource) return "not an RGB image without alpha";
  if (indices->map_match_bpp != 0) return "guide maps";
  if (parameters->isMakeSeamlesslyTileableHorizontally || parameters->isMakeSeamlesslyTileableVertically) return "seamless tiling";
  if (parameters->patchSize < 1 || parameters->maxProbeCount < 1 || parameters->maxProbeCount > 65535) return "patch size or probe count";
  return NULL;
}

// Pixels of both maps, in the layout of the CUDA code.  A canvas holds the larger of the two; the padding is never selected.
static void
cudaPackMaps(
  PrepOut *o,
  const Map *targetMap,
  const Map *corpusMap,
  const Map *hasValueMap
  )
{
  size_t pixels = (size_t) o->W * o->H;
  o->cpix = g_malloc0(4 * pixels);
  o->timg = g_malloc0(4 * pixels);
  o->hv0 = g_malloc0(pixels);
  for (guint y = 0; y < corpusMap->height; y++)
    for (guint x = 0; x < corpusMap->width; x++) {
      Coordinates c = {x, y};
      const Pixelel *p = pixmap_index(corpusMap, c) + FIRST_PIXELEL_INDEX;
      guint32 selected = isSelectedCorpus(c, corpusMap) ? 0xffu : 0;
      o->cpix[(size_t) y * o->W + x] = p[0] | (p[1] << 8) | (p[2] << 16) | (selected << 24);
      }
  for (guint y = 0; y < targetMap->height; y++)
    for (guint x = 0; x < targetMap->width; x++) {
      Coordinates c = {x, y};
      const Pixelel *p = pixmap_index(targetMap, c) + FIRST_PIXELEL_INDEX;
      o->timg[(size_t) y * o->W + x] = p[0] | (p[1] << 8) | (p[2] << 16);
      o->hv0[(size_t) y * o->W + x] = getHasValue(c, (Map*) hasValueMap) ? 1 : 0;
      }
}

static gboolean
refinerCuda(
  TImageSynthParameters *parameters,
  TFormatIndices* indices,
  Map* targetMap,
  Map* corpusMap,
  Map* hasValueMap,
  PointVector targetPoints,
  PointVector corpusPoints,
  PointVector sortedOffsets,
  GRand *prng,
  TPixelelMetricFunc corpusTargetMetric,
  void (*progressCallback)(int, void*),
  void *contextInfo,
  int* cancelFlag
  )
{
  gboolean verbose = getenv("RESYNTH_CUDA_LOG") != NULL;
  PrepOut o;
  memset(&o, 0, sizeof o);
  o.W = MAX(targetMap->width, corpusMap->width);
  o.H = MAX(targetMap->height, corpusMap->height);
  o.N = targetPoints->len;
  o.ncorp = corpusPoints->len;
  o.patch = parameters->patchSize;
  o.probes = parameters->maxProbeCount;
  o.nthreads = 1;

  const char *reason = cudaUnsupported(parameters, indices, o.W, o.H, o.N);
  if (reason) {
    if (verbose) fprintf(stderr, "resynthesizer: CPU engine (%s)\n", reason);
    return FALSE;
    }

  TCudaRun run = { sortedOffsets, g_rand_copy(prng), corpusPoints->len, 0, progressCallback, contextInfo, cancelFlag };
  o.priv = &run;

  TRepetionParameters repetitions;
  prepare_repetition_parameters(repetitions, targetPoints->len);
  o.npass = MAX_PASSES;
  for (int pass = 0; pass < MAX_PASSES; pass++) {
    o.passN[pass] = repetitions[pass][1];
    run.totalVisits += repetitions[pass][1];
    }

  cudaPackMaps(&o, targetMap, corpusMap, hasValueMap);
  for (int i = 0; i < 512; i++) o.metric[i] = corpusTargetMetric[i];
  o.tpos = g_malloc(sizeof(int32_t) * o.N);
  for (int i = 0; i < o.N; i++) {
    Coordinates c = g_array_index(targetPoints, Coordinates, i);
    o.tpos[i] = RESYNTH_PACK(c.x, c.y);
    }
  o.cpts = g_malloc(sizeof(int32_t) * o.ncorp);
  for (int i = 0; i < o.ncorp; i++) {
    Coordinates c = g_array_index(corpusPoints, Coordinates, i);
    guint32 p = o.cpix[(size_t) c.y * o.W + c.x];
    o.cpts[i] = RESYNTH_PACK(c.x, c.y);
    o.hist[p & 0xff]++;
    o.hist[256 + ((p >> 8) & 0xff)]++;
    o.hist[512 + ((p >> 16) & 0xff)]++;
    }
  o.histn = o.ncorp;

  int32_t *sources = g_malloc(sizeof(int32_t) * o.N);
  char message[300] = "";
  int status = resynthCudaRun(&o, sources, cudaTick, &run, message, sizeof message);
  if (status == 0)
    for (int i = 0; i < o.N; i++) {
      if (sources[i] < 0) continue;
      Coordinates position = g_array_index(targetPoints, Coordinates, i);
      Coordinates source = { sources[i] & 0xffff, (guint32) sources[i] >> 16 };
      setColor(indices, targetMap, position, corpusMap, source);
      }
  // A cancelled run counts as handled: the caller discards the result, and must not start over on the CPU.
  gboolean handled = status == 0 || status == 1;
  if (!handled) g_warning("resynthesizer: CUDA engine failed, using the CPU: %s", message);
  if (verbose) fprintf(stderr, "resynthesizer: %s\n", handled ? "CUDA engine" : "CPU engine (CUDA failed)");

  g_free(sources);
  g_free(o.cpts);
  g_free(o.tpos);
  g_free(o.hv0);
  g_free(o.timg);
  g_free(o.cpix);
  g_rand_free(run.prng);
  return handled;
}
