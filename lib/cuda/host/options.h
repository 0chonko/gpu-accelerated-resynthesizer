#pragma once
/* Command line and the ENGINE_* environment variables. None of them can change the output, only speed and diagnostics. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct Options {
  int W, H, patch, probes;
  const char *rgb, *target, *corpus, *out;
  int window = 0;             /* ENGINE_WINDOW: speculative window, 0 = from the number of targets */
  uint64_t ring = 32u << 20;  /* ENGINE_CHUNK: random numbers kept on the device; 1 = smallest legal ring, many pauses (stress test) */
  int batch = 32;             /* ENGINE_BATCH: most rounds launched before looking at the result */
  bool host_rng = false;      /* ENGINE_RNG=host: random numbers from GLib instead of the GPU generator */
  bool rng_check = false;     /* ENGINE_RNG_CHECK: compare the first 4M GPU random numbers with GLib */
  bool host_plan = false;     /* ENGINE_HOST_PLAN: neighbour lists on the CPU */
  bool plan_check = false;    /* ENGINE_PLAN_CHECK: compare the GPU neighbour lists with the CPU ones */
  bool phase_time = false;    /* ENGINE_PHASETIME: time every kernel of every round (slower) */
  const char *timeline = 0;   /* ENGINE_TIMELINE: file for "seconds, pixel visits done" after every refill (tools/animation) */
  bool verify = false;        /* ENGINE_VERIFY: CPU emulation only, recheck every commit sequentially */
  int (*tick)(void *, uint64_t) = 0; void *tick_ctx = 0;   /* called between launches with pixels done; 0 stops the run */
};

static bool parse_options(int argc, char **argv, Options &o)
{
  if (argc != 9) { fprintf(stderr, "usage: %s WIDTH HEIGHT rgb.raw target.raw corpus.raw out.rgb PATCH PROBES\n", argv[0]); return false; }
  o.W = atoi(argv[1]); o.H = atoi(argv[2]); o.rgb = argv[3]; o.target = argv[4]; o.corpus = argv[5]; o.out = argv[6]; o.patch = atoi(argv[7]); o.probes = atoi(argv[8]);
  if (o.W < 1 || o.H < 1) { fprintf(stderr, "width and height must be positive\n"); return false; }
  if (o.patch < 1 || o.patch > 64) { fprintf(stderr, "patch must be 1..64\n"); return false; }
  if (o.probes < 1 || o.probes > 65535) { fprintf(stderr, "probes must be 1..65535\n"); return false; }
  const char *e;
  if ((e = getenv("ENGINE_WINDOW"))) o.window = atoi(e);
  if ((e = getenv("ENGINE_CHUNK"))) o.ring = strtoull(e, 0, 10);
  if ((e = getenv("ENGINE_BATCH"))) o.batch = atoi(e);
  if ((e = getenv("ENGINE_RNG"))) o.host_rng = !strcmp(e, "host");
  o.rng_check = getenv("ENGINE_RNG_CHECK"); o.host_plan = getenv("ENGINE_HOST_PLAN"); o.plan_check = getenv("ENGINE_PLAN_CHECK");
  o.phase_time = getenv("ENGINE_PHASETIME"); o.verify = getenv("ENGINE_VERIFY"); o.timeline = getenv("ENGINE_TIMELINE");
#ifndef USE_CUDA
  o.host_plan = o.host_rng = true;
#endif
  return true;
}

/* window size: a power of two near 2.5 * sqrt(targets), 16..8192 (measured optimum on brick and on the full page) */
static int choose_window(const Options &o, size_t targets)
{
  int want = o.window;
  if (!want) { int e = (int)floor(log2(2.5 * sqrt((double)targets)) + 0.3); want = 1 << (e < 6 ? 6 : e > 13 ? 13 : e); }
  int w = 16; while (w < want && w < 8192) w <<= 1;
  return w;
}
