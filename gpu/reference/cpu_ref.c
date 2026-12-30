/* The original engine run over one local tile canvas; single-threaded unless built with -DREF_THREADED.
   argv: width height rgb.raw target.raw corpus.raw out.rgb patch probes */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "glibProxy.h"
#include "coordinates.h"
#include "engineTypes2.h"
#include "imageFormat.h"
#include "imageFormatIndicies.h"
#include "map.h"
#include "engineParams.h"
#include "engine.h"

static int read_exact(const char *path, unsigned char *dst, size_t n)
{
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); return 0; }
  size_t got = fread(dst, 1, n, f);
  int ok = (got == n && fgetc(f) == EOF);
  fclose(f);
  if (!ok) fprintf(stderr, "bad size %s (%zu/%zu)\n", path, got, n);
  return ok;
}

static double secs(struct timespec a, struct timespec b)
{
  return (double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec);
}

/* for tests/library.py: RESYNTH_TEST_CANCEL cancels on the first progress call */
static int cancelled = 0;
static void no_progress(int percent, void *ctx) { (void)percent; (void)ctx; if (getenv("RESYNTH_TEST_CANCEL")) cancelled = 1; }

void store_betterment_stats(tBettermentKind kind) { (void)kind; }
void reset_color_change(void) {}
void integrate_color_change(Coordinates p, TFormatIndices *i, Map *t, Map *c, Coordinates b)
{ (void)p; (void)i; (void)t; (void)c; (void)b; }
void print_pass_stats(gint pass, gint targets, gint improved)
{ (void)pass; (void)targets; (void)improved; }
void print_processor_time(void) {}
#ifdef REF_THREADED
void debug(const char *message) { (void)message; }
#endif

int main(int argc, char **argv)
{
  if (argc != 9) {
    fprintf(stderr, "usage: %s w h rgb.raw target.raw corpus.raw out.rgb patch probes\n", argv[0]);
    return 2;
  }
  unsigned int w = (unsigned int)strtoul(argv[1], NULL, 10);
  unsigned int h = (unsigned int)strtoul(argv[2], NULL, 10);
  unsigned int patch = (unsigned int)strtoul(argv[7], NULL, 10);
  unsigned int probes = (unsigned int)strtoul(argv[8], NULL, 10);
  size_t pixels = (size_t)w * h;
  unsigned char *rgb = malloc(pixels * 3);
  unsigned char *tmask = malloc(pixels);
  unsigned char *cmask = malloc(pixels);
  if (!rgb || !tmask || !cmask) { perror("malloc"); return 2; }
  if (!read_exact(argv[3], rgb, pixels * 3) ||
      !read_exact(argv[4], tmask, pixels) ||
      !read_exact(argv[5], cmask, pixels)) return 2;

  Map target_map, corpus_map;
  new_pixmap(&target_map, w, h, 4);
  new_pixmap(&corpus_map, w, h, 4);
  size_t target_count = 0, corpus_count = 0;
  for (size_t i = 0; i < pixels; ++i) {
    Pixelel *tp = (Pixelel *)(void *)target_map.data->data + i * 4;
    Pixelel *cp = (Pixelel *)(void *)corpus_map.data->data + i * 4;
    tp[0] = tmask[i];
    cp[0] = cmask[i];
    for (unsigned int c = 0; c < 3; ++c) {
      tp[c + 1] = rgb[i * 3 + c];
      cp[c + 1] = rgb[i * 3 + c];
    }
    target_count += tmask[i] == 255;
    corpus_count += cmask[i] == 255;
  }
  free(tmask); free(cmask);

  /* RESYNTH_TEST_CROP="x y w h": a corpus image of its own size */
  const char *crop = getenv("RESYNTH_TEST_CROP");
  unsigned int cx, cy, cw, ch;
  if (crop && sscanf(crop, "%u %u %u %u", &cx, &cy, &cw, &ch) == 4) {
    Map part;
    new_pixmap(&part, cw, ch, 4);
    for (unsigned int y = 0; y < ch; ++y)
      memcpy((Pixelel *)(void *)part.data->data + (size_t)y * cw * 4,
             (Pixelel *)(void *)corpus_map.data->data + ((size_t)(y + cy) * w + cx) * 4, (size_t)cw * 4);
    free_map(&corpus_map);
    corpus_map = part;
  }

  TFormatIndices indices;
  if (prepareImageFormatIndicesFromFormatType(&indices, T_RGB)) return 1;
  TImageSynthParameters p;
  setDefaultParams(&p);
  const char *context = getenv("RESYNTH_TEST_CONTEXT");
  p.matchContextType = context ? atoi(context) : 5;      /* 5: uncrop ordering */
  p.mapWeight = 0.0f;
  p.sensitivityToOutliers = 0.117f;
  p.patchSize = (int)patch;
  p.maxProbeCount = (int)probes;

  struct timespec a, b;
  clock_gettime(CLOCK_MONOTONIC, &a);
  int error = engine(p, &indices, &target_map, &corpus_map, no_progress, NULL, &cancelled);
  clock_gettime(CLOCK_MONOTONIC, &b);

  FILE *out = fopen(argv[6], "wb");
  if (!out) { perror(argv[6]); return 2; }
  unsigned char *row = malloc((size_t)w * 3);
  for (unsigned int y = 0; y < h; ++y) {
    for (unsigned int x = 0; x < w; ++x) {
      Pixelel *px = (Pixelel *)(void *)target_map.data->data + ((size_t)y * w + x) * 4;
      row[x * 3] = px[1]; row[x * 3 + 1] = px[2]; row[x * 3 + 2] = px[3];
    }
    fwrite(row, 1, (size_t)w * 3, out);
  }
  free(row);
  fclose(out);
  printf("error=%d cancelled=%d dims=%ux%u targets=%zu corpus=%zu patch=%u probes=%u seconds=%.6f\n",
         error, cancelled, w, h, target_count, corpus_count, patch, probes, secs(a, b));
  free(rgb);
  free_map(&target_map);
  free_map(&corpus_map);
  return error ? 1 : 0;
}
