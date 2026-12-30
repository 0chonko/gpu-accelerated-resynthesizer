#pragma once
/* Raw image files: 8-bit RGB, and masks with one byte per pixel (255 = selected). */
#include <stdint.h>
#include <stdio.h>
#include <vector>
#include "options.h"

struct Problem { std::vector<uint8_t> rgb, target, corpus; size_t targets = 0, corpus_pixels = 0; };

static bool read_exact(const char *path, std::vector<uint8_t> &dst, size_t n)
{
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); return false; }
  dst.resize(n); size_t got = fread(dst.data(), 1, n, f); bool ok = got == n && fgetc(f) == EOF; fclose(f);
  if (!ok) fprintf(stderr, "bad size %s (%zu/%zu)\n", path, got, n);
  return ok;
}
static bool load_problem(const Options &o, Problem &p)
{
  const size_t pixels = (size_t)o.W * o.H;
  if (!read_exact(o.rgb, p.rgb, pixels * 3) || !read_exact(o.target, p.target, pixels) || !read_exact(o.corpus, p.corpus, pixels)) return false;
  for (size_t i = 0; i < pixels; i++) { p.targets += p.target[i] == 255; p.corpus_pixels += p.corpus[i] == 255; }
  return true;
}
static bool save_rgb(const char *path, const std::vector<uint32_t> &px)
{
  std::vector<uint8_t> b(px.size() * 3);
  for (size_t i = 0; i < px.size(); i++) { b[i * 3] = px[i] & 255; b[i * 3 + 1] = (px[i] >> 8) & 255; b[i * 3 + 2] = (px[i] >> 16) & 255; }
  FILE *f = fopen(path, "wb");
  if (!f) { perror(path); return false; }
  bool ok = fwrite(b.data(), 1, b.size(), f) == b.size(); ok = fclose(f) == 0 && ok;
  if (!ok) fprintf(stderr, "could not write %s\n", path);
  return ok;
}
