#pragma once
/* The one random stream of the CPU engine, kept on the device as a ring indexed by absolute position. */
#include <memory>
#include <vector>
#include "../core/state.h"
#include "clock.h"
#include "memory.h"
#include "options.h"
#include "prep.h"
#ifdef USE_CUDA
#include "../rng/mtstream.cuh"
#endif

/* ring size: at least two launches ahead, never more than any run can draw, a power of two */
static uint64_t choose_ring(const Options &opt, const PrepOut &o, int window, uint64_t *most_draws)
{
  uint64_t most = 0; for (int i = 0; i < o.npass; i++) most += (uint64_t)o.passN[i] * opt.probes;
  const uint64_t need = 4ull * (window + 2) * opt.probes; uint64_t ring = opt.ring < most ? opt.ring : most;
  if (ring < need) ring = need;
  uint64_t r = 1; while (r < ring) r <<= 1;
  *most_draws = most; return r;
}

#ifdef USE_CUDA
enum { MT_JUMP = 1 << 17, MT_SUBSTREAMS = 128 };   /* must match rng/mtjump_gen.cpp */
#ifdef JUMP_TABLE_EMBEDDED
#include "mtjump_table.h"   /* made by the build from rng/mtjump_gen.cpp */
#define JUMP_TABLE_PATH "(built in)"
#endif
static bool load_jump_table(const char *path, mts_jump *J)
{
#ifdef JUMP_TABLE_EMBEDDED
  FILE *f = path ? fopen(path, "rb") : fmemopen((void *)mtjump_table, sizeof mtjump_table, "rb");
#else
  FILE *f = fopen(path ? path : JUMP_TABLE_PATH, "rb");
#endif
  if (!f) return false;
  uint64_t h[3]; bool ok = fread(h, 8, 3, f) == 3 && h[0] == 0x4d544a554d50ull && h[1] == MT_JUMP && h[2] == MT_SUBSTREAMS;
  if (ok) {
    ok = fread(&J->phi, sizeof(mts_poly), 1, f) == 1 && fread(&J->tL, sizeof(mts_poly), 1, f) == 1; J->L = h[1]; J->g.resize(MT_SUBSTREAMS + 1);
    for (auto &g : J->g) ok = ok && fread(&g, sizeof(mts_poly), 1, f) == 1; }
  fclose(f); return ok;
}
#endif

struct RandomRing {
  PrepOut &o; const Dev &d; uint64_t ring, end = 0; double seconds = 0; std::vector<uint32_t> host;
#ifdef USE_CUDA
  std::unique_ptr<mts_stream> gen; cudaStream_t gen_stream = 0;
  ~RandomRing() { gen.reset(); if (gen_stream) cudaStreamDestroy(gen_stream); }
#endif
  RandomRing(PrepOut &o_, const Dev &d_, const Options &opt, uint64_t ring_, uint64_t most_draws) : o(o_), d(d_), ring(ring_)
  {
    double a = now();
#ifdef USE_CUDA
    if (!opt.host_rng) start_gpu(opt, most_draws);
    if (!gen) host.resize(ring);
#else
    (void)opt; (void)most_draws; host.resize(ring);
#endif
    seconds = now() - a;
  }
  void fill(uint64_t upto)   /* makes positions [end, upto) available; returns after they are on the device */
  {
    double a = now();
    while (end < upto) {
      const uint64_t pos = end & (ring - 1); uint64_t k1 = end + (ring - pos); if (k1 > upto) k1 = upto;
#ifdef USE_CUDA
      if (gen) mts_produce(gen.get(), end, k1, d.stream + pos);
      else { rng_fill(&o, host.data() + pos, k1 - end); CK(cudaMemcpy(d.stream + pos, host.data() + pos, (k1 - end) * 4, cudaMemcpyHostToDevice)); }
      CK(cudaDeviceSynchronize());   /* the rounds run on a non-blocking stream, which nothing else orders after this one */
#else
      rng_fill(&o, d.stream + pos, k1 - end);
#endif
      end = k1;
    }
    seconds += now() - a;
  }
#ifdef USE_CUDA
  void start_gpu(const Options &opt, uint64_t most_draws)
  {
    CK(cudaStreamCreateWithFlags(&gen_stream, cudaStreamNonBlocking)); const cudaStream_t st = gen_stream;
    uint32_t mt[624], mti; rng_state(&o, mt, &mti);
    std::unique_ptr<mts_jump> J(new mts_jump); const char *path = getenv("ENGINE_JUMP_TABLE");
    if (!load_jump_table(path, J.get())) {
      fprintf(stderr, "jump table %s missing: computing it (about 2 s)\n", path ? path : JUMP_TABLE_PATH);
      if (!mts_jump_init(J.get(), MT_JUMP, MT_SUBSTREAMS)) { fprintf(stderr, "GPU random numbers unavailable, using the CPU\n"); return; } }
    auto make = [&]() { return new mts_stream_ctl(mt, mti, o.ncorp, MT_JUMP, MT_SUBSTREAMS, 1, new mts_jump(*J), st); };
    mts_stream_ctl *g = make();
    if (opt.rng_check) { check_against_glib(g); delete g; g = make(); }
    if (most_draws > (1ull << 30)) g->ops.enable_sparse(g->jump);   /* kept start windows need 327M numbers of history before they pay */
    gen.reset(g);
    CK(cudaDeviceSynchronize());   /* the generator's state went up on the default stream, its kernels run on a non-blocking one */
  }
  void check_against_glib(mts_stream *g)
  {
    const uint64_t n = 4u << 20; uint32_t *buf = dalloc<uint32_t>(n, false); std::vector<uint32_t> a(n), b(n);
    CK(cudaDeviceSynchronize()); mts_produce(g, 0, n, buf); CK(cudaDeviceSynchronize()); d2h(a.data(), buf, n); rng_peek(&o, b.data(), n);
    size_t bad = 0; for (uint64_t i = 0; i < n; i++) bad += a[i] != b[i];
    fprintf(stderr, "rng check: %llu draws, %zu mismatches vs GLib\n", (unsigned long long)n, bad); cudaFree(buf);
  }
#endif
};
