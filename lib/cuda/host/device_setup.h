#pragma once
/* Fills the Dev struct: input maps, neighbour lists, per-target state, the window's work arrays and the probe kernels' corpus copy. */
#include <stdexcept>
#include <thread>
#include <vector>
#include "../core/state.h"
#include "memory.h"
#include "options.h"
#include "prep.h"
#ifdef USE_CUDA
#include "../kernels/plan.cuh"
#endif

/* Uploads that do not depend on the target order. They run on a thread while the host sorts the order; the CUDA context is created on
   another thread while the host reads the masks. */
struct EarlyUpload {
  std::thread init, upload; bool started = false; double t_init = 0; int patch; std::string error;
  ~EarlyUpload() { if (upload.joinable()) upload.join(); if (init.joinable()) init.join(); }
  uint32_t *cpix = 0, *timg = 0; int32_t *cpts = 0, *nb[2] = {0, 0}, *nj[2] = {0, 0}; uint8_t *nc[2] = {0, 0};
  explicit EarlyUpload(int patch_) : patch(patch_)
  {
#ifdef USE_CUDA
    init = std::thread([this]() { double a = now(); cudaFree(0); t_init = now() - a; });
#endif
  }
  static void on_pack(PrepOut *o, void *self)
  {
    EarlyUpload *e = (EarlyUpload *)self; e->started = true;
    e->upload = std::thread([o, e]() { e->init.join(); try { e->run(*o); } catch (const std::exception &x) { e->error = x.what(); } });
  }
  void run(const PrepOut &o)
  {
    const size_t pixels = (size_t)o.W * o.H;
    cpix = dup(o.cpix, pixels); timg = dup(o.timg, pixels); cpts = dup(o.cpts, o.ncorp);
    for (int t = 0; t < 2; t++) {
      if (o.nb[t]) { nb[t] = dup(o.nb[t], (size_t)o.N * patch); nj[t] = dup(o.nj[t], (size_t)o.N * patch); nc[t] = dup(o.nc[t], o.N); }
      else { nb[t] = dalloc<int32_t>((size_t)o.N * patch, false); nj[t] = dalloc<int32_t>((size_t)o.N * patch, false); nc[t] = dalloc<uint8_t>(o.N, false); }
    }
  }
  void finish(const PrepOut &o)
  {
    if (started) upload.join(); else { if (init.joinable()) init.join(); run(o); }
    if (!error.empty()) throw std::runtime_error(error);
  }
};

#ifdef USE_CUDA
/* test: every entry of the GPU neighbour lists against the host's */
static bool plan_matches_host(const PrepOut &o, int patch, const EarlyUpload &e)
{
  long bad = 0; size_t tot = 0;
  for (int t = 0; t < 2; t++) {
    std::vector<int32_t> nb((size_t)o.N * patch), nj((size_t)o.N * patch); std::vector<uint8_t> nc(o.N);
    d2h(nb.data(), e.nb[t], nb.size()); d2h(nj.data(), e.nj[t], nj.size()); d2h(nc.data(), e.nc[t], nc.size());
    for (int i = 0; i < o.N; i++) {
      if (nc[i] != o.nc[t][i]) { bad++; continue; }
      for (int k = 0; k < nc[i]; k++) { size_t q = (size_t)i * patch + k; tot++; if (nb[q] != o.nb[t][q] || nj[q] != o.nj[t][q]) bad++; }
    }
  }
  fprintf(stderr, "PLANCHECK %s: %zu entries compared, %ld mismatches\n", bad ? "FAIL" : "ok", tot, bad);
  return bad == 0;
}
#endif

/* expected cost of each channel value against the corpus colours: the most telling neighbour is compared first */
static float *order_weights(const PrepOut &o)
{
  std::vector<float> w(768); const double n = o.histn > 0 ? (double)o.histn : 1;
  for (int ch = 0; ch < 3; ch++) for (int v = 0; v < 256; v++) {
    double e = 0; for (int u = 0; u < 256; u++) e += (double)o.hist[ch * 256 + u] * o.metric[256 + v - u];
    w[ch * 256 + v] = (float)(e / n); }
  return dup(w.data(), 768);
}

/* corpus for the probe kernels: cropped to its bounding box and stored in 4x2-pixel tiles; a full rectangle also needs no point list */
static void setup_probe_corpus(const PrepOut &o, Dev &d)
{
  const int W = o.W, H = o.H; int x0 = 1 << 30, y0 = 1 << 30, x1 = -1, y1 = -1; size_t n = 0;
  for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if ((o.cpix[(size_t)y * W + x] >> 24) == 255) {
    n++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (n == 0) x0 = y0 = x1 = y1 = 0;
  d.cx0 = x0; d.cy0 = y0; d.cbw = x1 - x0 + 1; d.cbh = y1 - y0 + 1; d.ctw = (d.cbw + 3) / 4;
  d.crect = n == (size_t)d.cbw * d.cbh && n == (size_t)o.ncorp; d.cmagic = ((uint64_t)1 << 40) / (uint64_t)d.cbw + 1;   /* division by multiplication, checked for every index */
  if (d.crect) for (uint32_t i = 0; i < (uint32_t)o.ncorp; i++) if ((uint32_t)(((uint64_t)i * d.cmagic) >> 40) != i / (uint32_t)d.cbw) { d.crect = 0; break; }
  std::vector<uint32_t> tile((size_t)d.ctw * ((d.cbh + 1) / 2) * 8, 0);
  for (int y = 0; y < d.cbh; y++) for (int x = 0; x < d.cbw; x++) {
    uint32_t p = o.cpix[(size_t)(y + y0) * W + x + x0]; if ((p >> 24) != 255) p = 0;
    tile[((size_t)(y >> 1) * d.ctw + (x >> 2)) * 8 + ((y & 1) << 2) + (x & 3)] = p; }
  d.ctile = dup(tile.data(), tile.size());
  d.ksel = tile.size() * 4 > (6u << 20) ? 2 : 1;   /* k1_big once the corpus no longer fits the GPU's L2 cache */
  d.sord = d.ksel == 2;
}

static Dev setup_device(const PrepOut &o, const Options &opt, int window, uint64_t ring, const EarlyUpload &e)
{
  Dev d; memset(&d, 0, sizeof d); const size_t pixels = (size_t)o.W * o.H, Wn = window, ns = Wn * opt.patch;
  d.W = o.W; d.H = o.H; d.N = o.N; d.ncorp = o.ncorp; d.P = opt.patch; d.probes = opt.probes; d.npass = o.npass; d.Wn = window; d.wm = window - 1; d.smask = ring - 1;
  for (int i = 0; i < 6; i++) d.passN[i] = o.passN[i];
  d.cpix = e.cpix; d.timg = e.timg; d.cpts = e.cpts;
  for (int t = 0; t < 2; t++) { d.nb[t] = e.nb[t]; d.nj[t] = e.nj[t]; d.nc[t] = e.nc[t]; }
  d.metric = dup(o.metric, 512); d.metric256 = dup(o.metric + 256, 256); d.wtab = order_weights(o);
  d.stream = dalloc<uint32_t>(ring, false);
  /* per target and per pixel */
  { std::vector<int32_t> none(o.N, -1); d.sv = dup(none.data(), none.size()); d.old = dup(none.data(), none.size()); }
  { std::vector<uint16_t> all(o.N, (uint16_t)opt.probes); d.lastDraws = dup(all.data(), all.size()); }
  { std::vector<uint32_t> inf(pixels, INF32); d.fmW = dup(inf.data(), pixels); }
  d.rprob = dalloc<uint64_t>(pixels);
  /* window ring */
  d.srcp = dalloc<int32_t>(ns); d.soff = dalloc<int32_t>(ns); d.cand = dalloc<int32_t>(ns); d.marks = dalloc<int32_t>(ns); d.roff = dalloc<int32_t>(ns);
  d.pix = dalloc<uint32_t>(ns); d.rpix = dalloc<uint32_t>(ns); d.cscore = dalloc<uint32_t>(ns); d.touched = dalloc<uint32_t>(ns); d.cskip = dalloc<uint8_t>(ns);
  d.hbest = dalloc<uint32_t>(Wn); d.rdraws = dalloc<uint32_t>(Wn); d.kindf = dalloc<uint32_t>(Wn);
  d.hpt = dalloc<int32_t>(Wn);
  d.perf = dalloc<uint8_t>(Wn); d.nm = dalloc<uint8_t>(Wn); d.estop = dalloc<uint8_t>(Wn); d.evald = dalloc<uint8_t>(Wn); d.rd = dalloc<uint8_t>(Wn);
  d.rnb = dalloc<uint8_t>(Wn); d.kindb = dalloc<uint8_t>(Wn); d.pperf = dalloc<uint8_t>(Wn);
  { std::vector<uint8_t> none(Wn, 255); d.pdeps = dup(none.data(), Wn); }
  d.skip = dalloc<uint64_t>(Wn); d.skey = dalloc<uint64_t>(Wn); d.offused = dalloc<int64_t>(Wn);
  d.gscr = dalloc<uint32_t>(Wn); d.offB = dalloc<uint64_t>(Wn + 1); d.offG = dalloc<uint64_t>(Wn + 1);
  d.setlist = dalloc<uint32_t>(Wn); d.rlist = dalloc<uint32_t>(Wn); d.predlist = dalloc<uint32_t>(Wn);
  /* probe batches; other patch sizes and probe counts use the generic kernel q_H */
  d.tinfo = dalloc<TInfo>(Wn); d.idxb = dalloc<uint32_t>(Wn * NPR); d.outk = dalloc<uint32_t>(Wn); d.rpos = dalloc<uint32_t>(Wn);
  d.kb = opt.patch <= 16 && opt.probes <= NPR;
#ifdef USE_CUDA
  d.worder = 1;
#endif
  if (d.kb) setup_probe_corpus(o, d);
  Ctl c; memset(&c, 0, sizeof c); c.status = ST_RUN; c.E = (uint32_t)o.passN[0]; c.firstbad = INF32;
  d.ctl = dup(&c, 1);
  return d;
}
