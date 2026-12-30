#pragma once
/* Launches rounds until the run is done or needs more random numbers. One round is recorded as a CUDA graph and launched in batches. */
#include <vector>
#include "../host/memory.h"
#include "../host/options.h"
#include "probe_kernels.cuh"
#include "round_kernels.cuh"

class RoundDriver {
  enum { NPHASE = 8 };
  const Dev d; const Options &opt; cudaStream_t st; cudaGraph_t graph; cudaGraphExec_t exec;
  int sms, grid; dim3 big_grid; std::vector<cudaEvent_t> ev; double acc[NPHASE] = {0}; long long timed_rounds = 0;

  void enqueue_round()
  {
    int p = 0; auto mark = [&]() { if (opt.phase_time) CK(cudaEventRecord(ev[p], st)); p++; };
    mark();
    q_AB<<<grid, BS, 0, st>>>(d); mark();
    q_C<<<grid, BS, 0, st>>>(d); mark();
    q_D<<<grid, BS, 0, st>>>(d); mark();
    q_E<<<grid, BS, 0, st>>>(d); mark();
    q_FS<<<grid, BS, 0, st>>>(d); mark();
    q_G<<<grid, BS, 0, st>>>(d); mark();
    if (d.kb) {
      PK a{d.tinfo, d.idxb, d.outk, FeTile42{d.ctile, d.cx0, d.cy0, d.cbw, d.cbh, d.ctw}, d.metric256, d.probes, d.ctl};
      if (d.ksel == 2) k1_big<<<big_grid, 64, 0, st>>>(a); else k1_pp<<<16 * sms, 256, 0, st>>>(a);
    } else q_H<<<grid, BS, 0, st>>>(d);
    mark();
    q_IZ<<<grid, BS, 0, st>>>(d); mark();
    CK(cudaGetLastError());
  }
  void timed_round()
  {
    enqueue_round(); CK(cudaStreamSynchronize(st)); timed_rounds++;
    for (int p = 0; p < NPHASE; p++) { float ms; CK(cudaEventElapsedTime(&ms, ev[p], ev[p + 1])); acc[p] += ms; }
  }
  /* about as many rounds as the ring can feed; a paused round still costs a launch.  Only a guess, any number is correct. */
  int rounds_to_launch(const Ctl &c) const
  {
    const uint64_t per_round = c.rounds ? c.oP / c.rounds : 0, ahead = 2ull * (d.Wn + 2) * d.probes; if (!per_round) return opt.batch;
    const uint64_t left = c.gend > c.oP + ahead ? c.gend - c.oP - ahead : 0, n = left / per_round + 1;
    return n < (uint64_t)opt.batch ? (int)n : opt.batch;
  }
public:
  RoundDriver(const Dev &d_, const Options &o) : d(d_), opt(o)
  {
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0)); sms = prop.multiProcessorCount; grid = 8 * sms;
    big_grid = dim3(d.probes > 448 ? 8 : (d.probes + 63) / 64, d.Wn < 1024 ? d.Wn : 1024);   /* at most 64 probes per block, one per thread */
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    if (opt.phase_time) { ev.resize(NPHASE + 1); for (auto &e : ev) CK(cudaEventCreate(&e)); return; }
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal)); enqueue_round();
    CK(cudaStreamEndCapture(st, &graph)); CK(cudaGraphInstantiate(&exec, graph, 0));
  }
  ~RoundDriver()
  {
    if (!opt.phase_time) { cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); }
    for (auto &e : ev) cudaEventDestroy(e);
    cudaStreamDestroy(st);
  }
  Ctl run(Ctl c)
  {
#ifdef TEST_UNORDERED_UPLOAD   /* fault injection: the bug described in docs/DESIGN.md; the check in ph_Z must catch it */
    CK(cudaMemcpy(d.ctl, &c, sizeof c, cudaMemcpyHostToDevice));
#else
    /* Must be ordered before the kernels: on the default stream the copy may land after the first kernels have read the old status. */
    CK(cudaMemcpyAsync(d.ctl, &c, sizeof c, cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st));
#endif
    do {
      if (opt.phase_time) timed_round();
      else { for (int n = rounds_to_launch(c); n > 0; n--) CK(cudaGraphLaunch(exec, st)); CK(cudaStreamSynchronize(st)); }
      d2h(&c, d.ctl, 1);
      if (opt.tick && !opt.tick(opt.tick_ctx, c.committed)) break;
    } while (c.status == ST_RUN);
    return c;
  }
  void report() const
  {
    if (!timed_rounds) return;
    static const char *name[NPHASE] = {"A+B window", "C check", "D commit", "E select", "F candidates", "G probe set-up", "H probes", "I+Z finish"};
    double tot = 0; for (double a : acc) tot += a;
    fprintf(stderr, "PHASETIME rounds=%lld total/round=%.1f us (includes launch gaps)\n", timed_rounds, 1000 * tot / timed_rounds);
    for (int p = 0; p < NPHASE; p++) fprintf(stderr, "PHASETIME  %-14s %7.1f us\n", name[p], 1000 * acc[p] / timed_rounds);
  }
};
