#pragma once
/* One run, from a prepared problem (host/prep.h) to the source chosen for every target. Used by the library and the command line tool. */
#include <utility>
#include <vector>
#include "host/clock.h"
#include "host/device_setup.h"
#include "host/options.h"
#include "host/random_stream.h"
#ifdef USE_CUDA
#include "kernels/round_driver.cuh"
#else
#include "host/emulated_driver.h"
#endif

enum { RUN_OK = 0, RUN_STOPPED = 1, RUN_PLAN_MISMATCH = 4, RUN_BROKEN = 5 };

struct RunOut {
  std::vector<int32_t> src;   /* per target, corpus point x | y<<16, or -1 */
  Ctl c; int window = 0, refills = 0; double t_plan = 0, t_setup = 0, t_random = 0, t_rounds = 0;
  std::vector<std::pair<double, unsigned long long>> timeline;   /* seconds since t0, pixel visits done */
};

static int engine_run(const Options &opt, PrepOut &o, EarlyUpload &early, double t0, RunOut &out)
{
  early.finish(o);
  const int32_t *tpos = dup(o.tpos, o.N); out.t_plan = o.t_plan;
#ifdef USE_CUDA
  if (!opt.host_plan) { out.t_plan = gpu_plan(o, opt.patch, tpos, early.nb, early.nj, early.nc); if (opt.plan_check && !plan_matches_host(o, opt.patch, early)) return RUN_PLAN_MISMATCH; }
#endif
  out.window = choose_window(opt, o.N); uint64_t most_draws; const uint64_t ring = choose_ring(opt, o, out.window, &most_draws);
  Dev d = setup_device(o, opt, out.window, ring, early); d.tpos = tpos;
  RandomRing random(o, d, opt, ring, most_draws); RoundDriver driver(d, opt);

  /* refill the ring, then rounds until it runs low or the last pass is committed */
  out.t_setup = now() - t0; Ctl c; d2h(&c, d.ctl, 1);
  while (c.status != ST_DONE) {
    random.fill(c.oP + ring); c.gend = random.end; c.status = ST_RUN;
    const double a = now(); c = driver.run(c); out.t_rounds += now() - a; out.refills++;
    out.timeline.push_back({now() - t0, (unsigned long long)c.committed});
    if (c.status == ST_BROKEN) {
      fprintf(stderr, "internal error: stream base %llu != committed draws %llu in round %llu\n",
              (unsigned long long)c.oP2, (unsigned long long)c.draws, (unsigned long long)c.rounds);
      return RUN_BROKEN; }
    if (c.status == ST_RUN) return RUN_STOPPED;
  }
  out.src.resize(o.N); d2h(out.src.data(), d.sv, out.src.size());
  out.c = c; out.t_random = random.seconds; driver.report();
  return RUN_OK;
}
