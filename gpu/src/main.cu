/* Exact GPU Resynthesizer: fills the target pixels of an image and writes the same bytes as the single-threaded CPU engine.
   docs/DESIGN.md explains the method.  Exit codes: 0 ok, 1 preparation error, 2 usage or file error, 3 CUDA error, 5 failed self-check
   (no image is written). */
#include <utility>
#include <vector>
#include "host/clock.h"
#include "host/device_setup.h"
#include "host/image_io.h"
#include "host/options.h"
#include "host/random_stream.h"
#ifdef USE_CUDA
#include "cuda/round_driver.cuh"
static const char *const MODE = "cuda";
#else
#include "host/emulated_driver.h"
static const char *const MODE = "emu";
#endif

/* the target image with every filled pixel copied from its source */
static std::vector<uint32_t> compose(const PrepOut &o, const Dev &d)
{
  std::vector<int32_t> src(o.N); d2h(src.data(), d.sv, src.size());
  std::vector<uint32_t> px(o.timg, o.timg + (size_t)o.W * o.H);
  for (int i = 0; i < o.N; i++) if (src[i] >= 0) px[(size_t)uy(o.tpos[i]) * o.W + ux(o.tpos[i])] = o.cpix[(size_t)uy(src[i]) * o.W + ux(src[i])] & 0xffffffu;
  return px;
}

int main(int argc, char **argv)
{
  Options opt; Problem prob; PrepOut o;
  if (!parse_options(argc, argv, opt) || !load_problem(opt, prob)) return 2;

  /* prepare: maps and target order on the host, neighbour lists on the GPU */
  const double t0 = now(); EarlyUpload early(opt.patch); const bool want_host_plan = opt.host_plan || opt.plan_check;
  const int err = prep_run(opt.W, opt.H, prob.rgb.data(), prob.target.data(), prob.corpus.data(), opt.patch, opt.probes, want_host_plan, &o,
                           want_host_plan ? nullptr : EarlyUpload::on_pack, &early);
  if (err) { fprintf(stderr, "prep error %d\n", err); if (early.init.joinable()) early.init.join(); return 1; }
  const double t1 = now(); early.finish(o);
  const int32_t *tpos = dup(o.tpos, o.N); double t_plan = o.t_plan;
#ifdef USE_CUDA
  if (!opt.host_plan) { t_plan = gpu_plan(o, opt.patch, tpos, early.nb, early.nj, early.nc); if (opt.plan_check && !plan_matches_host(o, opt.patch, early)) return 5; }
#endif
  const int window = choose_window(opt, prob.targets); uint64_t most_draws; const uint64_t ring = choose_ring(opt, o, window, &most_draws);
  Dev d = setup_device(o, opt, window, ring, early); d.tpos = tpos;
  RandomRing random(o, d, opt, ring, most_draws); RoundDriver driver(d, opt);

  /* run: refill the ring, then rounds until it runs low or the last pass is committed */
  const double t2 = now(); double t_rounds = 0; int pauses = 0; Ctl c; d2h(&c, d.ctl, 1); std::vector<std::pair<double, unsigned long long>> timeline;
  while (c.status != ST_DONE) {
    random.fill(c.oP + ring); c.gend = random.end; c.status = ST_RUN;
    const double a = now(); c = driver.run(c); t_rounds += now() - a; pauses++; timeline.push_back({now() - t0, (unsigned long long)c.committed});
    if (c.status == ST_BROKEN) {
      fprintf(stderr, "internal error: stream base %llu != committed draws %llu in round %llu; no output written\n",
              (unsigned long long)c.oP2, (unsigned long long)c.draws, (unsigned long long)c.rounds);
      return 5; }
  }
  const std::vector<uint32_t> px = compose(o, d); const double seconds = now() - t0;
  if (!save_rgb(opt.out, px)) return 2;
  if (opt.timeline) {
    FILE *f = fopen(opt.timeline, "w"); if (!f) { perror(opt.timeline); return 2; }
    for (auto &p : timeline) fprintf(f, "%.6f %llu\n", p.first, p.second);
    fprintf(f, "%.6f %llu\n", seconds, (unsigned long long)c.committed); fclose(f); }

  driver.report();
  printf("error=0 cancelled=0 dims=%dx%d targets=%zu corpus=%zu patch=%d probes=%d seconds=%.6f mode=%s\n",
         opt.W, opt.H, prob.targets, prob.corpus_pixels, opt.patch, opt.probes, seconds, MODE);
  fprintf(stderr, "stages: cuda_init=%.3f prep=%.3f (order=%.3f) plan=%.3f setup_total=%.3f random=%.3f rounds=%.3f\n",
          early.t_init, t1 - t0, o.t_order, t_plan, t2 - t0, random.seconds, t_rounds);
  fprintf(stderr, "run: window=%d rounds=%llu committed=%llu evaluated=%llu redone=%llu redone_probes=%llu perfect=%llu draws=%llu refills=%d passes=%u\n",
          window, (unsigned long long)c.rounds, (unsigned long long)c.committed, (unsigned long long)c.firstEv, (unsigned long long)c.redoH,
          (unsigned long long)c.redoR, (unsigned long long)c.perfectEv, (unsigned long long)c.draws, pauses, c.pass + 1);
  return 0;
}
