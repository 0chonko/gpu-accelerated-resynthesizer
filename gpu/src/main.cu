/* Exact GPU Resynthesizer: fills the target pixels of an image and writes the same bytes as the single-threaded CPU engine.
   docs/DESIGN.md explains the method.  Exit codes: 0 ok, 1 preparation error, 2 usage or file error, 3 CUDA error, 5 failed self-check
   (no image is written). */
#include "host/image_io.h"
#include "run.h"
#ifdef USE_CUDA
static const char *const MODE = "cuda";
#else
static const char *const MODE = "emu";
#endif

/* the target image with every filled pixel copied from its source */
static std::vector<uint32_t> compose(const PrepOut &o, const std::vector<int32_t> &src)
{
  std::vector<uint32_t> px(o.timg, o.timg + (size_t)o.W * o.H);
  for (int i = 0; i < o.N; i++) if (src[i] >= 0) px[(size_t)uy(o.tpos[i]) * o.W + ux(o.tpos[i])] = o.cpix[(size_t)uy(src[i]) * o.W + ux(src[i])] & 0xffffffu;
  return px;
}

static int run(int argc, char **argv)
{
  Options opt; Problem prob; PrepOut o;
  if (!parse_options(argc, argv, opt) || !load_problem(opt, prob)) return 2;

  /* prepare: maps and target order on the host, neighbour lists on the GPU */
  const double t0 = now(); EarlyUpload early(opt.patch); const bool want_host_plan = opt.host_plan || opt.plan_check;
  const int err = prep_run(opt.W, opt.H, prob.rgb.data(), prob.target.data(), prob.corpus.data(), opt.patch, opt.probes, want_host_plan, &o,
                           want_host_plan ? nullptr : EarlyUpload::on_pack, &early);
  if (err) { fprintf(stderr, "prep error %d\n", err); if (early.init.joinable()) early.init.join(); return 1; }
  const double t1 = now(); RunOut r;
  const int status = engine_run(opt, o, early, t0, r);
  if (status) { fprintf(stderr, "no output written\n"); return status == RUN_STOPPED ? 1 : 5; }
  const std::vector<uint32_t> px = compose(o, r.src); const double seconds = now() - t0;
  if (!save_rgb(opt.out, px)) return 2;
  if (opt.timeline) {
    FILE *f = fopen(opt.timeline, "w"); if (!f) { perror(opt.timeline); return 2; }
    for (auto &p : r.timeline) fprintf(f, "%.6f %llu\n", p.first, p.second);
    fprintf(f, "%.6f %llu\n", seconds, (unsigned long long)r.c.committed); fclose(f); }

  const Ctl &c = r.c;
  printf("error=0 cancelled=0 dims=%dx%d targets=%zu corpus=%zu patch=%d probes=%d seconds=%.6f mode=%s\n",
         opt.W, opt.H, prob.targets, prob.corpus_pixels, opt.patch, opt.probes, seconds, MODE);
  fprintf(stderr, "stages: cuda_init=%.3f prep=%.3f (order=%.3f) plan=%.3f setup_total=%.3f random=%.3f rounds=%.3f\n",
          early.t_init, t1 - t0, o.t_order, r.t_plan, r.t_setup, r.t_random, r.t_rounds);
  fprintf(stderr, "run: window=%d rounds=%llu committed=%llu evaluated=%llu redone=%llu redone_probes=%llu perfect=%llu draws=%llu refills=%d passes=%u\n",
          r.window, (unsigned long long)c.rounds, (unsigned long long)c.committed, (unsigned long long)c.firstEv, (unsigned long long)c.redoH,
          (unsigned long long)c.redoR, (unsigned long long)c.perfectEv, (unsigned long long)c.draws, r.refills, c.pass + 1);
  return 0;
}

int main(int argc, char **argv)
{
  try { return run(argc, argv); }
  catch (const std::exception &e) { fprintf(stderr, "CUDA error: %s\n", e.what()); return 3; }
}
