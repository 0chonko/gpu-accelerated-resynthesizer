/* Library entry of the CUDA engine. */
#include <algorithm>
#include <mutex>
#include "api.h"
#include "run.h"

extern "C" int resynthCudaRun(PrepOut *o, int32_t *src, int (*tick)(void *, uint64_t), void *ctx, char *message, int message_size)
{
  static std::mutex one_run_at_a_time; std::lock_guard<std::mutex> lock(one_run_at_a_time);
  Options opt; opt.W = o->W; opt.H = o->H; opt.patch = o->patch; opt.probes = o->probes; opt.tick = tick; opt.tick_ctx = ctx;
  int status;
  try {
    EarlyUpload early(opt.patch); RunOut r;
    status = engine_run(opt, *o, early, now(), r);
    if (status == RUN_OK) std::copy(r.src.begin(), r.src.end(), src);
    else snprintf(message, message_size, status == RUN_STOPPED ? "stopped" : "self-check failed");
  }
  catch (const std::exception &e) { snprintf(message, message_size, "%s", e.what()); status = -1; }
  free_buffers();
  return status;
}
