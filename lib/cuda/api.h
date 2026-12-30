#pragma once
/* The C side of the CUDA engine, for lib/refinerCuda.h. */
#include "host/prep.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Fills src[o->N] with the corpus point (x | y<<16, or -1) of every target in o->tpos.
   tick is called now and then with the pixel visits done; returning 0 stops the run.
   Returns 0 done, 1 stopped, anything else: did not run, message says why. */
int resynthCudaRun(PrepOut *o, int32_t *src, int (*tick)(void *, uint64_t), void *ctx, char *message, int message_size);
#ifdef __cplusplus
}
#endif
