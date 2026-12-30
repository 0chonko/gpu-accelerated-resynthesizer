#pragma once
/* Engine buffers: device memory in the CUDA build, plain host memory in the emulation. free_buffers() releases all of them. */
#include <mutex>
#include <vector>
#include "../core/platform.h"

static std::vector<void *> buffers;
static std::mutex buffers_lock;
static void *keep(void *p) { std::lock_guard<std::mutex> g(buffers_lock); buffers.push_back(p); return p; }
static void free_buffers()
{
  for (void *p : buffers) {
#ifdef USE_CUDA
    cudaFree(p);
#else
    free(p);
#endif
  }
  buffers.clear();
}

template <class T> static T *dalloc(size_t n, bool zero = true)
{
#ifdef USE_CUDA
  T *p; CK(cudaMalloc(&p, sizeof(T) * n)); keep(p); if (zero) CK(cudaMemset(p, 0, sizeof(T) * n)); return p;
#else
  return (T *)keep(zero ? calloc(n, sizeof(T)) : malloc(sizeof(T) * n));
#endif
}
template <class T> static T *dup(const T *h, size_t n)   /* a copy of host data */
{
  T *p = dalloc<T>(n, false);
#ifdef USE_CUDA
  CK(cudaMemcpy(p, h, sizeof(T) * n, cudaMemcpyHostToDevice));
#else
  memcpy(p, h, sizeof(T) * n);
#endif
  return p;
}
template <class T> static void d2h(T *h, const T *d, size_t n)
{
#ifdef USE_CUDA
  CK(cudaMemcpy(h, d, sizeof(T) * n, cudaMemcpyDeviceToHost));
#else
  memcpy(h, d, sizeof(T) * n);
#endif
}
