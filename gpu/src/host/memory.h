#pragma once
/* Engine buffers: device memory in the CUDA build, plain host memory in the emulation. They live until the process ends. */
#include "../core/platform.h"

template <class T> static T *dalloc(size_t n, bool zero = true)
{
#ifdef USE_CUDA
  T *p; CK(cudaMalloc(&p, sizeof(T) * n)); if (zero) CK(cudaMemset(p, 0, sizeof(T) * n)); return p;
#else
  return (T *)(zero ? calloc(n, sizeof(T)) : malloc(sizeof(T) * n));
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
