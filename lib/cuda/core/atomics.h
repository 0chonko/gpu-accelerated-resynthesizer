#pragma once
/* Atomics, uncached loads and packed coordinates. Device code uses the real atomics; the CPU emulation runs lanes one after the other. */
#include <stdint.h>
#include "platform.h"

HD static inline void a_min32(uint32_t *p, uint32_t v)
{
#ifdef __CUDA_ARCH__
  atomicMin(p, v);
#else
  if (v < *p) *p = v;
#endif
}
HD static inline void a_min64(uint64_t *p, uint64_t v)
{
#ifdef __CUDA_ARCH__
  atomicMin((unsigned long long *)p, (unsigned long long)v);
#else
  if (v < *p) *p = v;
#endif
}
HD static inline uint32_t a_add32(uint32_t *p, uint32_t v)
{
#ifdef __CUDA_ARCH__
  return atomicAdd(p, v);
#else
  uint32_t o = *p; *p += v; return o;
#endif
}
HD static inline uint64_t ld64(const uint64_t *p)
{
#ifdef __CUDA_ARCH__
  return *(volatile const uint64_t *)p;
#else
  return *p;
#endif
}

HD static inline int ux(int32_t p) { return p & 0xffff; }
HD static inline int uy(int32_t p) { return (int)((uint32_t)p >> 16); }
HD static inline int32_t pk(int x, int y) { return (int32_t)((uint32_t)x | ((uint32_t)y << 16)); }
HD static inline void a_max64(uint64_t *p, uint64_t v)
{
#ifdef __CUDA_ARCH__
  atomicMax((unsigned long long *)p, (unsigned long long)v);
#else
  if (v > *p) *p = v;
#endif
}
HD static inline uint32_t a_min32r(uint32_t *p, uint32_t v)
{
#ifdef __CUDA_ARCH__
  return atomicMin(p, v);
#else
  uint32_t o = *p; if (v < o) *p = v; return o;
#endif
}
HD static inline void a_or32(uint32_t *p, uint32_t v)
{
#ifdef __CUDA_ARCH__
  atomicOr(p, v);
#else
  *p |= v;
#endif
}
HD static inline uint64_t a_add64(uint64_t *p, uint64_t v)
{
#ifdef __CUDA_ARCH__
  return atomicAdd((unsigned long long *)p, (unsigned long long)v);
#else
  uint64_t o = *p; *p += v; return o;
#endif
}
HD static inline uint32_t ld32(const uint32_t *p)
{
#ifdef __CUDA_ARCH__
  return *(volatile const uint32_t *)p;
#else
  return *p;
#endif
}
