#pragma once
/* Random-probe kernels (phase H).
   Input per round (device): tinfo[q] (<= 15 neighbours, self dropped), pts[q*NPR + j] = corpus point (x | y<<16) of probe j of set target q,
   outk[q] initialised to KEY_NONE.  Output: outk[q] = min over probes of (score << 10 | j) if it beats tinfo[q].init_key.
   Exactness: a probe is dropped only when (partial score, j) >= the target's bound, which is init or the key of a real probe, so the
   lexicographic minimum (score, probe number) can never be dropped, whatever the order, grouping or staleness of the bound. */
#include "../core/atomics.h"
#include "../core/state.h"

/* corpus bbox cropped, tiled in 32-byte sectors of 4x2 pixels (word = r | g<<8 | b<<16 | mask<<24, 0 outside the bbox) */
struct FeTile42 {
  const uint32_t *__restrict__ pix; int x0, y0, bw, bh, tw;
  __device__ __forceinline__ uint32_t operator()(int x, int y) const {
    unsigned X = x - x0, Y = y - y0; if (X >= (unsigned)bw || Y >= (unsigned)bh) return 0u;
    return __ldg(pix + ((size_t)(Y >> 1) * tw + (X >> 2)) * 8 + ((Y & 1) << 2) + (X & 3)); } };
struct PK { const TInfo *info; const uint32_t *pts; uint32_t *out; FeTile42 fe; const uint16_t *met; int probes; Ctl *ctl; };
struct MetSh { const uint16_t *s; __device__ __forceinline__ uint32_t operator()(int d) const { return s[d]; } };
struct MetGl { const uint16_t *s; __device__ __forceinline__ uint32_t operator()(int d) const { return __ldg(s + d); } };

/* best key of one target, shared by the threads of a block */
struct BlockBound { volatile uint32_t *p; __device__ uint32_t get() const { return *p; } __device__ void upd(uint32_t k) { atomicMin((uint32_t *)p, k); } };

/* large corpora (do not fit L2): one CTA per (target slice), bound shared in shared memory, two probes per thread in flight */
__global__ void __launch_bounds__(64) k1_big(PK a)
{
  __shared__ __align__(16) TInfo in; __shared__ volatile uint32_t sb;
  if (ld32(&a.ctl->status) != ST_RUN) return;
  const int nr = (int)ld32(&a.ctl->nr), T = blockDim.x, tid = threadIdx.x, S = gridDim.x;
  MetGl m{a.met};
  for (int t = blockIdx.y; t < nr; t += gridDim.y) {
    if (tid < (int)(sizeof(TInfo) / 4)) ((uint32_t *)&in)[tid] = ((const uint32_t *)(a.info + t))[tid];
    __syncthreads(); if (tid == 0) sb = in.init_key; __syncthreads();
    const int p0 = blockIdx.x * a.probes / S, p1 = (blockIdx.x + 1) * a.probes / S; const uint32_t *pts = a.pts + (size_t)t * NPR;
    BlockBound bd{&sb};
    for (int base = p0; base < p1; base += T * 2) {
      int jj[2]; uint32_t pt[2], sum[2]; bool alive[2];
#pragma unroll
      for (int u = 0; u < 2; u++) { int j = base + u * T + tid; jj[u] = j; alive[u] = j < p1; sum[u] = 0; pt[u] = alive[u] ? __ldg(pts + j) : 0u; }
      for (int k = 0; k < in.nb; k++) {
        uint32_t w[2]; const int ox = in.ox[k], oy = in.oy[k]; const uint32_t col = in.col[k]; bool any = false;
#pragma unroll
        for (int u = 0; u < 2; u++) if (alive[u]) w[u] = a.fe((int)(pt[u] & 0xffff) + ox, (int)(pt[u] >> 16) + oy);
#pragma unroll
        for (int u = 0; u < 2; u++) if (alive[u]) { sum[u] += nbcost(m, w[u], col); if (((sum[u] << JB) | (uint32_t)jj[u]) >= bd.get()) alive[u] = false; any |= alive[u]; }
        if (!any) break;
      }
#pragma unroll
      for (int u = 0; u < 2; u++) if (alive[u]) bd.upd((sum[u] << JB) | (uint32_t)jj[u]);
    }
    __syncthreads();
    if (tid == 0 && sb < in.init_key) atomicMin(a.out + t, sb);
    __syncthreads();
  }
}

/* small / L2-resident corpora: one probe per thread over the whole batch, bound = min(init, global per-target cell) read once, atomicMin at the end */
__global__ void __launch_bounds__(256) k1_pp(PK a)
{
  __shared__ uint16_t sm_met[256];
  if (ld32(&a.ctl->status) != ST_RUN) return;
  for (int i = threadIdx.x; i < 256; i += blockDim.x) sm_met[i] = a.met[i];
  __syncthreads(); MetSh m{sm_met};
  const int n = (int)ld32(&a.ctl->nr) * NPR, stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const int t = i / NPR, j = i - t * NPR; if (j >= a.probes) continue;
    const TInfo &in = a.info[t]; const uint32_t pt = a.pts[i]; const uint32_t bound = min(in.init_key, __ldcg(a.out + t)); uint32_t sum = 0; bool alive = true; const int nb = in.nb;
    for (int k = 0; k < nb; k++) { sum += nbcost(m, a.fe((int)(pt & 0xffff) + in.ox[k], (int)(pt >> 16) + in.oy[k]), in.col[k]); if (((sum << JB) | (uint32_t)j) >= bound) { alive = false; break; } }
    if (alive) atomicMin(a.out + t, (sum << JB) | (uint32_t)j);
  }
}
