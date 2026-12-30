#pragma once
/* The kernels of one round, launched in this order: q_AB, q_C, q_D, q_E, q_FS, q_G, probes, q_IZ. Every kernel returns at once unless the run is live. */
#include "../phases/candidates.h"
#include "../phases/commit.h"
#include "../phases/finish.h"
#include "../phases/probes.h"

#define LIVE() if (ld32(&d.ctl->status) != ST_RUN) return
#define GT (blockIdx.x * BS + threadIdx.x)
#define NT (gridDim.x * BS)
__global__ void q_C(Dev d) { LIVE(); ph_C(d, threadIdx.x & 31, GT >> 5, NT >> 5); }
/* neighbour order of every set target by one warp: lane e holds neighbour e, ranks by shuffles; (ph_G handles targets with more than 16).
   Order only decides which neighbour is scored first, any order is exact. */
__device__ static void ph_G_order(const Dev &d, uint32_t gw, uint32_t nw)
{
  const Ctl &c = *d.ctl; const uint32_t nr = ld32(&c.nr), Pp = d.P, lane = threadIdx.x & 31; const int type = c.pass ? 1 : 0;
  for (uint32_t q = gw; q < nr; q += nw) {
    const uint32_t k = d.rlist[q], r = k & d.wm, cnt = d.nc[type][k]; const size_t b = (size_t)r * Pp;
    if (cnt < 2 || cnt > 16) continue;
    const bool valid = lane >= 1 && lane < cnt; float w = -1.f; int32_t o = 0; uint32_t pxv = 0;
    if (valid) { pxv = d.pix[b + lane]; w = color_weight(d, pxv); o = d.soff[b + lane]; }
    uint32_t fst = 1; float wf = __shfl_sync(0xffffffffu, w, 1);
    for (uint32_t j = 2; j < cnt; j++) { float wj = __shfl_sync(0xffffffffu, w, j); if (wj > wf) { wf = wj; fst = j; } }
    float key = w;
    const int32_t of = __shfl_sync(0xffffffffu, o, fst);
    if (d.sord && valid) key = w * sector_boost(o, of);
    if (lane == fst) key = 3.0e38f;
    uint32_t rank = 0;
    for (uint32_t j = 1; j < cnt; j++) { float kj = __shfl_sync(0xffffffffu, key, j); if (valid && j != lane && (kj > key || (kj == key && j < lane))) rank++; }
    if (valid) put_reduced(d, q, b, rank, o, pxv);
  }
}
__global__ void q_G(Dev d) { LIVE();
  ph_G_order(d, GT >> 5, NT >> 5);
  ph_G(d, GT, NT); }
__global__ void q_H(Dev d) { LIVE(); ph_H(d, GT, NT); }
/* merged kernels: block 0 scans while the other blocks do the grid-wide part; the last block of I runs Z */
__global__ void q_AB(Dev d) { __shared__ uint64_t sh[BS]; LIVE(); if (blockIdx.x == 0) ph_scan(d, 0, threadIdx.x, BS, sh); else ph_A(d, GT - BS, NT - BS); }
__global__ void q_D(Dev d) { LIVE(); ph_D(d, GT, NT); }
__global__ void q_E(Dev d) { LIVE(); ph_E(d, GT, NT); }
__global__ void __launch_bounds__(BS, F_LB) q_FS(Dev d)   /* F; the last block to finish scans the offsets */
{
  __shared__ uint32_t last; __shared__ uint64_t sh[BS]; LIVE(); ph_F(d, threadIdx.x & 31, GT >> 5, NT >> 5);
  __threadfence(); __syncthreads();
  if (threadIdx.x == 0) last = (atomicAdd(&d.ctl->pad1, 1u) == gridDim.x - 1);
  __syncthreads();
  if (last) { __threadfence(); if (threadIdx.x == 0) d.ctl->pad1 = 0; __syncthreads(); ph_scan(d, 1, threadIdx.x, BS, sh); }
}
__global__ void q_IZ(Dev d)
{
  __shared__ uint32_t last; LIVE(); ph_I(d, GT, NT);
  __threadfence(); __syncthreads();
  if (threadIdx.x == 0) last = (atomicAdd(&d.ctl->blkdone, 1u) == gridDim.x - 1);
  __syncthreads();
  if (last && threadIdx.x == 0) { __threadfence(); d.ctl->blkdone = 0; ph_Z(d); }
}
