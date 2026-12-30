#pragma once
/* Neighbour lists on the GPU.  Same result as plan_type() in host/prep.c, one thread per target:
   for target t the nearest sorted offsets that have a value when t is processed.  type 0 (pass 1): context pixel
   (hv0) or a target with a smaller index; type 1 (later passes): context or any target.  Self first.  Entries beyond nc are not written.
   A target that runs out of the bounded offset prefix before filling the patch is flagged and redone alone with a larger prefix. */
#include "../core/platform.h"
#include "../host/clock.h"
#include "../host/prep.h"

/* code per pixel: target index (>=0), -1 context with a value from the start, -2 context without a value */
__global__ void k_pos2t(const int32_t *tpos, int N, int W, int32_t *st)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
  int32_t p = tpos[i]; st[(size_t)((uint32_t)p >> 16) * W + (p & 0xffff)] = i;
}
__global__ void k_state_init(const uint8_t *hv0, size_t pixels, int32_t *st)
{
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= pixels) return;
  st[i] = hv0[i] ? -1 : -2;      /* targets are overwritten afterwards by k_pos2t (their hv0 is 0) */
}

/* one scan over the sorted offsets fills both lists: type 1 = first P with a value by the end of pass 1, type 0 = first P that are context-with-value
   or a target with a smaller index.  P == 16: lists are built in local arrays and stored as int4 (a target's 16 entries are 64 aligned bytes). */
template <int PF>
__global__ void k_plan(int N, int W, int H, int P, const int32_t *tpos, const int32_t *st,
                       const int2 *off, int K, int complete, const uint32_t *tlist, uint32_t ntl,
                       int32_t *nb0, int32_t *nj0, uint8_t *nc0, int32_t *nb1, int32_t *nj1, uint8_t *nc1,
                       uint32_t *exlist, uint32_t *excnt)
{
  uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= (tlist ? ntl : (uint32_t)N)) return;
  const int t = tlist ? (int)tlist[q] : (int)q;
  const int32_t tp = tpos[t]; const int px = tp & 0xffff, py = (int)((uint32_t)tp >> 16);
  int32_t b0[PF == 16 ? 16 : 64], j0[PF == 16 ? 16 : 64], b1[PF == 16 ? 16 : 64], j1[PF == 16 ? 16 : 64];
  int c0 = 1, c1 = 1; b0[0] = b1[0] = tp; j0[0] = j1[0] = t;
  for (int j = 1; j < K && (c0 < P || c1 < P); j++) {
    int2 o = __ldg(&off[j]); int x = px + o.x, y = py + o.y;
    if (x < 0 || y < 0 || x >= W || y >= H) continue;
    int32_t s = st[(size_t)y * W + x]; int32_t pk = (int32_t)((uint32_t)x | ((uint32_t)y << 16)); int32_t pt = s >= 0 ? s : -1;
    if (s == -2) continue;                                      /* never gets a value */
    if (c1 < P) { b1[c1] = pk; j1[c1] = pt; c1++; }
    if (c0 < P && (s == -1 || (s >= 0 && s < t))) { b0[c0] = pk; j0[c0] = pt; c0++; }
  }
  if (PF == 16) {
    int4 *d0 = (int4 *)(nb0 + (size_t)t * 16), *e0 = (int4 *)(nj0 + (size_t)t * 16), *d1 = (int4 *)(nb1 + (size_t)t * 16), *e1 = (int4 *)(nj1 + (size_t)t * 16);
    #pragma unroll
    for (int v = 0; v < 4; v++) {
      d0[v] = make_int4(b0[4 * v], b0[4 * v + 1], b0[4 * v + 2], b0[4 * v + 3]); e0[v] = make_int4(j0[4 * v], j0[4 * v + 1], j0[4 * v + 2], j0[4 * v + 3]);
      d1[v] = make_int4(b1[4 * v], b1[4 * v + 1], b1[4 * v + 2], b1[4 * v + 3]); e1[v] = make_int4(j1[4 * v], j1[4 * v + 1], j1[4 * v + 2], j1[4 * v + 3]);
    }
  } else {
    for (int e = 0; e < c0; e++) { nb0[(size_t)t * P + e] = b0[e]; nj0[(size_t)t * P + e] = j0[e]; }
    for (int e = 0; e < c1; e++) { nb1[(size_t)t * P + e] = b1[e]; nj1[(size_t)t * P + e] = j1[e]; }
  }
  nc0[t] = (uint8_t)c0; nc1[t] = (uint8_t)c1;
  if (!complete && (c0 < P || c1 < P)) exlist[atomicAdd(excnt, 1u)] = (uint32_t)t;
}

/* Reruns of the few targets that ran out of the bounded prefix: they scan long lists, so one warp per target, 32 offsets per step
   (ballot + popcount keep the order of the sorted offsets). */
__global__ void k_plan_warp(int W, int H, int P, const int32_t *tpos, const int32_t *st, const int2 *off, int K, int complete,
                            const uint32_t *tlist, uint32_t ntl, int32_t *nb0, int32_t *nj0, uint8_t *nc0, int32_t *nb1, int32_t *nj1, uint8_t *nc1,
                            uint32_t *exlist, uint32_t *excnt)
{
  uint32_t q = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; const int lane = threadIdx.x & 31;
  if (q >= ntl) return;
  const int t = (int)tlist[q]; const int32_t tp = tpos[t]; const int px = tp & 0xffff, py = (int)((uint32_t)tp >> 16);
  int32_t *nbp[2] = { nb0 + (size_t)t * P, nb1 + (size_t)t * P }, *njp[2] = { nj0 + (size_t)t * P, nj1 + (size_t)t * P };
  if (lane == 0) { nbp[0][0] = nbp[1][0] = tp; njp[0][0] = njp[1][0] = t; }
  int c0 = 1, c1 = 1;
  for (int j0 = 1; j0 < K && (c0 < P || c1 < P); j0 += 32) {
    int j = j0 + lane; bool v1 = false, v0 = false; int32_t pk = 0, pt = -1;
    if (j < K) {
      int2 o = __ldg(&off[j]); int x = px + o.x, y = py + o.y;
      if (x >= 0 && y >= 0 && x < W && y < H) {
        int32_t s = st[(size_t)y * W + x]; pk = (int32_t)((uint32_t)x | ((uint32_t)y << 16)); pt = s >= 0 ? s : -1;
        v1 = s != -2; v0 = (s == -1 || (s >= 0 && s < t));
      }
    }
    uint32_t m1 = __ballot_sync(0xffffffffu, v1), m0 = __ballot_sync(0xffffffffu, v0), lt = (1u << lane) - 1;
    if (v1) { int i1 = c1 + __popc(m1 & lt); if (i1 < P) { nbp[1][i1] = pk; njp[1][i1] = pt; } }
    if (v0) { int i0 = c0 + __popc(m0 & lt); if (i0 < P) { nbp[0][i0] = pk; njp[0][i0] = pt; } }
    c1 += __popc(m1); c0 += __popc(m0); if (c1 > P) c1 = P; if (c0 > P) c0 = P;
  }
  if (lane == 0) { nc0[t] = (uint8_t)c0; nc1[t] = (uint8_t)c1; if (!complete && (c0 < P || c1 < P)) exlist[atomicAdd(excnt, 1u)] = (uint32_t)t; }
}

/* Fills d_nb/d_nj/d_nc[2] (device, N*P / N*P / N).  Returns kernel+host wall seconds. */
static double gpu_plan(const PrepOut &o, int P, const int32_t *d_tpos, int32_t *d_nb[2], int32_t *d_nj[2], uint8_t *d_nc[2])
{
  double a = now();
  const int N = o.N, W = o.W, H = o.H; const size_t pixels = (size_t)W * H;
  int32_t *d_pos2t; uint8_t *d_hv0; uint32_t *d_ex[2], *d_cnt;
  CK(cudaMalloc(&d_pos2t, 4 * pixels));
  CK(cudaMalloc(&d_hv0, pixels)); CK(cudaMemcpy(d_hv0, o.hv0, pixels, cudaMemcpyHostToDevice));
  k_state_init<<<(unsigned)((pixels + 255) / 256), 256>>>(d_hv0, pixels, d_pos2t);
  k_pos2t<<<(N + 255) / 256, 256>>>(d_tpos, N, W, d_pos2t);
  for (int t = 0; t < 2; t++) { CK(cudaMalloc(&d_ex[t], 4 * (size_t)N)); }
  CK(cudaMalloc(&d_cnt, 4));
  const bool tm_ = getenv("ENGINE_PREP_TIMING") != nullptr; if (tm_) { CK(cudaDeviceSynchronize()); fprintf(stderr, "gpu_plan: setup %.3f\n", now() - a); }
  long R = prep_initial_radius(); const uint32_t *tl = nullptr; uint32_t ntl = 0; int cur = 0;
  for (;;) {
    int32_t *xy; int K, complete; prep_offsets(&o, R, &xy, &K, &complete);
    int2 *d_off; CK(cudaMalloc(&d_off, sizeof(int2) * (size_t)K)); CK(cudaMemcpy(d_off, xy, sizeof(int2) * (size_t)K, cudaMemcpyHostToDevice)); free(xy);
    CK(cudaMemset(d_cnt, 0, 4));
    uint32_t n = tl ? ntl : (uint32_t)N;
    if (tl) k_plan_warp<<<(n * 32 + 127) / 128, 128>>>(W, H, P, d_tpos, d_pos2t, d_off, K, complete, tl, ntl, d_nb[0], d_nj[0], d_nc[0], d_nb[1], d_nj[1], d_nc[1], d_ex[cur], d_cnt);
    else if (P == 16) k_plan<16><<<(n + 127) / 128, 128>>>(N, W, H, P, d_tpos, d_pos2t, d_off, K, complete, tl, ntl, d_nb[0], d_nj[0], d_nc[0], d_nb[1], d_nj[1], d_nc[1], d_ex[cur], d_cnt);
    else         k_plan<0><<<(n + 127) / 128, 128>>>(N, W, H, P, d_tpos, d_pos2t, d_off, K, complete, tl, ntl, d_nb[0], d_nj[0], d_nc[0], d_nb[1], d_nj[1], d_nc[1], d_ex[cur], d_cnt);
    uint32_t nex; CK(cudaMemcpy(&nex, d_cnt, 4, cudaMemcpyDeviceToHost));   /* also synchronises */
    if (tm_) fprintf(stderr, "gpu_plan: iteration n=%u K=%d done at %.3f\n", n, K, now() - a);
    CK(cudaFree(d_off));
    if (!nex) break;
    fprintf(stderr, "offsets: bounded prefix exhausted for %u targets, radius now %ld\n", nex, R * 2);
    tl = d_ex[cur]; ntl = nex; cur ^= 1; R *= 2;
  }
  CK(cudaFree(d_pos2t)); CK(cudaFree(d_hv0)); CK(cudaFree(d_ex[0])); CK(cudaFree(d_ex[1])); CK(cudaFree(d_cnt));
  return now() - a;
}
