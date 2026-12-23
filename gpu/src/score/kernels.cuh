// Device kernels K1 (lane per probe), K2 (lane refill), K3 (two-stage), plus corpus-fetch and metric policies (K5).
#pragma once
#include "common.h"
#include <cuda_runtime.h>
#define FULL 0xffffffffu
enum { SH_NONE = 0, SH_WARP = 1, SH_BLOCK = 2, SH_GRID = 3 };
enum { K_1 = 1, K_2 = 2, K_3 = 3 };

struct Ctx;   // owns corpus + metric device resources

// ---------- corpus fetch policies: (x,y) -> packed word r|g<<8|b<<16|mask<<24 (0 when outside)
struct FeLin { const u32 *__restrict__ pix; int W, H;
  __device__ u32 operator()(int x, int y) const { return ((unsigned)x < (unsigned)W && (unsigned)y < (unsigned)H) ? __ldg(pix + (size_t)y * W + x) : 0u; } };
struct FeTex1 { cudaTextureObject_t t; int W, H;
  __device__ u32 operator()(int x, int y) const { return ((unsigned)x < (unsigned)W && (unsigned)y < (unsigned)H) ? tex1Dfetch<u32>(t, y * W + x) : 0u; } };
struct FeTex2 { cudaTextureObject_t t; int W, H;   // border addressing returns 0 outside: bounds check is free
  __device__ u32 operator()(int x, int y) const { uchar4 v = tex2D<uchar4>(t, x + 0.5f, y + 0.5f); return v.x | (u32)v.y << 8 | (u32)v.z << 16 | (u32)v.w << 24; } };
struct FePlanar { const u8 *__restrict__ r, *__restrict__ g, *__restrict__ b, *__restrict__ m; int W, H;
  __device__ u32 operator()(int x, int y) const { if ((unsigned)x >= (unsigned)W || (unsigned)y >= (unsigned)H) return 0u; size_t o = (size_t)y * W + x;
    u32 mm = __ldg(m + o); return mm ? (__ldg(r + o) | (u32)__ldg(g + o) << 8 | (u32)__ldg(b + o) << 16 | mm << 24) : 0u; } };

// ---------- metric policies: |d| -> weight. smem part is carved from dynamic shared memory.
__constant__ u16 c_met[256];
struct MetSmem { static constexpr int SMEM = 512; struct G { const u16 *t; }; const u16 *s;
  __device__ static MetSmem make(const G &g, void *sm, int tid, int nt) { u16 *p = (u16 *)sm; for (int i = tid; i < 256; i += nt) p[i] = g.t[i]; return MetSmem{p}; }
  __device__ u32 operator()(int d) const { return s[d]; } };
struct MetRep { static constexpr int SMEM = 256 * 32 * 4; struct G { const u16 *t; }; u32 *s; int lane;   // 32 copies: lane l reads bank l -> conflict free
  __device__ static MetRep make(const G &g, void *sm, int tid, int nt) { u32 *p = (u32 *)sm; for (int i = tid; i < 256 * 32; i += nt) p[i] = g.t[i >> 5]; return MetRep{p, tid & 31}; }
  __device__ u32 operator()(int d) const { return s[d * 32 + lane]; } };
struct MetGmem { static constexpr int SMEM = 0; struct G { const u16 *t; }; const u16 *s;
  __device__ static MetGmem make(const G &g, void *, int, int) { return MetGmem{g.t}; }
  __device__ u32 operator()(int d) const { return __ldg(s + d); } };
struct MetConst { static constexpr int SMEM = 0; struct G { int dummy; };
  __device__ static MetConst make(const G &, void *, int, int) { return MetConst{}; }
  __device__ u32 operator()(int d) const { return c_met[d]; } };
struct MetTex { static constexpr int SMEM = 0; struct G { cudaTextureObject_t t; }; cudaTextureObject_t t;
  __device__ static MetTex make(const G &g, void *, int, int) { return MetTex{g.t}; }
  __device__ u32 operator()(int d) const { return tex1Dfetch<unsigned short>(t, d); } };
struct MetCompute { static constexpr int SMEM = 0; struct G { double den; }; double den;   // on-the-fly Cauchy; exactness verified at start-up
  __device__ static MetCompute make(const G &g, void *, int, int) { return MetCompute{g.den}; }
  __device__ u32 operator()(int d) const { double q = __ddiv_rn((double)d, (double)(0.117f * 256.0f)); double v = __dmul_rn(__ddiv_rn(log(__dadd_rn(__dmul_rn(q, q), 1.0)), den), (double)(float)65535); return (u16)v; } };

// ---------- bounds
struct DBlock { volatile u32 *p; __device__ u32 get() const { return *p; } __device__ void upd(u32 k) { atomicMin((u32 *)p, k); } };
struct DGrid { u32 b; u32 *g; __device__ u32 get() const { return b; } __device__ void refresh() { u32 v = __ldcg(g); if (v < b) b = v; }
  __device__ void upd(u32 k) { if (k < b) { b = k; atomicMin(g, k); } } };

struct KA { const TInfo *info; const u32 *idx; const u32 *pts; u32 *out; int np; int S; int F; };
struct Misc { u32 b; int ctr; int n; u32 seed; };
static constexpr int SM_INFO = 144, SM_MISC = 16, SM_MET = SM_INFO + SM_MISC;

__device__ inline void load_info(const KA &a, TInfo *si, int t) {
  const u32 *src = (const u32 *)(a.info + t); if (threadIdx.x < sizeof(TInfo) / 4) ((u32 *)si)[threadIdx.x] = src[threadIdx.x]; }
__device__ inline void finish_local(const KA &a, u32 b, u32 init) {   // NONE/WARP: warp min then one atomic per warp
  u32 v = __reduce_min_sync(FULL, b); if ((threadIdx.x & 31) == 0 && v < init) atomicMin(a.out + blockIdx.y, v); }

// ---- K1: one probe per lane, bound checked per neighbour (inside probe_range)
template <int SH, class Bd, class Fe, class Me>
__device__ void k1_loop(Bd &bd, const Fe &f, const Me &m, const TInfo &in, const u32 *idx, const u32 *pts, int p0, int p1) {
  for (int base = p0; base < p1; base += blockDim.x) {
    int j = base + threadIdx.x;
    if constexpr (SH == SH_WARP) { u32 w = __reduce_min_sync(FULL, bd.b); if (w < bd.b) bd.b = w; }
    if constexpr (SH == SH_GRID) bd.refresh();
    if (j < p1) { u32 pt = __ldg(pts + __ldg(idx + j)); u32 sum = 0;
      if (probe_range(f, m, in, pt & 0xffff, pt >> 16, 0, in.nb, sum, (u32)j, bd)) bd.upd((sum << JB) | (u32)j); }
  }
}
template <int SH, class Fe, class Me>
__global__ void __launch_bounds__(256) k1(KA a, Fe f, typename Me::G mg) {
  extern __shared__ __align__(16) unsigned char sm[];
  TInfo &in = *(TInfo *)sm; Misc &mi = *(Misc *)(sm + SM_INFO); int t = blockIdx.y;
  load_info(a, &in, t); if (threadIdx.x == 0) mi.b = 0;
  Me m = Me::make(mg, sm + SM_MET, threadIdx.x, blockDim.x); __syncthreads();
  if (threadIdx.x == 0) mi.b = in.init_key; __syncthreads();
  int p0 = blockIdx.x * a.np / a.S, p1 = (blockIdx.x + 1) * a.np / a.S; const u32 *idx = a.idx + (size_t)t * NPR;
  if constexpr (SH == SH_BLOCK) { DBlock bd{&mi.b}; k1_loop<SH>(bd, f, m, in, idx, a.pts, p0, p1); __syncthreads();
    if (threadIdx.x == 0 && mi.b < in.init_key) atomicMin(a.out + t, mi.b); }
  else if constexpr (SH == SH_GRID) { DGrid bd{in.init_key, a.out + t}; k1_loop<SH>(bd, f, m, in, idx, a.pts, p0, p1); }
  else { BLocal bd{in.init_key}; k1_loop<SH>(bd, f, m, in, idx, a.pts, p0, p1); finish_local(a, bd.b, in.init_key); }
}

// ---- K2: each lane takes the next probe from a shared counter the moment its probe is rejected/finished (neighbour-granular refill)
template <int SH, class Bd, class Fe, class Me>
__device__ void k2_loop(Bd &bd, const Fe &f, const Me &m, const TInfo &in, const u32 *idx, const u32 *pts, int p1, int *ctr) {
  Lane L; L.j = -1; int lane = threadIdx.x & 31;
  for (;;) {
    bool need = (L.j == -1); u32 mk = __ballot_sync(FULL, need);
    if (mk) {
      if constexpr (SH == SH_WARP) { u32 w = __reduce_min_sync(FULL, bd.b); if (w < bd.b) bd.b = w; }
      int first = __ffs(mk) - 1, base = 0; if (lane == first) base = atomicAdd(ctr, __popc(mk)); base = __shfl_sync(FULL, base, first);
      if (need) { int j = base + __popc(mk & ((1u << lane) - 1));
        if (j < p1) { u32 pt = __ldg(pts + __ldg(idx + j)); L.j = j; L.k = 0; L.sum = 0; L.px = pt & 0xffff; L.py = pt >> 16; if constexpr (SH == SH_GRID) bd.refresh(); }
        else L.j = -2; }
    }
    if (!__any_sync(FULL, L.j >= 0)) break;
    if (L.j >= 0) lane_step(L, f, m, in, bd);
  }
}
template <int SH, class Fe, class Me>
__global__ void __launch_bounds__(256) k2(KA a, Fe f, typename Me::G mg) {
  extern __shared__ __align__(16) unsigned char sm[];
  TInfo &in = *(TInfo *)sm; Misc &mi = *(Misc *)(sm + SM_INFO); int t = blockIdx.y;
  load_info(a, &in, t);
  Me m = Me::make(mg, sm + SM_MET, threadIdx.x, blockDim.x);
  int p0 = blockIdx.x * a.np / a.S, p1 = (blockIdx.x + 1) * a.np / a.S;
  __syncthreads(); if (threadIdx.x == 0) { mi.ctr = p0; mi.b = in.init_key; } __syncthreads();
  const u32 *idx = a.idx + (size_t)t * NPR;
  if constexpr (SH == SH_BLOCK) { DBlock bd{&mi.b}; k2_loop<SH>(bd, f, m, in, idx, a.pts, p1, &mi.ctr); __syncthreads();
    if (threadIdx.x == 0 && mi.b < in.init_key) atomicMin(a.out + t, mi.b); }
  else if constexpr (SH == SH_GRID) { DGrid bd{in.init_key, a.out + t}; k2_loop<SH>(bd, f, m, in, idx, a.pts, p1, &mi.ctr); }
  else { BLocal bd{in.init_key}; k2_loop<SH>(bd, f, m, in, idx, a.pts, p1, &mi.ctr); finish_local(a, bd.b, in.init_key); }
}

// ---- K3: stage 1 scores the first F neighbours of every probe, survivors are compacted, stage 2 finishes them.
// SEED: before stage 2 the survivor with the smallest partial key is scored completely (one warp, lane per neighbour)
// so that stage 2 starts with a tight bound. Bound lives in shared memory (+ global atomicMin at the end / read at start when S>1).
template <int SEED, class Fe, class Me>
__global__ void __launch_bounds__(256) k3(KA a, Fe f, typename Me::G mg) {
  extern __shared__ __align__(16) unsigned char sm[];
  TInfo &in = *(TInfo *)sm; Misc &mi = *(Misc *)(sm + SM_INFO); int t = blockIdx.y, tid = threadIdx.x;
  int p0 = blockIdx.x * a.np / a.S, p1 = (blockIdx.x + 1) * a.np / a.S;
  u32 *part = (u32 *)(sm + SM_MET + Me::SMEM); int *list = (int *)(part + 512);
  load_info(a, &in, t);
  Me m = Me::make(mg, sm + SM_MET, tid, blockDim.x);
  __syncthreads(); if (tid == 0) { mi.n = 0; mi.seed = KEY_NONE; mi.b = in.init_key; if (a.S > 1) mi.b = min(mi.b, __ldcg(a.out + t)); } __syncthreads();
  const u32 *idx = a.idx + (size_t)t * NPR; DBlock bd{&mi.b}; int F = min(a.F, in.nb);
  for (int j = p0 + tid; j < p1; j += blockDim.x) {                                   // stage 1
    u32 pt = __ldg(a.pts + __ldg(idx + j)); u32 sum = 0;
    if (probe_range(f, m, in, pt & 0xffff, pt >> 16, 0, F, sum, (u32)j, bd)) { int pos = atomicAdd(&mi.n, 1); part[pos] = sum; list[pos] = j; }
  }
  __syncthreads();
  if (a.S > 1 && tid == 0) atomicMin(&mi.b, __ldcg(a.out + t));
  if constexpr (SEED) {
    for (int i = tid; i < mi.n; i += blockDim.x) atomicMin(&mi.seed, (part[i] << JB) | (u32)list[i]);
    __syncthreads();
    if (tid < 32 && mi.seed != KEY_NONE) {
      u32 sk = mi.seed; int j = sk & 1023; u32 pt = __ldg(a.pts + __ldg(idx + j)); int px = pt & 0xffff, py = pt >> 16; u32 add = 0;
      int k = F + tid; if (k < in.nb) add = nbcost(m, f(px + in.ox[k], py + in.oy[k]), in.col[k]);
      for (int o = 16; o; o >>= 1) add += __shfl_xor_sync(FULL, add, o);
      if (tid == 0) { u32 key = (((sk >> JB) + add) << JB) | (u32)j; if (key < mi.b) atomicMin(&mi.b, key); }
    }
    __syncthreads();
  }
  for (int i = tid; i < mi.n; i += blockDim.x) {                                      // stage 2
    int j = list[i]; u32 sum = part[i]; u32 pt = __ldg(a.pts + __ldg(idx + j));
    if (probe_range(f, m, in, pt & 0xffff, pt >> 16, F, in.nb, sum, (u32)j, bd)) bd.upd((sum << JB) | (u32)j);
  }
  __syncthreads();
  if (tid == 0 && mi.b < in.init_key) atomicMin(a.out + t, mi.b);
}
