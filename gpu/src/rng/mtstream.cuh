/*
 * mtstream.cuh - exact GLib g_rand_int_range(prng,0,ncorpus) stream delivered to device memory.
 *
 * Usage (host code, nvcc):
 *   // after the CPU/host has finished target ordering with a real GRand* r (or any equivalent MT state):
 *   struct GRandView { uint32_t mt[624]; unsigned mti; };   // GLib's opaque struct _GRand
 *   mts_stream* s = mts_create(MTS_BACKEND_JUMP, v->mt, v->mti, ncorpus, 1u<<24 (max accepted per call), cudaStream);
 *   uint32_t* d_buf;  cudaMalloc(&d_buf, (1u<<24) * 4);
 *   mts_produce(s, k0, k1, d_buf);       // d_buf[i] = accepted[k0+i], i < k1-k0 (stream-ordered; synchronises the host
 *                                        //  thread once on a small state read-back)
 *   uint64_t raw = mts_raw_consumed(s);  // raw MT words GLib would have consumed after delivering accepted[..k1-1]
 *   mts_destroy(s);
 * Contract: calls are forward only: k0 >= previous k1 (a gap is generated and discarded).  k1-k0 <= max_chunk.
 * Windows may slide: call with (0,N),(N,2N),... or any increasing partition.  To re-read earlier values re-create the stream.
 * Backends (same API, same output):
 *   MTS_BACKEND_CPU   (a) AVX2 generation on a helper thread + pinned upload, prefetches the next equal-sized chunk
 *   MTS_BACKEND_BLOCK (c) one thread block, 227-wide recurrence, runs on one SM, no setup cost
 *   MTS_BACKEND_JUMP  (b) GF(2) jump-ahead substreams, one block each, + count/scan/compact; falls back to (c) for
 *                         requests too small to amortise the substream setup
 *
 * engine7 addition: sparse start windows.  The characteristic polynomial phi of MT19937 has 135 terms, and over GF(2)
 * phi(t)^(2^k) = phi(t^(2^k)), so x[n + 19937*2^k] = XOR over the terms i < 19937 of phi of x[n + i*2^k], exactly.  While generating, the 624-word
 * window at every 2^k-th position is kept; once 19937 of them exist, each substream start window is the XOR of 134 kept windows
 * instead of about 10,000 shifted ones.  Until then (and after any serial step) the dense polynomials are used.
 */
#pragma once
#include <cuda_runtime.h>
#include <thread>
#include <future>
#include <memory>
#include "mtstream_ctl.h"

#define MTS_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "mtstream CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); abort(); } } while (0)
#define MTS_CARRY_CAP (1u << 19)

enum mts_backend { MTS_BACKEND_CPU = 0, MTS_BACKEND_BLOCK = 1, MTS_BACKEND_JUMP = 2 };

/* ------------------------------------------------------------------ kernels */
struct mts_dev { mts_hstate h; uint32_t ring[MTS_N]; };

/* 1 block x 256 threads.  Whole 227-word steps until cnt >= k1; overshoot parked in carry. */
__global__ void mts_k_serial(mts_dev* d, mts_accept acc, uint64_t k0, uint64_t k1, uint32_t* out, uint32_t* carry, uint64_t* carry_raw) {
  __shared__ uint32_t ring[MTS_N]; __shared__ uint32_t wtot[8];
  const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (uint32_t i = tid; i < MTS_N; i += blockDim.x) ring[i] = d->ring[i];
  uint64_t P = d->h.P, cnt = d->h.cnt; uint32_t slot = (uint32_t)(P % MTS_N);
  __syncthreads();
  while (cnt < k1) {
    uint32_t a = 0, b = 0, c = 0, r = 0; bool flag = false;
    if (tid < MTS_STEP) { a = ring[mts_wrap(slot + tid)]; b = ring[mts_wrap(slot + tid + 1)]; c = ring[mts_wrap(slot + tid + MTS_M)]; r = mts_temper(a); flag = r <= acc.maxvalue; }
    unsigned bal = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) wtot[warp] = __popc(bal);
    __syncthreads();
    uint32_t off = __popc(bal & ((1u << lane) - 1)), tot = 0;
    for (int w = 0; w < 8; w++) { tot += wtot[w]; if (w < (int)warp) off += wtot[w]; }
    if (flag) {
      uint64_t idx = cnt + off; uint32_t v = mts_mod(acc.fm, acc.dist, r);
      if (idx >= k1) { carry[idx - k1] = v; carry_raw[idx - k1] = P + tid + 1; }
      else if (idx >= k0) out[idx - k0] = v;
      if (idx == k1 - 1) d->h.raw_k1 = P + tid + 1;
    }
    __syncthreads();
    if (tid < MTS_STEP) ring[mts_wrap(slot + tid)] = c ^ mts_twist(a, b);
    __syncthreads();
    slot = mts_wrap(slot + MTS_STEP); P += MTS_STEP; cnt += tot;
  }
  for (uint32_t i = tid; i < MTS_N; i += blockDim.x) d->ring[i] = ring[i];
  if (tid == 0) { d->h.P = P; d->h.cnt = cnt; d->h.carry_n = (uint32_t)(cnt - k1); d->h.carry_off = 0; }
}

/* xs[n] = x[P+n]; wins[0] = window at P. */
__global__ void mts_k_makexs(const mts_dev* d, uint32_t* xs, uint32_t* wins) {
  uint32_t slot = (uint32_t)(d->h.P % MTS_N);
  for (uint32_t j = threadIdx.x; j < MTS_N; j += blockDim.x) { uint32_t v = d->ring[mts_wrap(slot + j)]; xs[j] = v; wins[j] = v; }
  __syncthreads();
  for (uint32_t base = MTS_N; base < MTS_XS_LEN; base += MTS_STEP) {
    for (uint32_t i = threadIdx.x; i < MTS_STEP && base + i < MTS_XS_LEN; i += blockDim.x)
      xs[base + i] = xs[base + i - MTS_N + MTS_M] ^ mts_twist(xs[base + i - MTS_N], xs[base + i - MTS_N + 1]);
    __syncthreads();
  }
}

/* grid S, 256 threads: wins[s] = XOR over set bits i of g[s] of xs[i+j+1]  (s = blockIdx.x+1) */
__global__ void mts_k_apply(const uint32_t* __restrict__ xs, const uint32_t* __restrict__ g, uint32_t* wins) {
  const uint32_t s = blockIdx.x + 1, j0 = threadIdx.x, j1 = threadIdx.x + 256, j2 = threadIdx.x + 512;
  const uint32_t* gs = g + (size_t)s * MTS_N;
  uint32_t a0 = 0, a1 = 0, a2 = 0;
  for (int wd = 0; wd < MTS_N; wd++) {
    uint32_t bits = gs[wd];
    while (bits) {
      int b = __ffs(bits) - 1; bits &= bits - 1;
      const uint32_t* p = xs + wd * 32 + b + 1;
      a0 ^= p[j0]; a1 ^= p[j1]; if (j2 < MTS_N) a2 ^= p[j2];
    }
  }
  uint32_t* w = wins + (size_t)s * MTS_N;
  w[j0] = a0; w[j1] = a1; if (j2 < MTS_N) w[j2] = a2;
}

/* grid S, 256 threads.  MODE 0: count accepted in L raw words of substream s.  MODE 1: write (see mts_model_ops::parallel). */
#define MTS_SNK 14                /* k */
#define MTS_SNQ 32768u           /* kept windows, ring (82 MB) */
#define MTS_SGAP 623u            /* 19937 - 19314: distance of the newest term used; checked against phi at setup */
/* wins[s] = window at P + s*L, s = 1..S; m0 = index of the kept window at P (P is on the kept grid) */
__global__ void mts_k_sparse(const uint32_t* __restrict__ snap, const uint32_t* __restrict__ terms, uint32_t nterm, uint64_t m0, uint32_t wstep, uint32_t S, uint32_t* wins) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < S * MTS_N; i += gridDim.x * blockDim.x) {
    const uint32_t s = i / MTS_N + 1, j = i % MTS_N; const uint64_t m = m0 + (uint64_t)s * wstep - MTS_DEG; uint32_t x = 0;
    for (uint32_t t = 0; t < nterm; t++) x ^= snap[(size_t)((m + terms[t]) & (MTS_SNQ - 1)) * MTS_N + j];
    wins[(size_t)s * MTS_N + j] = x;
  }
}
template <int MODE>
__global__ void mts_k_region(const mts_dev* d, const uint32_t* wins, mts_accept acc, uint64_t L, uint32_t* counts, const uint64_t* offs,
                             uint32_t rem, uint32_t* out, uint32_t* carry, uint64_t* carry_raw, mts_hstate* hdr_out, uint32_t* snap, uint64_t sorg) {
  __shared__ uint32_t ring[MTS_N]; __shared__ uint32_t wtot[8];
  const uint32_t tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, s = blockIdx.x;
  for (uint32_t i = tid; i < MTS_N; i += blockDim.x) ring[i] = wins[(size_t)s * MTS_N + i];
  __syncthreads();
  uint32_t slot = 0; uint64_t run = 0;
  const uint64_t base = MODE ? offs[s] : 0, P = d->h.P + (uint64_t)s * L;
  for (uint64_t done = 0; done < L; done += MTS_STEP) {
    uint32_t a = 0, b = 0, c = 0, r = 0; bool flag = false;
    const uint32_t valid = (uint32_t)(L - done < MTS_STEP ? L - done : MTS_STEP);
    if (tid < MTS_STEP) { a = ring[mts_wrap(slot + tid)]; b = ring[mts_wrap(slot + tid + 1)]; c = ring[mts_wrap(slot + tid + MTS_M)]; r = mts_temper(a); flag = (tid < valid) && r <= acc.maxvalue; }
    if (MODE == 1 && snap && tid < valid && tid < MTS_STEP) { const uint64_t n = P + done + tid - sorg; const uint32_t j = (uint32_t)n & ((1u << MTS_SNK) - 1);
      if (j < MTS_N) snap[(size_t)((n >> MTS_SNK) & (MTS_SNQ - 1)) * MTS_N + j] = a; }
    unsigned bal = __ballot_sync(0xffffffffu, flag);
    if (lane == 0) wtot[warp] = __popc(bal);
    __syncthreads();
    uint32_t off = __popc(bal & ((1u << lane) - 1)), tot = 0;
    for (int w = 0; w < 8; w++) { tot += wtot[w]; if (w < (int)warp) off += wtot[w]; }
    if (MODE == 1 && flag) {
      uint64_t q = base + run + off; uint32_t v = mts_mod(acc.fm, acc.dist, r); uint64_t rawabs = P + done + tid + 1;
      if (q < rem) out[q] = v; else if (q - rem < MTS_CARRY_CAP) { carry[q - rem] = v; carry_raw[q - rem] = rawabs; } else hdr_out->shortfall = 2;
      if (q == (uint64_t)rem - 1) hdr_out->raw_k1 = rawabs;
    }
    run += tot;
    __syncthreads();
    if (tid < MTS_STEP) ring[mts_wrap(slot + tid)] = c ^ mts_twist(a, b);
    __syncthreads();
    slot = mts_wrap(slot + MTS_STEP);
  }
  if (MODE == 0 && tid == 0) counts[s] = (uint32_t)run;
}
__global__ void mts_k_scan(const uint32_t* counts, uint64_t* offs, uint32_t S, uint32_t rem, mts_dev* d) {
  uint64_t t = 0; for (uint32_t s = 0; s < S; s++) { offs[s] = t; t += counts[s]; }
  offs[S] = t;
  if (t < rem) d->h.shortfall = 1;
}
__global__ void mts_k_finish(mts_dev* d, const uint32_t* wins, const uint64_t* offs, uint32_t S, uint32_t rem, uint64_t L) {
  uint64_t Pn = d->h.P + (uint64_t)S * L; uint32_t sl = (uint32_t)(Pn % MTS_N);
  for (uint32_t j = threadIdx.x; j < MTS_N; j += blockDim.x) d->ring[mts_wrap(sl + j)] = wins[(size_t)S * MTS_N + j];
  __syncthreads();
  if (threadIdx.x == 0) { uint64_t T = offs[S]; d->h.P = Pn; d->h.cnt += T; d->h.carry_n = (uint32_t)(T - rem); d->h.carry_off = 0; }
}
__global__ void mts_k_takefix(mts_dev* d, const uint64_t* carry_raw, uint32_t take) {
  d->h.raw_k1 = carry_raw[d->h.carry_off + take - 1]; d->h.carry_off += take; d->h.carry_n -= take;
}

/* ------------------------------------------------------------------ Ops for mts_ctl (backends b and c) */
struct mts_cuda_ops {
  mts_accept acc; uint64_t L; uint32_t Smax; cudaStream_t stream;
  mts_dev* d = 0; mts_hstate* hpin = 0;
  uint32_t *carry = 0, *xs = 0, *wins = 0, *gdev = 0, *counts = 0; uint64_t *carry_raw = 0, *offs = 0;
  mts_hstate st;
  uint32_t *snap = 0, *terms = 0, nterm = 0; bool org = false; uint64_t sorg = 0, nsparse = 0, ndense = 0;   /* kept windows start at raw position sorg */
  /* keep start windows from now on (only worth it for long streams); needs L to be a multiple of 2^k */
  void enable_sparse(const mts_jump* J) {
    std::vector<uint32_t> t; for (uint32_t i = 0; i < MTS_DEG; i++) if ((J->phi.w[i >> 6] >> (i & 63)) & 1) t.push_back(i);
    if ((L & ((1u << MTS_SNK) - 1)) || t.empty() || MTS_DEG - t.back() != MTS_SGAP) return;
    if (cudaMalloc(&snap, (size_t)MTS_SNQ * MTS_N * 4) != cudaSuccess) { snap = 0; return; }
    MTS_CK(cudaMalloc(&terms, t.size() * 4)); MTS_CK(cudaMemcpyAsync(terms, t.data(), t.size() * 4, cudaMemcpyHostToDevice, stream)); MTS_CK(cudaStreamSynchronize(stream));
    nterm = (uint32_t)t.size();
  }
  /* The oldest window needed (first substream) must lie after sorg: the very first state word is not a full sequence element.
     The newest one, 623 grid steps before the window wanted, must be complete before this region starts. */
  uint32_t sparse_cap() const {
    if (!snap || !org || st.P + L <= sorg + ((uint64_t)MTS_DEG << MTS_SNK)) return 0;
    return (uint32_t)((((uint64_t)MTS_SGAP << MTS_SNK) - MTS_N) / L);
  }
  mts_cuda_ops(const uint32_t mt[MTS_N], uint32_t mti, uint32_t dist, uint64_t L_, uint32_t Smax_, const mts_jump* J, cudaStream_t s)
      : acc(mts_accept_make(dist)), L(L_), Smax(Smax_), stream(s) {
    mts_dev h; memset(&h, 0, sizeof h);
    uint32_t t[MTS_N]; memcpy(t, mt, sizeof t); mts_window_from_glib(t, mti); if (mti >= MTS_N) mti = 0;
    for (uint32_t k = 0; k < MTS_N; k++) h.ring[k] = t[mts_wrap(mti + k)];
    MTS_CK(cudaMalloc(&d, sizeof h)); MTS_CK(cudaMemcpy(d, &h, sizeof h, cudaMemcpyHostToDevice));
    MTS_CK(cudaMallocHost(&hpin, sizeof(mts_hstate)));
    MTS_CK(cudaMalloc(&carry, MTS_CARRY_CAP * 4)); MTS_CK(cudaMalloc(&carry_raw, MTS_CARRY_CAP * 8));
    if (J) {
      MTS_CK(cudaMalloc(&xs, MTS_XS_LEN * 4)); MTS_CK(cudaMalloc(&wins, (size_t)(Smax + 1) * MTS_N * 4));
      MTS_CK(cudaMalloc(&gdev, (size_t)(Smax + 1) * MTS_N * 4)); MTS_CK(cudaMalloc(&counts, (Smax + 1) * 4)); MTS_CK(cudaMalloc(&offs, (Smax + 1) * 8));
      std::vector<uint32_t> g((size_t)(Smax + 1) * MTS_N, 0);
      for (uint32_t s = 1; s <= Smax; s++) memcpy(&g[(size_t)s * MTS_N], J->g[s].w, MTS_PW * 8);
      MTS_CK(cudaMemcpy(gdev, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
    }
    memset(&st, 0, sizeof st);
  }
  ~mts_cuda_ops() { cudaFree(d); cudaFreeHost(hpin); cudaFree(carry); cudaFree(carry_raw); cudaFree(xs); cudaFree(wins); cudaFree(gdev); cudaFree(counts); cudaFree(offs); cudaFree(snap); cudaFree(terms); }
  void refresh() {
    MTS_CK(cudaMemcpyAsync(hpin, d, sizeof(mts_hstate), cudaMemcpyDeviceToHost, stream)); MTS_CK(cudaStreamSynchronize(stream)); st = *hpin;
  }
  void serial(uint64_t k0, uint64_t k1, uint32_t* out) {
    org = false;   /* moves P off the kept grid */
    mts_k_serial<<<1, 256, 0, stream>>>(d, acc, k0, k1, out, carry, carry_raw); MTS_CK(cudaGetLastError()); refresh();
  }
  void take_carry(uint32_t* out, uint32_t take) {
    MTS_CK(cudaMemcpyAsync(out, carry + st.carry_off, (size_t)take * 4, cudaMemcpyDeviceToDevice, stream));
    mts_k_takefix<<<1, 1, 0, stream>>>(d, carry_raw, take); MTS_CK(cudaGetLastError()); refresh();
  }
  void parallel(uint32_t rem, uint32_t S, uint32_t* out) {
    if (snap && !org) { org = true; sorg = st.P; }
    mts_k_makexs<<<1, 256, 0, stream>>>(d, xs, wins);
    const uint32_t cap = sparse_cap();
    if (cap && S <= cap) { mts_k_sparse<<<(S * MTS_N + 255) / 256, 256, 0, stream>>>(snap, terms, nterm, (st.P - sorg) >> MTS_SNK, (uint32_t)(L >> MTS_SNK), S, wins); nsparse++; }
    else { mts_k_apply<<<S, 256, 0, stream>>>(xs, gdev, wins); ndense++; }
    mts_k_region<0><<<S, 256, 0, stream>>>(d, wins, acc, L, counts, offs, rem, out, carry, carry_raw, &d->h, snap, sorg);
    mts_k_scan<<<1, 1, 0, stream>>>(counts, offs, S, rem, d);
    mts_k_region<1><<<S, 256, 0, stream>>>(d, wins, acc, L, counts, offs, rem, out, carry, carry_raw, &d->h, snap, sorg);
    mts_k_finish<<<1, 256, 0, stream>>>(d, wins, offs, S, rem, L);
    MTS_CK(cudaGetLastError()); refresh();
  }
};

/* ------------------------------------------------------------------ public API */
struct mts_stream {
  virtual ~mts_stream() {}
  virtual bool produce(uint64_t k0, uint64_t k1, uint32_t* d_out) = 0;
  virtual uint64_t raw_consumed() = 0;
  virtual uint64_t max_chunk() = 0;
};

struct mts_stream_ctl : mts_stream {
  mts_jump* jump = 0; mts_cuda_ops ops; mts_ctl<mts_cuda_ops> ctl;
  mts_stream_ctl(const uint32_t* mt, uint32_t mti, uint32_t dist, uint64_t L, uint32_t Smax, uint64_t par_min, mts_jump* J, cudaStream_t s)
      : jump(J), ops(mt, mti, dist, L, Smax, J, s), ctl(ops, dist, L, Smax, par_min) {}
  ~mts_stream_ctl() { delete jump; }
  bool produce(uint64_t k0, uint64_t k1, uint32_t* d_out) { return ctl.produce(k0, k1, d_out); }
  uint64_t raw_consumed() { return ctl.raw_consumed(); }
  uint64_t max_chunk() { return (ctl.par_min && ctl.max_par) ? ctl.max_par : ~0ull; }
};

/* (a) CPU generation + upload, helper thread prefetches the next chunk of the same size. */
struct mts_stream_cpu : mts_stream {
  mts_cpu g, gsnap; cudaStream_t stream; uint64_t next = 0, raw_k1 = 0;
  uint32_t* pin[2] = {0, 0}; size_t cap; int cur = 0;
  std::future<void> pending; uint64_t pend_k0 = 0, pend_k1 = 0; uint64_t pend_raw = 0; bool have_pending = false;
  bool prefetch = true;
  mts_stream_cpu(const uint32_t* mt, uint32_t mti, uint32_t dist, size_t max_chunk, cudaStream_t s) : stream(s), cap(max_chunk) {
    mts_cpu_init(&g, mt, mti, dist);
    for (int i = 0; i < 2; i++) MTS_CK(cudaMallocHost(&pin[i], cap * 4));
  }
  ~mts_stream_cpu() { if (have_pending) pending.wait(); cudaStreamSynchronize(stream); for (int i = 0; i < 2; i++) cudaFreeHost(pin[i]); }
  uint64_t max_chunk() { return cap; }
  void launch(uint64_t k0, uint64_t k1, int buf) {
    pend_k0 = k0; pend_k1 = k1; have_pending = true;
    pending = std::async(std::launch::async, [this, k0, k1, buf]() {
      /* only this thread touches g while pending */
      if (k0 > g.nacc) mts_cpu_fill(&g, 0, k0 - g.nacc);
      mts_cpu_fill(&g, pin[buf], k1 - k0); pend_raw = g.raw;
    });
  }
  bool produce(uint64_t k0, uint64_t k1, uint32_t* d_out) {
    if (k1 - k0 > cap || k0 < next) return false;
    if (!have_pending || pend_k0 != k0 || pend_k1 != k1) {
      if (have_pending) { pending.wait(); have_pending = false; g = gsnap; }   /* wrong guess: rewind the generator */
      launch(k0, k1, cur);
    }
    pending.wait(); have_pending = false; raw_k1 = pend_raw;
    MTS_CK(cudaMemcpyAsync(d_out, pin[cur], (size_t)(k1 - k0) * 4, cudaMemcpyHostToDevice, stream));
    /* the next chunk goes to the other buffer; wait for this upload only when the buffer would be reused (cur) */
    next = k1;
    if (prefetch) { int nb = cur ^ 1; MTS_CK(cudaStreamSynchronize(stream)); gsnap = g; launch(k1, k1 + (k1 - k0), nb); cur = nb; }
    else MTS_CK(cudaStreamSynchronize(stream));
    return true;
  }
  /* note: with prefetch the generator is already ahead; raw_consumed reports the value captured when chunk k1 completed */
  uint64_t raw_consumed() { return raw_k1; }
};

static inline mts_stream* mts_create(mts_backend be, const uint32_t glib_mt[MTS_N], uint32_t glib_mti, uint32_t ncorpus, size_t max_chunk,
                                     cudaStream_t stream = 0, uint64_t L = 1u << 17, uint32_t Smax = 128) {
  if (be == MTS_BACKEND_CPU) return new mts_stream_cpu(glib_mt, glib_mti, ncorpus, max_chunk, stream);
  if (be == MTS_BACKEND_BLOCK) return new mts_stream_ctl(glib_mt, glib_mti, ncorpus, 1, 1, 0, 0, stream);
  mts_jump* J = new mts_jump;
  if (!mts_jump_init(J, L, (int)Smax)) { delete J; return 0; }
  return new mts_stream_ctl(glib_mt, glib_mti, ncorpus, L, Smax, 4 * L, J, stream);   /* parallel when >= 4L accepted still wanted */
}
static inline bool mts_produce(mts_stream* s, uint64_t k0, uint64_t k1, uint32_t* d_out) { return s->produce(k0, k1, d_out); }
static inline uint64_t mts_raw_consumed(mts_stream* s) { return s->raw_consumed(); }
static inline void mts_destroy(mts_stream* s) { delete s; }
