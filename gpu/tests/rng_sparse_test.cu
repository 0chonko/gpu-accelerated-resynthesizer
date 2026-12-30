/* Sparse start windows against the dense jump-ahead: the same stream produced twice in uneven pieces, compared on the device.
   Run: make test-rng
   usage: rng_sparse_test JUMP_TABLE NCORPUS NDRAWS */
#include <stdint.h>
#include <stdio.h>
#include "../../lib/cuda/rng/mtstream.cuh"
__global__ void k_diff(const uint32_t *a, const uint32_t *b, uint32_t n, uint32_t *bad)
{ uint32_t c = 0; for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) c += a[i] != b[i]; if (c) atomicAdd(bad, c); }
int main(int, char **v)
{
  FILE *f = fopen(v[1], "rb"); uint64_t h[3]; mts_jump *J = new mts_jump; if (!f || fread(h, 8, 3, f) != 3) return 2;
  if (fread(&J->phi, sizeof(mts_poly), 1, f) + fread(&J->tL, sizeof(mts_poly), 1, f) != 2) return 2;
  J->L = h[1]; J->g.resize(129); for (int q = 0; q < 129; q++) if (fread(&J->g[q], sizeof(mts_poly), 1, f) != 1) return 2;
  uint32_t mt[624], dist = strtoul(v[2], 0, 10); uint64_t N = strtoull(v[3], 0, 10); mts_seed(mt, 1198472);
  mts_stream_ctl a(mt, 624, dist, 1u << 17, 128, 1, new mts_jump(*J), 0), b(mt, 624, dist, 1u << 17, 128, 1, new mts_jump(*J), 0); a.ops.enable_sparse(J);
  const uint64_t cap = 32u << 20; uint32_t *x, *y, *bad; cudaMalloc(&x, cap * 4); cudaMalloc(&y, cap * 4); cudaMalloc(&bad, 4); cudaMemset(bad, 0, 4);
  uint64_t k = 0, q = 0; while (k < N) { uint64_t n = 1 + (q * 2654435761ull) % cap; if (q % 7 == 3) n = 1 + n % 5000; q++; if (!a.produce(k, k + n, x) || !b.produce(k, k + n, y)) { puts("produce failed"); return 1; }
    k_diff<<<256, 256>>>(x, y, (uint32_t)n, bad); k += n; }
  uint32_t r = 0; cudaMemcpy(&r, bad, 4, cudaMemcpyDeviceToHost);
  printf("%llu draws in %llu pieces, corpus %u: %u mismatches; sparse regions %llu, dense %llu; raw position equal %d\n", (unsigned long long)k, (unsigned long long)q, dist, r,
         (unsigned long long)a.ops.nsparse, (unsigned long long)a.ops.ndense, (int)(a.raw_consumed() == b.raw_consumed()));
  return r != 0 || a.raw_consumed() != b.raw_consumed();
}
