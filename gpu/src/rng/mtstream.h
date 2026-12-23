/*
 * mtstream.h - exact GLib g_rand_int_range(prng,0,dist) stream, host + device logic.
 *
 * Header only, plain C++11. Everything marked MTS_HD also compiles for CUDA. No CUDA needed to include it.
 *
 * GLib 2.86 facts reproduced here (verified bit for bit against the installed libglib):
 *   - MT19937, genrand_int32 with the 2002 seeding (1812433253), state = guint32 mt[624] + guint mti,
 *     regeneration is lazy: it happens at the call that finds mti >= 624.  No environment-variable legacy
 *     path exists in 2.86 (the old seed-array/4357 path only applies to mti == 625, never reached).
 *   - g_rand_int_range(r,0,dist): dist==0 -> 0 without consuming.  Else
 *         maxvalue = dist <= 2^31 ? 0xffffffff - ((2^31 % dist)*2 reduced mod dist) : dist-1
 *         do v = g_rand_int(r); while (v > maxvalue);  return v % dist;
 *     so one accepted value can eat several raw words.  For power-of-two dist nothing is ever rejected.
 *
 * Vocabulary: "raw" = tempered 32-bit MT outputs in order; "accepted" = raw values <= maxvalue, reduced mod dist.
 * The engine's k-th probe/ordering draw is accepted[k].  Stream position 0 = the first output the host's
 * GLib state would produce next.
 *
 * Sequence view used by all GPU algorithms: x[n] is the n-th untempered word (x[0..623] = the state in output
 * order), x[n+624] = x[n+397] ^ twist(x[n], x[n+1]); raw[n] = temper(x[n]).  A "window at P" is x[P..P+623].
 */
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef __CUDACC__
#define MTS_HD __host__ __device__
#else
#define MTS_HD
#endif
#define MTS_N 624
#define MTS_M 397
#define MTS_STEP 227   /* N-M: words computable in parallel from one window */
#define MTS_DEG 19937

/* ---------------------------------------------------------------- scalar primitives */
MTS_HD static inline uint32_t mts_temper(uint32_t y) {
  y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680u; y ^= (y << 15) & 0xefc60000u; y ^= y >> 18; return y;
}
MTS_HD static inline uint32_t mts_twist(uint32_t a, uint32_t b) {   /* (x[n], x[n+1]) -> twist term */
  uint32_t y = (a & 0x80000000u) | (b & 0x7fffffffu);
  return (y >> 1) ^ ((b & 1u) ? 0x9908b0dfu : 0u);
}
MTS_HD static inline uint32_t mts_wrap(uint32_t i) { return i >= MTS_N ? i - MTS_N : i; }

/* GLib seeding (g_rand_set_seed). */
static inline void mts_seed(uint32_t mt[MTS_N], uint32_t seed) {
  mt[0] = seed;
  for (uint32_t i = 1; i < MTS_N; i++) mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i;
}
/* In-place regeneration exactly as GLib does when mti >= N. */
static inline void mts_regen_scalar(uint32_t mt[MTS_N]) {
  uint32_t k;
  for (k = 0; k < MTS_STEP; k++) mt[k] = mt[k + MTS_M] ^ mts_twist(mt[k], mt[k + 1]);
  for (; k < MTS_N - 1; k++) mt[k] = mt[k - MTS_STEP] ^ mts_twist(mt[k], mt[k + 1]);
  mt[MTS_N - 1] = mt[MTS_M - 1] ^ mts_twist(mt[MTS_N - 1], mt[0]);
}

/* GLib keeps the freshly regenerated block in mt[] and walks mti over it.  The sequence window starting at the
 * next output word (x[mti..mti+623]) additionally needs the first mti words of the FOLLOWING block, i.e. GLib's
 * regeneration loop run for k < mti only (mti == 624: the whole loop).  After this, ring slot s holds x[n] with
 * n % 624 == s and the next output is slot mti % 624. */
static inline void mts_window_from_glib(uint32_t mt[MTS_N], uint32_t mti) {
  uint32_t lim = mti > MTS_N ? MTS_N : mti;
  for (uint32_t k = 0; k < lim; k++) {
    uint32_t b = (k + 1 < MTS_N) ? mt[k + 1] : mt[0];
    uint32_t c = (k < MTS_STEP) ? mt[k + MTS_M] : mt[k - MTS_STEP];
    mt[k] = c ^ mts_twist(mt[k], b);
  }
}

/* ---------------------------------------------------------------- accept rule + fast modulo */
struct mts_accept {
  uint32_t dist;
  uint32_t maxvalue;
  uint64_t fm;       /* Lemire fastmod constant */
  uint32_t pow2mask; /* dist-1 if no rejection and dist power of two, else 0xffffffff marker unused */
  uint32_t no_reject;
};
static inline mts_accept mts_accept_make(uint32_t dist) {
  mts_accept a; a.dist = dist;
  if (dist == 0) a.maxvalue = 0xffffffffu;
  else if (dist <= 0x80000000u) {
    uint32_t leftover = (0x80000000u % dist) * 2;
    if (leftover >= dist) leftover -= dist;
    a.maxvalue = 0xffffffffu - leftover;
  } else a.maxvalue = dist - 1;
  a.fm = dist ? (UINT64_MAX / dist + 1) : 0;
  a.no_reject = (a.maxvalue == 0xffffffffu);
  a.pow2mask = (dist && (dist & (dist - 1)) == 0) ? dist - 1 : 0xffffffffu;
  return a;
}
/* v % dist, exact for all 32-bit v,dist (Lemire, "Faster remainder by direct computation"). */
MTS_HD static inline uint32_t mts_mod(uint64_t fm, uint32_t dist, uint32_t v) {
  uint64_t low = fm * v;
#ifdef __CUDA_ARCH__
  return (uint32_t)__umul64hi(low, (uint64_t)dist);
#else
  return (uint32_t)(((__uint128_t)low * dist) >> 64);
#endif
}
/* expected rejection probability, and raw words needed for n accepted with overwhelming confidence */
static inline double mts_reject_prob(const mts_accept& a) { return (4294967296.0 - ((double)a.maxvalue + 1.0)) / 4294967296.0; }
static inline uint64_t mts_raw_budget(const mts_accept& a, uint64_t n) {
  double p = mts_reject_prob(a);
  if (p == 0.0) return n;
  double q = 1.0 - p, R = (double)n / q;
  double sd = __builtin_sqrt((double)n * p) / q;      /* ~ std dev of raw count for n accepted */
  return (uint64_t)(R + 14.0 * sd + 4096.0);
}

/* ---------------------------------------------------------------- (a) CPU generator, AVX2 */
struct mts_cpu {
  uint32_t ring[MTS_N];  /* ring[slot]; slot == head is the next word to output */
  uint32_t head;
  mts_accept acc;
  uint64_t raw;          /* raw words consumed so far */
  uint64_t nacc;         /* accepted values produced so far */
  uint32_t tmp[MTS_N];
};
/* mt/mti = the GLib GRand fields (mti may be 624 right after seeding). */
static inline void mts_cpu_init(mts_cpu* g, const uint32_t mt[MTS_N], uint32_t mti, uint32_t dist) {
  memcpy(g->ring, mt, sizeof g->ring);
  mts_window_from_glib(g->ring, mti);
  g->head = mti >= MTS_N ? 0 : mti; g->acc = mts_accept_make(dist); g->raw = 0; g->nacc = 0;
}
static inline void mts_cpu_temper_block(const uint32_t* in, uint32_t* out) {
#if defined(__AVX2__)
  for (int i = 0; i < MTS_N; i += 8) {
    __m256i y = _mm256_loadu_si256((const __m256i*)(in + i));
    y = _mm256_xor_si256(y, _mm256_srli_epi32(y, 11));
    y = _mm256_xor_si256(y, _mm256_and_si256(_mm256_slli_epi32(y, 7), _mm256_set1_epi32((int)0x9d2c5680u)));
    y = _mm256_xor_si256(y, _mm256_and_si256(_mm256_slli_epi32(y, 15), _mm256_set1_epi32((int)0xefc60000u)));
    y = _mm256_xor_si256(y, _mm256_srli_epi32(y, 18));
    _mm256_storeu_si256((__m256i*)(out + i), y);
  }
#else
  for (int i = 0; i < MTS_N; i++) out[i] = mts_temper(in[i]);
#endif
}
/* full-block regeneration of a ring whose head is 0 (GLib's loop, 8 words at a time) */
static inline void mts_cpu_regen_block(uint32_t* mt) {
  uint32_t k = 0;
#if defined(__AVX2__)
  const __m256i U = _mm256_set1_epi32((int)0x80000000u), Lw = _mm256_set1_epi32(0x7fffffff), A = _mm256_set1_epi32((int)0x9908b0dfu),
                one = _mm256_set1_epi32(1), zero = _mm256_setzero_si256();
  for (; k + 8 <= MTS_STEP; k += 8) {
    __m256i a = _mm256_loadu_si256((const __m256i*)(mt + k)), b = _mm256_loadu_si256((const __m256i*)(mt + k + 1)),
            c = _mm256_loadu_si256((const __m256i*)(mt + k + MTS_M));
    __m256i y = _mm256_or_si256(_mm256_and_si256(a, U), _mm256_and_si256(b, Lw));
    __m256i m = _mm256_cmpeq_epi32(_mm256_and_si256(b, one), one);
    __m256i r = _mm256_xor_si256(c, _mm256_xor_si256(_mm256_srli_epi32(y, 1), _mm256_and_si256(m, A)));
    (void)zero;
    _mm256_storeu_si256((__m256i*)(mt + k), r);
  }
#endif
  for (; k < MTS_STEP; k++) mt[k] = mt[k + MTS_M] ^ mts_twist(mt[k], mt[k + 1]);
#if defined(__AVX2__)
  for (; k + 8 <= MTS_N - 1; k += 8) {
    __m256i a = _mm256_loadu_si256((const __m256i*)(mt + k)), b = _mm256_loadu_si256((const __m256i*)(mt + k + 1)),
            c = _mm256_loadu_si256((const __m256i*)(mt + k - MTS_STEP));
    __m256i y = _mm256_or_si256(_mm256_and_si256(a, U), _mm256_and_si256(b, Lw));
    __m256i m = _mm256_cmpeq_epi32(_mm256_and_si256(b, one), one);
    __m256i r = _mm256_xor_si256(c, _mm256_xor_si256(_mm256_srli_epi32(y, 1), _mm256_and_si256(m, A)));
    _mm256_storeu_si256((__m256i*)(mt + k), r);
  }
#endif
  for (; k < MTS_N - 1; k++) mt[k] = mt[k - MTS_STEP] ^ mts_twist(mt[k], mt[k + 1]);
  mt[MTS_N - 1] = mt[MTS_M - 1] ^ mts_twist(mt[MTS_N - 1], mt[0]);
}
/* Produce the next n accepted values (out==NULL: discard).  Returns n.  raw/nacc are updated exactly:
 * afterwards g->raw is the number of raw words GLib would have consumed. */
static inline uint64_t mts_cpu_fill(mts_cpu* g, uint32_t* out, uint64_t n) {
  const mts_accept& a = g->acc;
  uint64_t left = n;
  while (left) {
    if (g->head != 0 || left < 64) {            /* scalar path: one raw word at a time */
      uint32_t h = g->head;
      while (left) {
        uint32_t x = g->ring[h], y = g->ring[mts_wrap(h + 1)], c = g->ring[mts_wrap(h + MTS_M)];
        uint32_t r = mts_temper(x);
        g->ring[h] = c ^ mts_twist(x, y);
        h = mts_wrap(h + 1); g->raw++;
        if (r <= a.maxvalue) { if (out) *out++ = mts_mod(a.fm, a.dist, r); g->nacc++; left--; }
        if (h == 0 && left >= 64) break;
      }
      g->head = h;
      continue;
    }
    mts_cpu_temper_block(g->ring, g->tmp);
    uint32_t used = MTS_N;
    if (a.no_reject) {
      if (left < MTS_N) used = (uint32_t)left;
      if (out) {
        if (a.pow2mask != 0xffffffffu) {
          for (uint32_t i = 0; i < used; i++) out[i] = g->tmp[i] & a.pow2mask;    /* auto-vectorised */
        } else
          for (uint32_t i = 0; i < used; i++) out[i] = mts_mod(a.fm, a.dist, g->tmp[i]);
        out += used;
      }
      left -= used; g->nacc += used;
    } else {
      uint32_t i = 0;
      for (; i < MTS_N && left; i++) {
        uint32_t r = g->tmp[i];
        if (r <= a.maxvalue) { if (out) *out++ = mts_mod(a.fm, a.dist, r); left--; g->nacc++; }
      }
      used = i;
    }
    g->raw += used;
    if (used == MTS_N) mts_cpu_regen_block(g->ring);
    else { for (uint32_t i = 0; i < used; i++) g->ring[i] = g->ring[mts_wrap(i + MTS_M)] ^ mts_twist(g->ring[i], g->ring[mts_wrap(i + 1)]); g->head = used; }
  }
  return n;
}
/* export as a GLib-compatible state (mti = 0): ring rotated so that head is first */
static inline void mts_cpu_export(const mts_cpu* g, uint32_t mt[MTS_N], uint32_t* mti) {
  for (uint32_t j = 0; j < MTS_N; j++) mt[j] = g->ring[mts_wrap(g->head + j)];
  *mti = 0;
}

/* ---------------------------------------------------------------- GF(2) jump-ahead (host) */
/* Polynomials modulo phi (degree 19937), 312 x 64-bit words (19968 bits), bit i = coefficient of t^i. */
#define MTS_PW 312
struct mts_poly { uint64_t w[MTS_PW]; };
struct mts_jump {
  mts_poly phi;                   /* char poly, monic degree 19937 (bit 19937 stored implicitly; w holds degree < 19937 part) */
  mts_poly tL;                    /* t^L mod phi */
  uint64_t L;
  std::vector<mts_poly> g;        /* g[s] = t^(s*L-1) mod phi, s = 1..Smax (g[0] unused) */
};
static inline bool mts_bit(const mts_poly& p, int i) { return (p.w[i >> 6] >> (i & 63)) & 1; }
/* r = r*t mod phi */
static inline void mts_poly_mulx(mts_poly& r, const mts_poly& phi) {
  uint64_t carry = 0;
  for (int i = 0; i < MTS_PW; i++) { uint64_t nc = r.w[i] >> 63; r.w[i] = (r.w[i] << 1) | carry; carry = nc; }
  if (mts_bit(r, MTS_DEG)) {
    r.w[MTS_DEG >> 6] ^= 1ull << (MTS_DEG & 63);
    for (int i = 0; i < MTS_PW; i++) r.w[i] ^= phi.w[i];
  }
}
static inline void mts_poly_mulmod(mts_poly& out, const mts_poly& a, const mts_poly& b, const mts_poly& phi) {
  mts_poly r; memset(&r, 0, sizeof r);
  for (int i = MTS_DEG - 1; i >= 0; i--) {
    mts_poly_mulx(r, phi);
    if (mts_bit(a, i)) for (int k = 0; k < MTS_PW; k++) r.w[k] ^= b.w[k];
  }
  out = r;
}
static inline void mts_poly_powt(mts_poly& out, uint64_t e, const mts_poly& phi) {
  mts_poly res; memset(&res, 0, sizeof res); res.w[0] = 1;
  mts_poly base; memset(&base, 0, sizeof base); base.w[0] = 2;
  while (e) {
    if (e & 1) mts_poly_mulmod(res, res, base, phi);
    e >>= 1;
    if (e) mts_poly_mulmod(base, base, base, phi);
  }
  out = res;
}
/* Berlekamp-Massey on the top bit of x[n] of an arbitrary seeded stream; yields phi.  Returns false if degree != 19937. */
static inline bool mts_find_phi(mts_poly* phi) {
  const int NB = 2 * MTS_DEG + 64, W = (NB + 63) / 64 + 2;
  std::vector<uint32_t> xs(NB + 2 * MTS_N + 8);
  uint32_t mt[MTS_N]; mts_seed(mt, 5489u);
  for (size_t i = 0; i < xs.size(); i++) {      /* x[n] for n>=1 are valid sequence elements; use n = 1.. */
    uint32_t h = (uint32_t)(i % MTS_N);
    if (i < MTS_N) xs[i] = mt[i];
    else xs[i] = xs[i - MTS_N + MTS_M] ^ mts_twist(xs[i - MTS_N], xs[i - MTS_N + 1]);
    (void)h;
  }
  std::vector<uint64_t> C(W, 0), B(W, 0), T(W), rs(W, 0);
  C[0] = 1; B[0] = 1; int L = 0, m = -1;
  for (int n = 0; n < NB; n++) {
    uint64_t carry = (xs[n + 1] >> 31) & 1;      /* shift rs left by 1, insert s[n] */
    for (int i = 0; i < W; i++) { uint64_t nc = rs[i] >> 63; rs[i] = (rs[i] << 1) | carry; carry = nc; }
    uint64_t par = 0;
    for (int i = 0; i < W; i++) par ^= __builtin_popcountll(C[i] & rs[i]) & 1;
    if (!par) continue;
    T = C;
    int sh = n - m, ws = sh >> 6, bs = sh & 63;
    for (int i = W - 1; i >= 0; i--) {
      uint64_t v = 0;
      if (i - ws >= 0) { v = B[i - ws] << bs; if (bs && i - ws - 1 >= 0) v |= B[i - ws - 1] >> (64 - bs); }
      C[i] ^= v;
    }
    if (2 * L <= n) { L = n + 1 - L; B = T; m = n; }
  }
  if (L != MTS_DEG) return false;
  /* phi(t) = t^L C(1/t): coefficient of t^(L-i) is c_i. Store degree<L part. */
  memset(phi, 0, sizeof *phi);
  for (int i = 1; i <= L; i++) if ((C[i >> 6] >> (i & 63)) & 1) { int e = L - i; phi->w[e >> 6] |= 1ull << (e & 63); }
  /* the t^0 coefficient is c_L */
  return true;
}
/* Prepare polynomials for substream spacing L and s = 1..smax. */
static inline bool mts_jump_init(mts_jump* j, uint64_t L, int smax) {
  if (!mts_find_phi(&j->phi)) return false;
  j->L = L;
  mts_poly_powt(j->tL, L, j->phi);
  j->g.assign((size_t)smax + 1, mts_poly());
  mts_poly_powt(j->g[1], L - 1, j->phi);
  for (int s = 2; s <= smax; s++) mts_poly_mulmod(j->g[s], j->g[s - 1], j->tL, j->phi);
  return true;
}
#define MTS_XS_LEN (MTS_DEG + MTS_N + 4)
/* xs[n] = x[P+n], n = 0..MTS_XS_LEN-1, from window w (head-first) */
static inline void mts_make_xs(const uint32_t w[MTS_N], uint32_t* xs) {
  for (int i = 0; i < MTS_N; i++) xs[i] = w[i];
  for (int i = MTS_N; i < MTS_XS_LEN; i++) xs[i] = xs[i - MTS_N + MTS_M] ^ mts_twist(xs[i - MTS_N], xs[i - MTS_N + 1]);
}
/* window starting at stream position P + s*L: out[j] = XOR over set bits i of g of xs[i + j + 1].
 * Shared by host test and the CUDA kernel (same loop).  g viewed as 32-bit words. */
static inline void mts_jump_apply(const uint32_t* xs, const mts_poly& g, uint32_t out[MTS_N]) {
  const uint32_t* g32 = (const uint32_t*)g.w;
  for (int j = 0; j < MTS_N; j++) out[j] = 0;
  for (int wd = 0; wd < MTS_DEG / 32 + 1; wd++) {
    uint32_t bits = g32[wd];
    while (bits) {
      int b = __builtin_ctz(bits); bits &= bits - 1;
      const uint32_t* p = xs + wd * 32 + b + 1;
      for (int j = 0; j < MTS_N; j++) out[j] ^= p[j];
    }
  }
}
