/*
 * mtstream_ctl.h - backend-independent control logic for the GPU stream (approaches b and c) and its
 * host emulation ("model").  The CUDA backend (mtstream.cuh) implements the same Ops interface with kernels,
 * so the control flow, carry handling, raw accounting and the block algorithm are all tested on the CPU.
 *
 * Ops interface (all `out` pointers address memory the Ops can write: device memory for CUDA, host for the model):
 *   void serial(k0,k1,out)        one block, 227 words per step, writes accepted [k0,k1) to out[idx-k0]; needs carry_n==0
 *   void parallel(rem,S,out)      S substreams of L raw (jump-ahead), first `rem` accepted to out, overshoot to carry
 *   void take_carry(out,take)     copy `take` carried values to out
 *   mts_hstate st                 host mirror of the device state, refreshed by every op
 */
#pragma once
#include "mtstream.h"

struct mts_hstate {
  uint64_t P;          /* absolute raw position of the stream cursor (ring holds window at P) */
  uint64_t cnt;        /* accepted values generated so far at position P (includes values parked in carry) */
  uint64_t raw_k1;     /* raw words consumed up to and including the last accepted value delivered */
  uint32_t carry_n, carry_off;   /* parked overshoot: accepted indices [cnt-carry_n, cnt) */
  uint32_t shortfall;  /* parallel region produced too few accepted values (probability < 1e-30): result invalid */
};

template <class Ops>
struct mts_ctl {
  Ops& ops;
  mts_accept acc;
  uint64_t L;          /* substream spacing (raw words) */
  uint32_t Smax;       /* max substreams per parallel region */
  uint64_t par_min;    /* use the parallel path when at least this many accepted values are still needed (0 = never) */
  uint64_t next;       /* next accepted index not yet delivered */
  uint64_t max_chunk;  /* largest k1-k0 accepted per call */
  mts_ctl(Ops& o, uint32_t dist, uint64_t L_, uint32_t Smax_, uint64_t par_min_)
      : ops(o), acc(mts_accept_make(dist)), L(L_), Smax(Smax_), par_min(par_min_), next(0) {
    /* largest n whose raw budget fits Smax*L */
    uint64_t lo = 0, hi = (uint64_t)Smax * L;
    while (lo < hi) { uint64_t mid = (lo + hi + 1) / 2; if (mts_raw_budget(acc, mid) <= (uint64_t)Smax * L) lo = mid; else hi = mid - 1; }
    max_par = lo;
    max_chunk = ~0ull;
  }
  uint64_t max_par;
  /* Deliver accepted [k0,k1) to out[0..k1-k0).  k0 must be >= the previous k1 (gaps are generated and discarded
   * into `out` itself, so out must hold min(k1-k0, scratch) -- caller passes out with room for k1-k0 values). */
  bool produce(uint64_t k0, uint64_t k1, uint32_t* out) {
    if (k0 < next || k1 < k0) return false;
    if (k0 > next) {   /* skip the gap, using out as scratch in pieces */
      uint64_t gap = k0 - next, room = k1 - k0 ? k1 - k0 : 1;
      while (gap) { uint64_t p = gap < room ? gap : room; if (!deliver(next, next + p, out)) return false; gap -= p; }
    }
    return deliver(k0, k1, out);
  }
  bool deliver(uint64_t k0, uint64_t k1, uint32_t* out) {
    uint64_t n = k1 - k0;
    uint64_t base = next;
    while (n) {
      mts_hstate& s = ops.st;
      if (s.carry_n) {
        uint32_t take = s.carry_n < n ? s.carry_n : (uint32_t)n;
        ops.take_carry(out + (next - base), take);
        n -= take; next += take;
        continue;
      }
      if (par_min && n >= par_min && max_par) {
        uint64_t m = n < max_par ? n : max_par;
        const uint32_t cap = ops.sparse_cap();   /* 0, or the most substreams whose start windows the sparse recurrence can supply */
        if (cap && cap < Smax) { uint64_t c = (uint64_t)cap * L; c -= c >> 7; if (mts_raw_budget(acc, c) > (uint64_t)cap * L) c = max_par / Smax * cap; if (m > c) m = c; }
        uint64_t S = (mts_raw_budget(acc, m) + L - 1) / L;
        ops.parallel((uint32_t)m, (uint32_t)S, out + (next - base));
        if (ops.st.shortfall) return false;
        /* parallel() delivered m values and parked the overshoot */
        n -= m; next += m;
      } else {
        uint64_t m = n;
        ops.serial(next, next + m, out + (next - base));
        n -= m; next += m;
      }
    }
    return true;
  }
  /* raw words consumed so far to deliver everything up to next-1 */
  uint64_t raw_consumed() const { return ops.st.raw_k1; }
};
