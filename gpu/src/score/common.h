// Shared host/device logic for the exact scoring kernels.
// Everything that decides an answer is HD (host+device) so host emulation exercises the same code.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
typedef uint32_t u32; typedef uint16_t u16; typedef uint8_t u8;
enum { NPR = 500, NBM = 16, JB = 10 };
static const u32 PEN = 65535u * 3u;          // MAX_WEIGHT*3 for a neighbour outside/masked corpus
static const u32 KEY_NONE = 0xFFFFFFFFu;     // out[] initial value; "improved" iff out < init_key
static const u32 INIT_CAP = (1u << 22) - 1;  // max sum is 15*196605 < 2^22, so clamping init keeps "score < init" exact

// ---- raw dump record (558 int32), written by dump_patch.py
struct Rec { int32_t h[10]; int32_t off[32]; u32 col[16]; u32 idx[NPR]; };
// h: 0 target_index 1 pass 2 x 3 y 4 nb 5 init 6 final 7 win_x 8 win_y 9 ndraws

// ---- per-target device info (self neighbour dropped, optionally reordered)
struct TInfo { u32 init_key; int nb; int16_t ox[16], oy[16]; u32 col[16]; };   // 136 bytes

// Metric table: identical expression to lib/matchWeighting.h (non-symmetric build), folded with |d| (the function is even).
static inline void make_metric(u16 *t256) {
  float cp = 0.117f;
  double den = log(((double)256 / (double)(cp * 256)) * ((double)256 / (double)(cp * 256)) + 1.0);
  for (int i = 0; i < 256; i++) {
    double x = i;
    double v = log((x / (cp * 256)) * (x / (cp * 256)) + 1.0) / den * (float)65535;
    t256[i] = (u16)v;
  }
}

template <class M> HD inline u32 nbcost(const M &m, u32 cp, u32 col) {
  if (!(cp >> 24)) return PEN;                  // clipped or masked probe neighbour
  int d0 = (int)(col & 255) - (int)(cp & 255);
  int d1 = (int)((col >> 8) & 255) - (int)((cp >> 8) & 255);
  int d2 = (int)((col >> 16) & 255) - (int)((cp >> 16) & 255);
  return m(d0 < 0 ? -d0 : d0) + m(d1 < 0 ? -d1 : d1) + m(d2 < 0 ? -d2 : d2);
}
// Score neighbours k0..k1-1 of probe j at (px,py). Rejects (returns false) as soon as (sum,j) >= current bound key.
// Exact because (sum,j) only grows and bound is always the key of a real probe (or init) -> any probe with
// (final,j) >= bound can never be the lexicographic minimum with score < init.
template <class F, class M, class B>
HD inline bool probe_range(const F &f, const M &m, const TInfo &in, int px, int py, int k0, int k1, u32 &sum, u32 j, B &bd) {
  for (int k = k0; k < k1; k++) {
    u32 cp = f(px + in.ox[k], py + in.oy[k]);
    sum += nbcost(m, cp, in.col[k]);
    if (((sum << JB) | j) >= bd.get()) return false;
  }
  return true;
}

// ---- host corpus
struct HostCorpus {
  int W = 0, H = 0; std::vector<u32> pix, pts; std::vector<u16> met;
  u32 operator()(int x, int y) const { return ((unsigned)x < (unsigned)W && (unsigned)y < (unsigned)H) ? pix[(size_t)y * W + x] : 0u; }
  void finish() { pts.clear(); for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (pix[(size_t)y * W + x] >> 24) pts.push_back(x | (y << 16));
    met.resize(256); make_metric(met.data()); }
};
struct HostMet { const u16 *t; HD u32 operator()(int d) const { return t[d]; } };

// ---- independent replica of the CPU loop (lib/synthesize.h computeBestFit + random loop), from the RAW record
// returns key (score<<10|j) or KEY_NONE if no probe beat init. Also gives draws used.
static inline u32 cpu_replica(const HostCorpus &c, const Rec &r, const u32 *idx, int *draws_used = nullptr) {
  HostMet m{c.met.data()};
  u32 best = (u32)r.h[5]; int win = -1; int nb = r.h[4]; int used = 0;
  for (int j = 0; j < NPR; j++) {
    used = j + 1;
    u32 pt = c.pts[idx[j]]; int px = pt & 0xffff, py = pt >> 16;
    u32 sum = 0; bool rej = false;
    for (int i = 0; i < nb; i++) {
      u32 cp = c(px + r.off[2 * i], py + r.off[2 * i + 1]);
      if (!(cp >> 24)) sum += PEN;
      else if (i) sum += nbcost(m, cp, r.col[i]);
      if (sum >= best) { rej = true; break; }
    }
    if (rej) continue;
    best = sum; win = j;
    if (sum == 0) break;
  }
  if (draws_used) *draws_used = used;
  return win < 0 ? KEY_NONE : ((best << JB) | (u32)win);
}

// ---- build TInfo from a record. order: sort neighbours by expected cost against the corpus colour histogram (desc).
struct OrderModel { double E[3][256]; };
static inline OrderModel make_order_model(const HostCorpus &c) {
  OrderModel om; double h[3][256] = {}; double n = 0;
  for (u32 p : c.pix) if (p >> 24) { h[0][p & 255]++; h[1][(p >> 8) & 255]++; h[2][(p >> 16) & 255]++; n++; }
  for (int ch = 0; ch < 3; ch++) for (int v = 0; v < 256; v++) { double s = 0; for (int u = 0; u < 256; u++) s += h[ch][u] * c.met[abs(v - u)]; om.E[ch][v] = s / n; }
  return om;
}
static inline TInfo make_info(const Rec &r, bool order, const OrderModel *om) {
  TInfo t; memset(&t, 0, sizeof t);
  u32 init = (u32)r.h[5]; if (init > INIT_CAP) init = INIT_CAP;
  t.init_key = init << JB;
  struct E { double w; int16_t x, y; u32 c; int i; }; E e[16]; int n = 0;
  for (int i = 0; i < r.h[4] && i < 16; i++) {
    if (i == 0 && r.off[0] == 0 && r.off[1] == 0) continue;   // self neighbour: cost 0 for any valid probe
    u32 c = r.col[i]; double w = om ? om->E[0][c & 255] + om->E[1][(c >> 8) & 255] + om->E[2][(c >> 16) & 255] : 0;
    e[n++] = E{w, (int16_t)r.off[2 * i], (int16_t)r.off[2 * i + 1], c, i};
  }
  if (order) std::stable_sort(e, e + n, [](const E &a, const E &b) { return a.w > b.w; });
  t.nb = n; for (int k = 0; k < n; k++) { t.ox[k] = e[k].x; t.oy[k] = e[k].y; t.col[k] = e[k].c; }
  return t;
}

// ---- bound holders usable on host
struct BLocal { u32 b; HD u32 get() const { return b; } HD void upd(u32 k) { if (k < b) b = k; } };
struct BRef { u32 *p; HD u32 get() const { return *p; } HD void upd(u32 k) { if (k < *p) *p = k; } };

// K2: one lane's state machine; one neighbour per step. Shared by kernel and host emulation.
struct Lane { int j; int k; u32 sum; int px, py; };
template <class F, class M, class B>
HD inline void lane_step(Lane &L, const F &f, const M &m, const TInfo &in, B &bd) {
  if (L.k < in.nb) {
    u32 cp = f(L.px + in.ox[L.k], L.py + in.oy[L.k]);
    L.sum += nbcost(m, cp, in.col[L.k]); L.k++;
    if (((L.sum << JB) | (u32)L.j) >= bd.get()) { L.j = -1; return; }
  }
  if (L.k == in.nb) { bd.upd((L.sum << JB) | (u32)L.j); L.j = -1; }
}
