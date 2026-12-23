// Generates the seed-independent GF(2) jump table for gpu/rng (L=2^17, Smax=128) into data/mtjump_L131072_S128.bin.
// The polynomials depend only on the MT19937 recurrence, not on the seed.  usage: mtjump_gen OUT
#include <cstdio>
#include "../src/rng/mtstream.h"
int main(int argc, char **argv) {
  mts_jump J; if (!mts_jump_init(&J, 1u << 17, 128)) return 1;
  FILE *f = fopen(argc > 1 ? argv[1] : "data/mtjump_L131072_S128.bin", "wb"); if (!f) return 2;
  uint64_t hdr[3] = {0x4d544a554d50ull, J.L, J.g.size() - 1}; fwrite(hdr, 8, 3, f);
  fwrite(&J.phi, sizeof(mts_poly), 1, f); fwrite(&J.tL, sizeof(mts_poly), 1, f);
  for (size_t s = 0; s < J.g.size(); s++) fwrite(&J.g[s], sizeof(mts_poly), 1, f);
  fclose(f); return 0; }
