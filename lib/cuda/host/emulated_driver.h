#pragma once
/* The round driver of the CPU emulation: the same phases as the kernels, one lane after the other. */
#include "../phases/candidates.h"
#include "../phases/commit.h"
#include "../phases/finish.h"
#include "../phases/probes.h"
#include "options.h"
#include "verify.h"

class RoundDriver {
  const Dev d; const Options &opt;
public:
  RoundDriver(const Dev &d_, const Options &o) : d(d_), opt(o) {}
  Ctl run(Ctl c)
  {
    uint64_t sh; *d.ctl = c;
    while (d.ctl->status == ST_RUN) {
      ph_A(d, 0, 1); ph_scan(d, 0, 0, 1, &sh);
      for (uint32_t l = 0; l < 32; l++) ph_C(d, l, 0, 1);
      if (opt.verify) verify_commit(d);
      ph_D(d, 0, 1); ph_E(d, 0, 1); ph_F_emu(d); ph_scan(d, 1, 0, 1, &sh);
      ph_G(d, 0, 1); if (d.kb) ph_Hb_emu(d); else ph_H(d, 0, 1);
      ph_I(d, 0, 1); ph_Z(d);
    }
    return *d.ctl;
  }
  void report() const {}
};
