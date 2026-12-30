#pragma once
/* Everything the phases share: the control block, and the pointers and sizes of one run. */
#include <stdint.h>
#include "probe_format.h"

enum { ST_RUN = 0, ST_NEED_CHUNK = 1, ST_DONE = 2, ST_BROKEN = 3 };

struct Ctl {
  uint32_t status, pass, P, E, P2, firstbad, nset, nr, ntouched, betters, cpold, npred, blkdone, pad1;
  uint64_t oP, oP2, gend;
  uint64_t rounds, committed, firstEv, redoH, redoR, perfectEv, draws;
};

struct Dev {
  int W, H, N, ncorp, P, probes, npass, Wn;
  int passN[6];
  uint64_t smask;                     /* random stream ring: smask+1 entries indexed by absolute position & smask */
  uint32_t wm;                        /* Wn - 1 */
  const uint32_t *cpix, *timg;
  const int32_t *cpts, *tpos;
  const int32_t *nb[2], *nj[2]; const uint8_t *nc[2];
  const uint16_t *metric; const float *wtab; uint32_t *stream;
  /* per target */
  int32_t *sv, *old; uint16_t *lastDraws;
  /* maps (W*H) */
  uint64_t *rprob; uint32_t *fmW, *touched;   /* rprob: (round stamp << 32) | (last marker index + 1); atomicMax = last writer wins */
  /* window ring, per slot r = k & wm; arrays with stride P are indexed r*P+e */
  int32_t *srcp, *soff, *cand, *marks, *roff; uint32_t *pix, *rpix, *cscore; uint8_t *cskip;
  uint32_t *hbest, *rdraws, *kindf; int32_t *hpt;
  uint8_t *perf, *nm, *estop, *evald, *rd, *rnb, *kindb, *pdeps, *pperf;
  uint64_t *skip, *skey; int64_t *offused;
  uint32_t *gscr;                     /* scan scratch [Wn] */
  uint64_t *offB, *offG;              /* [Wn+1] offsets relative to the window start */
  uint32_t *setlist, *rlist, *predlist;
  /* probe batches: per queued target a TInfo, up to 500 probe points, one result key */
  int kb; TInfo *tinfo; uint32_t *idxb, *outk, *rpos; const uint16_t *metric256;   /* idxb[q*NPR+j]: probe POINT (x | y<<16) of probe j of set target q */
  int crect, cx0, cy0, cbw, cbh, ctw; uint64_t cmagic; const uint32_t *ctile; int ksel, sord, worder;   /* corpus bounding box, rectangle arithmetic, tiled copy; ksel: 1 k1_pp, 2 k1_big; sord: neighbour order aware of tiles */
  Ctl *ctl;
};
