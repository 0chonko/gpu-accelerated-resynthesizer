#!/usr/bin/env python3
"""Large cases (3000x4000 and up) from a scanned page and its extended version.  usage: gen_large_cases.py
Needs RESYNTH_PAGE (2432x2660) and RESYNTH_FULL_PAGE (3022x4185)."""
import os, sys, numpy as np
from gen_cases import emit, disks, rect, page, uncrop
from PIL import Image
if not all(os.environ.get(k) for k in ('RESYNTH_PAGE', 'RESYNTH_FULL_PAGE')): sys.exit(__doc__)
full = np.array(Image.open(os.environ['RESYNTH_FULL_PAGE']).convert('RGB')); H, W = full.shape[:2]; assert (W, H) == (3022, 4185)
# page uncrop with few probes
uncrop(page(), ((3022-2432)//2, (4185-2660)//2), 'big_uncrop_p24', 'page uncrop, 24 probes', size=(3022, 4185), probes=24)
# whole 3000x4000 scan with a border added on all sides: corpus of 12M points
uncrop(full[:4000, :3000], (200, 200), 'big_uncrop_border', '3000x4000 image, 200 px border added')
t = np.zeros((H, W), bool)
rng = np.random.default_rng(7)
yy, xx = np.mgrid[:H, :W]
for _ in range(220):   # stains
    cx, cy = rng.integers(60, W-60), rng.integers(60, H-60); rx, ry = rng.integers(8, 55, 2)
    y0, y1, x0, x1 = max(cy-ry, 0), min(cy+ry+1, H), max(cx-rx, 0), min(cx+rx+1, W)
    t[y0:y1, x0:x1] |= ((xx[y0:y1, x0:x1]-cx)/rx)**2 + ((yy[y0:y1, x0:x1]-cy)/ry)**2 <= 1
emit('big_heal_stains', full, t, ~t, '220 stains healed, corpus = rest of the page')
t = rect(H, W, 760, 1340, 1500, 1500); emit('big_heal_hole', full, t, ~t, '1500x1500 hole, corpus = rest of the page')
t = np.abs(xx - (900 + 0.35*(yy-500))) < 6; t &= (yy > 500) & (yy < 3700); emit('big_heal_scratch', full, t, ~t, 'one long 11 px scratch, corpus = rest of the page')
