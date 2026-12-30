#!/usr/bin/env python3
"""Generate the test cases: tests/data/cases/NAME/{rgb,target,corpus}.raw, dims, info.json. Deterministic.  usage: gen_cases.py [NAME...]
Each case aims at one property, named in 'edge' in info.json. Cases cut from a scanned page need that page as RESYNTH_PAGE (2432x2660 TIFF);
without it they are skipped."""
import json, os, sys
import numpy as np
from PIL import Image
from cases import CASES as OUT, ROOT
Image.MAX_IMAGE_PIXELS = None
IMG = os.path.join(ROOT, '..', 'test', 'in_images')
PAGE = os.environ.get('RESYNTH_PAGE', '')
CASES = {}
def case(f): CASES[f.__name__] = f; return f
def png(n): return np.array(Image.open(os.path.join(IMG, n)).convert('RGB'))
def rect(H, W, x0, y0, w, h):
    m = np.zeros((H, W), bool); m[y0:y0+h, x0:x0+w] = True; return m
def ellipse(H, W, cx, cy, rx, ry):
    y, x = np.mgrid[:H, :W]; return ((x-cx)/rx)**2 + ((y-cy)/ry)**2 <= 1
def emit(name, rgb, tmask, cmask, edge, **extra):
    H, W = tmask.shape; assert rgb.shape == (H, W, 3) and cmask.shape == (H, W)
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    np.ascontiguousarray(rgb, np.uint8).tofile(d + '/rgb.raw')
    (tmask.astype(np.uint8) * 255).tofile(d + '/target.raw'); (cmask.astype(np.uint8) * 255).tofile(d + '/corpus.raw')
    open(d + '/dims', 'w').write(f'{W} {H}')
    nc = int(cmask.sum()); info = dict(name=name, W=W, H=H, targets=int(tmask.sum()), corpus=nc,
        corpus_pow2=bool(nc & (nc-1) == 0), edge=edge, patch=16, probes=500); info.update(extra)
    json.dump(info, open(d + '/info.json', 'w'), indent=1); print(name, W, H, 'targets', info['targets'], 'corpus', nc)

# ---------- central hole heals on real images ----------
@case
def heal_brick():
    a = png('brick.png'); H, W = a.shape[:2]; t = rect(H, W, W//2-80, H//2-80, 160, 160)
    emit('heal_brick', a, t, ~t, 'central hole heal, real image, non-pow2 corpus, full 500 draws')
@case
def heal_grass():
    a = png('grass-input.png'); H, W = a.shape[:2]; t = rect(H, W, W//2-25, H//2-23, 51, 47)
    emit('heal_grass', a, t, ~t, 'central hole heal, small odd-sized image')
@case
def heal_donkey():
    a = png('donkey_original.png'); H, W = a.shape[:2]; t = ellipse(H, W, W//2, H//2, 60, 40)
    emit('heal_donkey', a, t, ~t, 'elliptical (irregular) hole heal')
@case
def heal_ufo_corner():
    a = png('ufo-input.png'); H, W = a.shape[:2]; t = rect(H, W, W-70, H-60, 70, 60)
    emit('heal_ufo_corner', a, t, ~t, 'hole touching the image corner: neighbours clipped by the canvas, shifted corpus offsets')
@case
def heal_zap_stripe():
    a = png('zap-texture.png'); H, W = a.shape[:2]; t = rect(H, W, W//2-20, 0, 40, H)
    emit('heal_zap_stripe', a, t, ~t, 'full-height stripe hole: context only left/right, canvas edge above/below')
@case
def heal_wander_gray():
    a = png('wander.png'); H, W = a.shape[:2]; t = rect(H, W, W//2-40, H//2-40, 80, 80)
    emit('heal_wander_gray', a, t, ~t, 'grayscale source converted to RGB (R=G=B)')

# ---------- flat / few-colour: perfect matches, partial draw counts, early stop ----------
def blobs(H, W, k, ncol, seed):
    r = np.random.default_rng(seed); sx = r.integers(0, W, k); sy = r.integers(0, H, k)
    pal = r.integers(0, 256, (ncol, 3)); col = r.integers(0, ncol, k)
    y, x = np.mgrid[:H, :W]; d = (x[..., None]-sx)**2 + (y[..., None]-sy)**2
    return pal[col[d.argmin(-1)]].astype(np.uint8)
@case
def flat_gray():
    a = np.full((120, 120, 3), 117, np.uint8); t = rect(120, 120, 40, 40, 40, 40)
    emit('flat_gray', a, t, ~t, 'flat image: every probe perfect; stops early after pass 2 (betters==0)')
for _k, _nc, _hole in [(10, 3, 60), (40, 3, 60), (120, 4, 60)]:
    def _mk(k=_k, nc=_nc, hole=_hole):
        nm = f'blobs_k{k}'; a = blobs(200, 200, k, nc, 7+k); t = rect(200, 200, 70, 70, hole, hole)
        emit(nm, a, t, ~t, f'{nc}-colour Voronoi blobs ({k} sites): perfect matches found inside the 500 random draws -> PARTIAL draw counts')
    _mk.__name__ = f'blobs_k{_k}'; CASES[_mk.__name__] = _mk
@case
def blobs_big_k300():
    a = blobs(300, 300, 300, 3, 99); t = rect(300, 300, 90, 90, 120, 120)
    emit('blobs_big_k300', a, t, ~t, '3-colour fine Voronoi (300 sites), 14400 targets: many boundary targets -> partial draws')
@case
def specks_flat():
    r = np.random.default_rng(11); a = np.full((200, 200, 3), 90, np.uint8); m = r.random((200, 200)) < 0.01; a[m] = r.integers(0, 256, (int(m.sum()), 3))
    t = rect(200, 200, 60, 60, 80, 80); emit('specks_flat', a, t, ~t, 'flat image with 1% random specks: perfect matches only in speck-free neighbourhoods')
@case
def blocks2():
    r = np.random.default_rng(3); b = r.integers(0, 2, (25, 25)); a = np.kron(b, np.ones((8, 8), int)); a = (a[..., None] * 200 + 20).astype(np.uint8).repeat(3, 2)
    t = rect(200, 200, 72, 72, 56, 56); emit('blocks2', a, t, ~t, '2-colour 8x8 blocks: frequent perfect matches, early stop likely')

# ---------- tiny targets / corpora / canvases ----------
@case
def tiny_target_1():
    a = png('brick.png')[100:164, 100:164]; t = rect(64, 64, 30, 30, 1, 1)
    emit('tiny_target_1', a, t, ~t, 'single target pixel (passes 3..6 have n=0)')
@case
def tiny_target_9():
    a = png('brick.png')[100:196, 100:196]; t = rect(96, 96, 40, 40, 3, 3)
    emit('tiny_target_9', a, t, ~t, '3x3 target, <100 pixels')
@case
def tiny_target_81():
    a = png('grass-input.png'); H, W = a.shape[:2]; t = rect(H, W, 60, 60, 9, 9)
    emit('tiny_target_81', a, t, ~t, '9x9 target, <100 pixels')
@case
def tiny_corpus_25():
    a = png('brick.png')[:80, :80]; t = rect(80, 80, 50, 50, 20, 20); c = rect(80, 80, 5, 5, 5, 5)
    emit('tiny_corpus_25', a, t, c, '25-pixel corpus (non-pow2), patches mostly fall outside the corpus')
@case
def tiny_corpus_16_pow2():
    a = png('brick.png')[:80, :80]; t = rect(80, 80, 50, 50, 20, 20); c = rect(80, 80, 5, 5, 4, 4)
    emit('tiny_corpus_16_pow2', a, t, c, 'control: power-of-two corpus count 16 (GLib uses no rejection)')
@case
def tiny_corpus_1():
    a = png('brick.png')[:80, :80]; t = rect(80, 80, 50, 50, 20, 20); c = rect(80, 80, 9, 9, 1, 1)
    emit('tiny_corpus_1', a, t, c, 'one-pixel corpus: g_rand_int_range(0,1)')
@case
def tiny_corpus_7_L():
    a = png('grass-input.png')[:90, :90]; t = rect(90, 90, 40, 40, 30, 30); c = np.zeros((90, 90), bool); c[10, 10:14] = 1; c[11:14, 10] = 1
    emit('tiny_corpus_7_L', a, t, c, '7-pixel L-shaped corpus')
@case
def tiny_canvas_3x3():
    a = np.array(png('brick.png')[200:203, 200:203]); t = rect(3, 3, 1, 1, 1, 1); c = ~t
    emit('tiny_canvas_3x3', a, t, c, 'canvas smaller than the patch: every target has <16 usable neighbours in every pass')
@case
def tiny_canvas_4x4():
    a = png('brick.png')[200:204, 200:204]; t = rect(4, 4, 1, 1, 2, 2); c = ~t
    emit('tiny_canvas_4x4', a, t, c, '4x4 canvas, 2x2 target')

# ---------- irregular masks ----------
def disks(H, W, n, rmin, rmax, seed):
    r = np.random.default_rng(seed); m = np.zeros((H, W), bool)
    for _ in range(n): m |= ellipse(H, W, r.integers(0, W), r.integers(0, H), r.integers(rmin, rmax), r.integers(rmin, rmax))
    return m
@case
def irregular_salt():
    a = png('grass-input.png'); H, W = a.shape[:2]; r = np.random.default_rng(5); t = r.random((H, W)) < 0.15; c = ~t
    emit('irregular_salt', a, t, c, '15% scattered single-pixel targets: rich context, no contiguous holes')
@case
def irregular_ring_thin():
    a = png('brick.png')[:160, :160]; H, W = 160, 160; t = rect(H, W, 20, 20, 120, 120) & ~rect(H, W, 22, 22, 116, 116)
    c = ~t; emit('irregular_ring_thin', a, t, c, '2-px wide ring target (thin target, corpus includes enclosed interior)')
@case
def irregular_blobs():
    a = png('donkey_original.png'); H, W = a.shape[:2]; t = disks(H, W, 8, 8, 30, 1); c = ~t & disks(H, W, 12, 40, 120, 2)
    emit('irregular_blobs', a, t, c, 'union-of-disk targets, corpus is a disjoint irregular blob union with holes')
@case
def irregular_diag_band():
    a = png('ufo-input.png'); H, W = a.shape[:2]; y, x = np.mgrid[:H, :W]; t = np.abs((x-y*1.4)-60) < 9; c = ~t & ((x % 7) > 1)
    emit('irregular_diag_band', a, t, c, 'diagonal band target, corpus striped by columns (holes everywhere)')
@case
def corpus_overlaps_target():
    a = png('grass-input.png'); H, W = a.shape[:2]; t = rect(H, W, 50, 50, 40, 40); c = np.ones((H, W), bool)
    emit('corpus_overlaps_target', a, t, c, 'corpus mask includes the target area (original pixels), as in a GIMP heal with no exclusion')

# ---------- few usable neighbours ----------
@case
def noctx_all():
    a = png('grass-input.png')[:48, :48]; t = np.ones((48, 48), bool); c = np.ones((48, 48), bool)
    emit('noctx_all', a, t, c, 'no context at all: first targets have only themselves as neighbour (score 0 -> perfect)')
@case
def noctx_corner():
    a = png('grass-input.png')[:64, :64]; t = np.ones((64, 64), bool); t[:2, :2] = False; c = np.ones((64, 64), bool)
    emit('noctx_corner', a, t, c, 'only a 2x2 context pixel block: neighbour count grows 1..16 over the first targets')
@case
def sparse_context_far():
    a = png('ufo-input.png')[:128, :128]; t = np.ones((128, 128), bool); t[0, :] = False; t[:, 0] = False; c = ~t
    emit('sparse_context_far', a, t, c, 'context is a 1-px L at the border; most targets are far from any context')

# ---------- scanned page (read-only source) ----------
class NoPage(Exception): pass
def page():
    if not PAGE: raise NoPage
    return np.array(Image.open(PAGE).convert('RGB'))
def uncrop(pg, border, name, edge, size=None, **kw):
    ph, pw = pg.shape[:2]; sx, sy = border; W, H = size or (pw + 2*sx, ph + 2*sy)
    a = np.zeros((H, W, 3), np.uint8); a[sy:sy+ph, sx:sx+pw] = pg
    c = np.zeros((H, W), bool); c[sy:sy+ph, sx:sx+pw] = True; t = ~c
    emit(name, a, t, c, edge, **kw)
@case
def medium_uncrop():
    pg = page()[950:1710, 836:1596]; uncrop(pg, (150, 150), 'medium_uncrop', 'about 0.55M targets: uncrop frame around a 760x760 crop of the page')
@case
def medium_heal():
    pg = page()[300:1300, 200:1200]; H = W = 1000; t = rect(H, W, 150, 150, 700, 700)
    emit('medium_heal', pg, t, ~t, 'about 0.49M targets: 700x700 centre hole in a 1000x1000 page crop, corpus = 150-px ring')
@case
def large_uncrop_6M():
    pg = page(); assert pg.shape[:2] == (2660, 2432)
    uncrop(pg, ((3022-2432)//2, (4185-2660)//2), 'large_uncrop_6M', '6.1M targets: canvas 3022x4185 , page in the centre', size=(3022, 4185))
@case
def brick_uncrop():
    pg = png('brick.png'); uncrop(pg, (51, 51), 'brick_uncrop', 'border around a small image, corpus = the whole image')
@case
def gimp_brick_uncrop_ring():
    # The geometry of GIMP's uncrop on one canvas: the original centred at 51,51, the target is the border around it, the corpus a
    # 51-pixel ring inside it.
    a = png('brick.png'); h, w = a.shape[:2]; W = H = 614; o = 51
    rgb = np.zeros((H, W, 3), np.uint8); rgb[o:o+h, o:o+w] = a
    c = np.zeros((H, W), bool); c[o:o+h, o:o+w] = True; c[o+51:o+h-51, o+51:o+w-51] = False; t = np.ones((H, W), bool); t[o:o+h, o:o+w] = False
    emit('gimp_brick_uncrop_ring', rgb, t, c, 'GIMP uncrop geometry: 114852 targets, 94044-px ring corpus ')

if __name__ == '__main__':
    names = sys.argv[1:] or list(CASES)
    for n in names:
        try: CASES[n]()
        except NoPage: print(n, 'skipped: RESYNTH_PAGE is not set')
