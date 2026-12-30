#!/usr/bin/env python3
"""Side-by-side video of the CPU and the GPU engine filling the same image, from recorded runs.
usage: render.py CASE TRACE GPU_TIMELINE CPU_SECONDS OUT.mp4 [--cpu-benchmark SECONDS] [--still SECONDS OUT.png]

TRACE is the CPU recording (see trace_cpu.py). Both engines go through the same sequence of pixels and colours, so it supplies the picture
for both sides; how far each side has come at a given time comes from its own recording. The video runs in real time until the GPU is done
and for HOLD seconds more. Then the CPU clock is sped up, by the factor shown on screen."""
import argparse, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tests'))
from cases import CASES, dims
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for a in ('case', 'trace', 'gpu_timeline'): ap.add_argument(a)
ap.add_argument('cpu_seconds', type=float); ap.add_argument('out'); ap.add_argument('--cpu-benchmark', type=float, help='scale the CPU clock to this total: the recording itself may have shared the machine')
ap.add_argument('--still', nargs=2, action='append', default=[])
a = ap.parse_args()
VW, VH, FPS = 1920, 1080, 60; INTRO, HOLD, FAST, OUTRO = 1.0, 1.5, 12.0, 4.0
BG, INK, MUT, LINE, EMPTY, CPU_C, GPU_C = (16, 17, 20), (240, 240, 240), (150, 153, 160), (52, 55, 62), (44, 50, 64), (244, 114, 48), (64, 145, 240)

# recordings
W, H = dims(a.case); tr = np.memmap(a.trace, np.dtype([('x', '<u2'), ('y', '<u2'), ('c', 'u1', 4)]), 'r'); N = len(tr)
tm = np.fromfile(a.trace + '.times'); cpu_t0 = tm[-1] - a.cpu_seconds * (len(tm) * 4096 / N if len(tm) * 4096 < N else 1)
ct = np.concatenate([[0], tm - cpu_t0, [a.cpu_seconds]]); cn = np.concatenate([[0], np.arange(1, len(tm) + 1) * 4096, [N]])
if a.cpu_benchmark: ct = ct * (a.cpu_benchmark / a.cpu_seconds)
g = np.loadtxt(a.gpu_timeline); gt = np.concatenate([[0], g[:, 0]]); gn = np.concatenate([[0], g[:, 1]]); T_GPU, T_CPU = gt[-1], ct[-1]; assert gn[-1] == N, (gn[-1], N)
targets = int((np.fromfile(f'{CASES}/{a.case}/target.raw', np.uint8) == 255).sum())
ends = [targets, 2 * targets]; k = targets                         # passes: n, n, then 3/4 of the one before
while ends[-1] < N: k = k * 3 // 4; ends.append(min(ends[-1] + k, N))
assert ends[-1] == N

class Side:
    def __init__(s, name, sub, colour, t, n, total, x):
        s.name, s.sub, s.colour, s.t, s.n, s.total, s.x = name, sub, colour, t, n, total, x; s.done = 0
        s.px = np.fromfile(f'{CASES}/{a.case}/rgb.raw', np.uint8).reshape(H, W, 3).copy(); s.px[np.fromfile(f'{CASES}/{a.case}/target.raw', np.uint8).reshape(H, W) == 255] = EMPTY; s.small = None
    def advance(s, t):
        m = int(np.interp(t, s.t, s.n)); m = max(m, s.done)
        while s.done < m or s.small is None:                       # one pass at a time, so that a pixel occurs once per assignment
            e = min([m] + [p for p in ends if p > s.done]); q = tr[s.done:e]; s.px[q['y'], q['x']] = q['c'][:, :3]; s.done = e
            if s.done >= m: s.small = Image.fromarray(s.px).resize((PW, PH), Image.BOX); break

PH = 780; PW = round(PH * W / H); TOP = 150; GAP = 300; X0 = (VW - 2 * PW - GAP) // 2
F = os.environ.get('FONT', '/usr/share/fonts/rsms-inter-fonts/Inter-%s.ttf')   # Inter; %s is the weight; font = lambda w, z: ImageFont.truetype(F % w, z)
f_name, f_sub, f_clock, f_note, f_big = font('Bold', 34), font('Regular', 22), font('SemiBold', 40), font('Regular', 24), font('Bold', 46)
def clock(t): return f'{int(t // 60)}:{t % 60:04.1f}'
def frame(sides, times, note, factor):
    im = Image.new('RGB', (VW, VH), BG); d = ImageDraw.Draw(im)
    d.text((VW / 2, 34), note, INK, f_note, 'mt')
    for s, t in zip(sides, times):
        x = s.x; im.paste(s.small, (x, TOP)); fin = s.done >= N and t >= s.total
        d.text((x, 74), s.name, s.colour, f_name); d.text((x, 116), s.sub, MUT, f_sub)
        d.text((x + PW, 70), clock(min(t, s.total)), INK, f_clock, 'ra', features=['tnum'])
        y = TOP + PH + 18; d.rounded_rectangle((x, y, x + PW, y + 12), 6, LINE); w = PW * s.done / N
        if w > 12: d.rounded_rectangle((x, y, x + w, y + 12), 6, s.colour)
        for e in ends[:-1]: d.line((x + PW * e / N, y, x + PW * e / N, y + 11), BG, 2)
        p = next(i for i, e in enumerate(ends) if s.done < e or i == len(ends) - 1) + 1
        d.text((x, y + 26), 'done' if fin else 'preparing' if s.done == 0 else f'pass {p} of {len(ends)}: ' + ('filling' if p == 1 else 'refining'), INK if fin else MUT, f_sub)
        d.text((x + PW, y + 26), f'{100 * s.done / N:.1f}%', MUT, f_sub, 'ra', features=['tnum'])
    d.text((VW / 2, VH - 32), FOOT, MUT, font('Regular', 18), 'mb')
    m = VW / 2; ym = TOP + PH / 2
    if factor > 1: d.text((m, ym - 12), f'× {factor:.0f}', CPU_C, f_big, 'mm'); d.text((m, ym + 34), 'CPU sped up', MUT, f_sub, 'mm')
    elif factor == 1: d.text((m, ym - 12), 'real time', INK, f_name, 'mm')
    elif factor < 0: d.text((m, ym - 32), f'{T_CPU / T_GPU:.0f}×', GPU_C, f_big, 'mm'); d.text((m, ym + 14), 'faster', INK, f_note, 'mm'); d.text((m, ym + 58), 'same bytes', MUT, f_sub, 'mm')
    return im

FOOT = 'Both sides are recorded runs.' + (' The CPU clock is scaled to its benchmark time on a quiet machine.' if a.cpu_benchmark else ''); real = T_GPU + HOLD; factor = (T_CPU - real) / FAST; title = f'Filling {targets / 1e6:.2f} million pixels of a {W} × {H} image, 500 random tries per pixel'
def state(v):
    """video time -> (engine time, factor shown)"""
    if v < INTRO: return 0, 0
    v -= INTRO
    if v < real: return v, 1
    v -= real
    return (real + v * factor, factor) if v < FAST else (T_CPU, -1)
sides = [Side('CPU', 'Core i7-11700, one core', CPU_C, ct, cn, T_CPU, X0), Side('GPU', 'RTX 3060 Ti', GPU_C, gt, gn, T_GPU, X0 + PW + GAP)]
total = INTRO + real + FAST + OUTRO; stills = sorted((float(t), p) for t, p in a.still)
if a.out == '-': frames = [t for t, _ in stills]; enc = None
else:
    frames = [i / FPS for i in range(int(total * FPS))]
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{VW}x{VH}', '-r', str(FPS), '-i', '-', '-c:v', os.environ.get('CODEC', 'libopenh264'), '-b:v', '14M', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)
print(f'{total:.1f} s video, GPU {T_GPU:.2f} s, CPU {T_CPU:.1f} s, factor {factor:.1f}', flush=True)
for v in frames:
    t, fac = state(v)
    for s in sides: s.advance(t)
    im = frame(sides, (t, t), title, fac)
    while stills and v >= stills[0][0]: im.save(stills.pop(0)[1])
    if enc: enc.stdin.write(im.tobytes())
if enc: enc.stdin.close(); assert enc.wait() == 0
ref = f'{CASES}/../refs/{a.case}/out.rgb'
if os.path.exists(ref) and sides[0].done == N: assert all((s.px == np.fromfile(ref, np.uint8).reshape(H, W, 3)).all() for s in sides); print('last picture equals the reference on both sides')
