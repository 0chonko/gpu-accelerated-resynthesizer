#!/usr/bin/env python3
"""Exactness test: runs ENGINE on the cases and compares every output byte with the CPU reference.

usage: check.py ENGINE [--gpu] [--cases PATTERN ...] [--repeats N] [--max-targets N] [--patch P ... --reference CPU_ENGINE]

--gpu runs through tools/gpurun and waits while the GPU is not available. ENGINE_* variables are passed on; ENGINE_CHUNK=1 makes the
engine pause for random numbers as often as possible. --patch tries other patch sizes, for which the reference is computed on the spot.
Exit code 0 only if every selected case ran and was exact."""
import argparse, fnmatch, os, subprocess, sys, tempfile, time
from cases import CASES, REFS, command, dims, info, names, on_gpu
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('engine'); ap.add_argument('--gpu', action='store_true'); ap.add_argument('--cases', nargs='+', default=['*']); ap.add_argument('--repeats', type=int, default=1)
ap.add_argument('--max-targets', type=int); ap.add_argument('--patch', type=int, nargs='+', default=[None]); ap.add_argument('--reference'); ap.add_argument('--timeout', type=int, default=900)
a = ap.parse_args()
if a.patch != [None] and not a.reference: ap.error('--patch needs --reference')
sel = [n for n in names() if any(fnmatch.fnmatch(n, p) for p in a.cases) and not (a.max_targets and info(n).get('targets', 1 << 60) > a.max_targets)]
if not sel: sys.exit(f'no case selected; is {CASES} filled? (tests/gen_cases.py)')

def run(cmd):
    while True:
        r = subprocess.run(on_gpu(cmd) if a.gpu else cmd, capture_output=True, text=True, timeout=a.timeout)
        if r.returncode != 75 or not a.gpu: return r
        print('GPU not available, waiting:', r.stderr.strip().splitlines()[-1:], flush=True); time.sleep(20)
def difference(name, out, ref):
    w, h = dims(name)
    if len(out) != len(ref): return f'{len(out)} bytes instead of {len(ref)}'
    px = [i for i in range(w * h) if out[3 * i:3 * i + 3] != ref[3 * i:3 * i + 3]]; mask = open(f'{CASES}/{name}/target.raw', 'rb').read()
    return f'{len(px)} of {w * h} pixels differ, first at x={px[0] % w} y={px[0] // w}, {sum(mask[i] != 255 for i in px)} of them outside the target'

ok = bad = 0
with tempfile.TemporaryDirectory(prefix='resynth-check-') as tmp:
    for name in sel:
        for patch in a.patch:
            label = name + (f' patch={patch}' if patch else ''); ref = f'{REFS}/{name}/out.rgb'
            if patch: ref = f'{tmp}/ref'; subprocess.run(command(a.reference, name, ref, patch), check=True, capture_output=True)
            if not os.path.exists(ref): print(f'{label:32s} NO REFERENCE'); bad += 1; continue
            want = open(ref, 'rb').read()
            for _ in range(a.repeats):
                out = f'{tmp}/out'
                if os.path.exists(out): os.remove(out)
                try: r = run(command(a.engine, name, out, patch))
                except subprocess.TimeoutExpired: print(f'{label:32s} FAILED  over {a.timeout} s'); bad += 1; continue
                if r.returncode or not os.path.exists(out): print(f'{label:32s} FAILED  exit {r.returncode}: {r.stderr.strip()[-300:]}', flush=True); bad += 1; continue
                got = open(out, 'rb').read(); sec = r.stdout.split('seconds=')[-1].split()[0]
                if got == want: ok += 1; print(f'{label:32s} EXACT   {sec} s', flush=True)
                else: bad += 1; print(f'{label:32s} DIFFERENT  {difference(name, got, want)}', flush=True)
print(f'{ok} exact, {bad} not'); sys.exit(bad != 0)
