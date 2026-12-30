#!/usr/bin/env python3
"""The engine library built with synth-cuda, against itself on the CPU.  usage: library.py REF
REF is reference/cpu_ref.c linked to that library.  Each job runs with the GPU forced on and off; the outputs must be identical."""
import os, subprocess, sys, tempfile
from cases import CASES, REFS, command, dims, info, names, on_gpu

ref = os.path.abspath(sys.argv[1]); tmp = tempfile.mkdtemp(); bad = 0

def run(name, env):
    out = f'{tmp}/{len(os.listdir(tmp))}.rgb'
    r = subprocess.run(on_gpu(command(ref, name, out)), capture_output=True, text=True, env={**os.environ, 'RESYNTH_CUDA_LOG': '1', **env})
    return r, open(out, 'rb').read() if r.returncode == 0 else None

def check(label, ok, r):
    global bad
    bad += not ok
    if not ok: print(label, 'FAILED', r.returncode, r.stdout.strip()[-200:], r.stderr.strip()[-300:])

# every case against the stored reference
for n in names():
    if not os.path.exists(f'{REFS}/{n}/out.rgb'): continue
    r, got = run(n, {'RESYNTH_CUDA': 'force'})
    check(n, got == open(f'{REFS}/{n}/out.rgb', 'rb').read() and 'CUDA engine' in r.stderr, r)
print('cases done,', bad, 'failed')

# context modes, and a corpus smaller than the image
small = [n for n in names() if info(n)['targets'] <= 30000]
jobs = [(f'context {c}', {'RESYNTH_TEST_CONTEXT': str(c)}) for c in range(9)]
jobs += [('crop', {'RESYNTH_TEST_CROP': None, 'RESYNTH_TEST_CONTEXT': c}) for c in ('0', '1', '5')]
count = 0
for n in small:
    w, h = dims(n)
    if min(w, h) < 64: continue
    for label, env in jobs:
        if label == 'crop': env = {**env, 'RESYNTH_TEST_CROP': f'3 5 {w // 2} {h // 3}'}
        a, cpu = run(n, {**env, 'RESYNTH_CUDA': '0'}); b, gpu = run(n, {**env, 'RESYNTH_CUDA': 'force'})
        if a.returncode: continue          # the CPU engine rejects the job, e.g. a corpus with nothing selected
        count += 1
        check(f'{n} {label} {env}', gpu == cpu and ('CUDA engine' in b.stderr), b)
print(count, 'context and crop jobs done,', bad, 'failed in total')

# ways out
n = 'heal_brick'; good = open(f'{REFS}/{n}/out.rgb', 'rb').read()
r, got = run(n, {'RESYNTH_CUDA': '0'}); check('off', got == good and 'turned off' in r.stderr, r)
r, got = run(n, {'CUDA_VISIBLE_DEVICES': ''}); check('no GPU falls back', got == good and 'CPU engine (CUDA failed)' in r.stderr, r)
r, got = run(n, {'RESYNTH_TEST_CANCEL': '1'}); check('cancel', r.returncode == 0 and 'cancelled=1' in r.stdout and got != good, r)
print('all done,', bad, 'failed')
sys.exit(bool(bad))
