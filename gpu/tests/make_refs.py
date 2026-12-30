#!/usr/bin/env python3
"""Compute CPU references with the stock engine: tests/data/refs/NAME/out.rgb.  usage: make_refs.py CPU_ENGINE [NAME...]
Existing references are kept. The large cases take from one to twenty minutes each."""
import os, subprocess, sys
from cases import REFS, command, names
if len(sys.argv) < 2: sys.exit(__doc__)
for n in sys.argv[2:] or names():
    d = f'{REFS}/{n}'
    if os.path.exists(f'{d}/out.rgb'): continue
    os.makedirs(d, exist_ok=True); r = subprocess.run(command(os.path.abspath(sys.argv[1]), n, f'{d}/tmp.rgb'), capture_output=True, text=True, check=True)
    open(f'{d}/run.log', 'w').write(r.stdout); os.rename(f'{d}/tmp.rgb', f'{d}/out.rgb'); print(n, r.stdout.strip(), flush=True)
