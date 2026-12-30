#!/usr/bin/env python3
"""Complexity ratchet for C, C++ and CUDA sources, parsed with lizard (pip install lizard).

A function over a limit fails unless the baseline records it, and a recorded one fails when any of its numbers grows.
usage: complexity.py [--update] BASELINE DIR_OR_FILE...   (run from the repository root)"""
import json, pathlib, sys
import lizard

LIMITS = {'ccn': 15, 'lines': 100, 'params': 8}
SUFFIXES = {'.c', '.cpp', '.h', '.cu', '.cuh'}

def measure(paths):
    over = {}
    for root in map(pathlib.Path, paths):
        for f in [root] if root.is_file() else sorted(p for p in root.rglob('*') if p.suffix in SUFFIXES):
            # lizard picks its parser from the file name and does not know .cu or .cuh
            info = lizard.analyze_file.analyze_source_code(f'{f}.cpp', f.read_text(errors='replace'))
            for fn in info.function_list:
                got = {'ccn': fn.cyclomatic_complexity, 'lines': fn.length, 'params': fn.parameter_count}
                if any(got[k] > LIMITS[k] for k in LIMITS):
                    over[f'{f.as_posix()}:{fn.name}'] = got
    return over

def main(argv):
    update = '--update' in argv
    baseline_file, *paths = [a for a in argv if a != '--update']
    now = measure(paths)
    if update:
        pathlib.Path(baseline_file).write_text(json.dumps(now, indent=1, sort_keys=True) + '\n')
        return 0
    old = json.loads(pathlib.Path(baseline_file).read_text())
    bad = [f'{name}: {got}, allowed {old.get(name, LIMITS)}' for name, got in sorted(now.items())
           if any(got[k] > max(LIMITS[k], old.get(name, LIMITS)[k]) for k in LIMITS)]
    print('\n'.join(bad) or f'complexity ok ({len(now)} functions over the limits, none new or worse)')
    return bool(bad)

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
