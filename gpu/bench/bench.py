#!/usr/bin/env python3
"""Timing on a quiet machine: one run at a time, interleaved, disturbed runs thrown away, every output compared with the reference.

usage: bench.py LOG.jsonl --gpu NAME=PATH ... --cpu NAME=PATH ... --threaded NAME=PATH ... --case CASE ... [--repeats N]

Start again with the same log to continue; finished steps are skipped. Quiet = no other GPU compute process and other programs using
fewer than MAX_OTHER cores in total. A desktop alone can need about one core, so "zero load" is not required; the load present during
each run is recorded with it. GPU engines run through gpurun, which stops a run after 60 s; such a run is logged as a timeout.
CPU engines are pinned to one core. --threaded engines may use every core; their output varies from run to run, so for them the share of filled
pixels that differ from the reference is recorded as well."""
import argparse, json, os, resource, signal, subprocess as sp, sys, time, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT + '/tests')
from cases import CASES, REFS, command, on_gpu
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('log')
for o in ('--gpu', '--cpu', '--threaded', '--case'): ap.add_argument(o, nargs='+', default=[])
ap.add_argument('--repeats', type=int, default=5); args = ap.parse_args(); log = os.path.abspath(args.log)
MAX_OTHER = 2.0; CORE = '15'; HZ = os.sysconf('SC_CLK_TCK')
say = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
def busy():                                         # busy core-seconds of the whole machine since boot
    v = list(map(int, open('/proc/stat').readline().split()[1:9])); return (sum(v) - v[3] - v[4]) / HZ
def foreign(own=()):                                # other GPU compute processes
    r = sp.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.split()
    return [p for p in r if int(p) not in own]
def family(pid):                                    # pid and all its descendants
    out = sp.run(['ps', '-eo', 'pid=,ppid='], capture_output=True, text=True).stdout.split(); kids = {}
    for p, q in zip(out[::2], out[1::2]): kids.setdefault(int(q), []).append(int(p))
    s, todo = set(), [pid]
    while todo: x = todo.pop(); s.add(x); todo += kids.get(x, [])
    return s
def cpu_of(pids):
    t = 0
    for p in pids:
        try: f = open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split(); t += int(f[11]) + int(f[12])
        except OSError: pass
    return t / HZ
def differing(got, ref, case):                       # share of the filled pixels whose colour differs
    import numpy as np
    a, b = (np.frombuffer(x, np.uint8).reshape(-1, 3) for x in (got, ref)); fill = np.fromfile(f'{CASES}/{case}/target.raw', np.uint8) == 255
    return round(float((a != b).any(1)[fill].mean()), 4)
def wait_quiet(need=60):
    t0 = None; told = 0
    while True:
        b, t = busy(), time.time(); time.sleep(5); o = (busy() - b) / (time.time() - t); f = foreign()
        if f or o >= MAX_OTHER:
            t0 = None
            if time.time() - told > 1200: say(f'waiting: other GPU jobs {len(f)}, other CPU {o:.1f} cores'); told = time.time()
        else:
            t0 = t0 or t
            if time.time() - t0 >= need: return
def run(kind, exe, case):
    with tempfile.TemporaryDirectory(prefix='resynth-bench-') as td:
        out = f'{td}/o.rgb'; cmd = command(exe, case, out)
        cmd = on_gpu(cmd) if kind == 'gpu' else ['taskset', '-c', CORE] + cmd if kind == 'cpu' else cmd
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN); b0, t0 = busy(), time.time(); bad = None; last = (b0, t0, 0.0); peak = 0.0
        with open(f'{td}/log', 'w+') as lf:
            p = sp.Popen(cmd, stdout=lf, stderr=sp.STDOUT, start_new_session=True)
            while True:
                try: p.wait(5); break
                except sp.TimeoutExpired: pass
                fam = family(p.pid); c = cpu_of(fam); b, t = busy(), time.time(); o = (b - last[0] - (c - last[2])) / (t - last[1]); last = (b, t, c); peak = max(peak, o)
                f = foreign(fam)
                if f or o >= 2 * MAX_OTHER:
                    bad = f'disturbed after {t - t0:.0f} s: other GPU jobs {len(f)}, other CPU {o:.1f} cores'; os.killpg(p.pid, signal.SIGTERM); p.wait(); break
            lf.seek(0); text = lf.read()
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN); own = r1.ru_utime + r1.ru_stime - r0.ru_utime - r0.ru_stime
        other = max(0.0, busy() - b0 - own) / (time.time() - t0)
        if bad: return None, bad
        if p.returncode == 75: return None, 'gpurun refused (75)'
        if foreign() or other >= MAX_OTHER: return None, f'disturbed: other CPU {other:.1f} cores'
        if p.returncode in (124, 137): return dict(timeout=True, exact=None), None
        if p.returncode or 'seconds=' not in text: return dict(failed=p.returncode, note=text[-300:], exact=None), None
        got, ref = open(out, 'rb').read(), open(f'{REFS}/{case}/out.rgb', 'rb').read(); exact = got == ref
        extra = dict(cpu_seconds=round(own, 1), differing=differing(got, ref, case)) if kind == 'threaded' else {}
        return dict(seconds=float(text.split('seconds=')[-1].split()[0]), exact=exact, other_cores=round(other, 2), peak=round(peak, 2), **extra), None
rows = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
def step(kind, name, exe, case, n):
    """makes sure n runs of this engine and case are in the log; a timeout or failure is logged once and not repeated"""
    while True:
        done = [r for r in rows if r['name'] == name and r['case'] == case]
        if len(done) >= n or any('seconds' not in r for r in done): return
        wait_quiet(60 if not step.fresh else 5); r, err = run(kind, exe, case); step.fresh = err is None
        if err: say(name, case, 'not counted:', err); continue
        r = dict(kind=kind, name=name, case=case, when=time.strftime('%F %T'), **r); rows.append(r); open(log, 'a').write(json.dumps(r) + '\n')
        say(name, case, r.get('seconds', 'TIMEOUT' if r.get('timeout') else 'FAILED'), {True: 'EXACT', False: 'DIFFERENT', None: ''}[r['exact']])
step.fresh = False
engines = [('gpu', *e.split('=', 1)) for e in args.gpu] + [('cpu', *e.split('=', 1)) for e in args.cpu] + [('threaded', *e.split('=', 1)) for e in args.threaded]
for i in range(args.repeats):
    for c in args.case:
        for kind, name, exe in engines: step(kind, name, os.path.abspath(exe), c, i + 1)
say('ALLDONE')
