"""Where the test cases and CPU references live, and how an engine is called on one."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = os.path.join(ROOT, 'tests', 'data', 'cases'); REFS = os.path.join(ROOT, 'tests', 'data', 'refs')

def names(): return sorted(d for d in os.listdir(CASES) if os.path.exists(f'{CASES}/{d}/dims')) if os.path.isdir(CASES) else []
def info(name):
    f = f'{CASES}/{name}/info.json'; return json.load(open(f)) if os.path.exists(f) else {}
def dims(name): return tuple(map(int, open(f'{CASES}/{name}/dims').read().split()))
def command(engine, name, out, patch=None):
    """the command line shared by the GPU engine, its CPU emulation and the CPU reference"""
    d = f'{CASES}/{name}'; i = info(name); w, h = dims(name)
    return [engine, str(w), str(h), f'{d}/rgb.raw', f'{d}/target.raw', f'{d}/corpus.raw', out, str(patch or i.get('patch', 16)), str(i.get('probes', 500))]
def on_gpu(cmd): return [os.path.join(ROOT, 'tools', 'gpurun')] + cmd
