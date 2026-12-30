# Resynthesizer on the GPU

Command line tool and tests for the CUDA engine in `../lib/cuda`. To use it from GIMP see the README there.

On images around 3000x4000 I get 33 to 228 times the speed of one CPU core, and 22 to 50 times the 12-thread build
(RTX 3060 Ti, i7-11700).

## Build and run

Needs CUDA (I use 13.2), an Ampere or newer GPU, GLib 2, gcc.

```
make        # build/resynth-gpu
make cpu    # build/resynth-cpu, the original engine, same arguments
build/resynth-gpu WIDTH HEIGHT rgb.raw target.raw corpus.raw out.rgb 16 500
```

Images are raw 8-bit RGB. Masks are one byte per pixel: 255 in `target.raw` means fill, 255 in `corpus.raw` means copy from.
The last two numbers are patch size (1 to 64) and probes. Exit code 5: the self-check failed, nothing was written.
Other GPU generation: `make ARCH=sm_89`. Everything else: `make help`.

## Tests

```
tests/gen_cases.py
make cpu && tests/make_refs.py build/resynth-cpu
make test        # GPU against CPU
make test-emu    # no GPU needed
tests/library.py REF   # the library built with synth-cuda; REF is reference/cpu_ref.c linked to it
```

GPU tests go through `tools/gpurun`: one run at a time, 60 s limit, stays off a busy GPU.

## Where things are

`src/` has the tool (`main.cu`, `prep.c`); the engine is in `../lib/cuda`, see [DESIGN.md](../lib/cuda/DESIGN.md) for how it works.
Earlier versions are in the git history (v1 to v7).
