# CUDA engine

Same output as the CPU engine, byte for byte.

```
meson setup build -Dsynth-cuda=true      # nvcc on PATH, or set CUDACXX
ninja -C build
```

`-Dsynth-cuda-arch=sm_89` for other GPUs, default is `sm_86`.

It runs when the image is RGB without alpha, no guide map, no tiling, and there are at least 5000 pixels to fill.
Otherwise, or if anything goes wrong on the GPU, the CPU engine runs as usual.

`RESYNTH_CUDA=0` turns it off, `RESYNTH_CUDA=force` skips the size limit, `RESYNTH_CUDA_LOG=1` prints which engine ran.

Not tried inside GIMP yet. How it works: [DESIGN.md](DESIGN.md). Command line tool and tests: [`../../gpu`](../../gpu).
