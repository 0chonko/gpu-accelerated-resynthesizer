# GPU-accelerated Resynthesizer

[Resynthesizer](https://github.com/bootchk/resynthesizer)'s texture synthesis (heal, fill, extend a border) as a CUDA algorithm that
writes **the same bytes** as the single-threaded CPU engine.

![CPU and GPU filling the border of the same page side by side](gpu/docs/cpu-vs-gpu.gif)

*Filling 6.18 million pixels of a 3022 × 4185 page. Both sides are recorded runs, in real time until the GPU is done, then with the CPU
sped up. The CPU was recorded on a busy machine, so its clock is scaled to its benchmark time. This GPU run took 5.3 s, a little over
the 5.2 s median below.*

## Timings

RTX 3060 Ti against a Core i7-11700, 16-pixel patches, up to 500 random tries per pixel unless noted.

| Job | Pixels filled | GPU | CPU, 1 core | CPU, 12 threads |
|---|---:|---:|---:|---:|
| Small heal | 25,600 | **0.22 s** | 1.3 s | 0.75 s |
| Brick border | 114,852 | **0.31 s** | 12.9 s | 5.2 s |
| Medium border | 546,000 | **0.64 s** | 65 s | 24 s |
| Heal 220 stains | 693,340 | **1.6 s** | 265 s | 54 s |
| 200 px border | 2,960,000 | **3.6 s** | 823 s | 170 s |
| Full page | 6,177,950 | **5.2 s** | 1,145 s | 262 s |
| Full page, 24 tries | 6,177,950 | **2.0 s** | 65 s | 50 s |

- Seven of the ten timed jobs; the chart below has all ten.
- GPU times are medians of 5 runs and include CUDA start-up, transfers and preparation. File reading and writing are excluded.
- CPU times are the faster of the gcc and clang builds (`-O3 -march=native`). Several long single-core jobs ran once per compiler.
- The 12-thread build is Resynthesizer's `synth-threaded` option as shipped. Its output varies between runs.
- Measured with the standalone engine, before it moved into `lib/cuda`. Raw data: [`gpu/bench/data`](gpu/bench/data).
- One GPU, one CPU, and the large jobs all come from one book scan. Expect other speedups elsewhere.

![GPU speedup over one CPU core and over 12 CPU threads for ten jobs](gpu/docs/speedup.png)

## How it works

The CPU engine fills one pixel at a time: each reads neighbours filled before it, and all share one random stream. The GPU version
**guesses, checks and commits**:

1. Compute a window of upcoming pixels at once, guessing where each starts in the random stream.
2. Check, in order, that each read the same neighbours and random numbers the CPU would have.
3. Keep everything before the first miss, and compute the rest again in the next round.

A wrong guess costs time, never correctness. The CPU's random numbers are reproduced on the GPU by jumping ahead in GLib's Mersenne Twister.

![Three rounds of a sliding window: checked pixels are kept, failed ones are computed again](gpu/docs/rounds.png)

Full description: [`lib/cuda/DESIGN.md`](lib/cuda/DESIGN.md). The story behind it, with figures:
[19 Minutes to 5 Seconds](https://blog.0chonko.dev/blog/exact-gpu-resynthesizer/).

## Quick start

Needs an NVIDIA GPU (Ampere or newer; tested on an RTX 3060 Ti only), CUDA (tested with 13.2), GLib 2 and gcc.

**Command line:**

```
cd gpu
make
build/resynth-gpu WIDTH HEIGHT rgb.raw target.raw corpus.raw out.rgb 16 500
```

Images are raw 8-bit RGB. Masks are one byte per pixel: 255 in `target.raw` means fill, 255 in `corpus.raw` means copy from.

**In the engine library (GIMP 3), with CPU fallback:**

```
meson setup build -Dsynth-cuda=true
ninja -C build
```

Add `-Dsynth-cuda-arch=sm_89` (or `make ARCH=sm_89`) for another GPU generation. `RESYNTH_CUDA=0` turns the GPU off and
`RESYNTH_CUDA_LOG=1` prints which engine ran.

## Limits

- The GPU runs for RGB images without alpha, with no guide map and no tiling, and at least 5,000 pixels to fill. Anything else, or a GPU
  error, uses the CPU engine.
- The GIMP plug-in builds with it, but it has **not been tried inside GIMP**. GIMP layers with an alpha channel use the CPU.
- The output is the CPU engine's output, so the fill quality is too: faster, not better.

## Where things are

| Path | Contents |
|---|---|
| [`lib/cuda/`](lib/cuda/) | the GPU engine |
| [`gpu/`](gpu/) | command-line tool, exactness tests, benchmark |
| [`docs/RESYNTHESIZER.md`](docs/RESYNTHESIZER.md) | notes on the Resynthesizer GIMP plug-ins themselves |

## Credits

Resynthesizer is by Paul Harrison, Lloyd Konneker and [contributors](AUTHORS). This fork adds the GPU engine. Licence: GPL,
see [COPYING](COPYING).
