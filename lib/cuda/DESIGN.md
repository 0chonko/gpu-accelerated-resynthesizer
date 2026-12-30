# How it works

The goal is the exact output of the single-threaded engine in `lib/`.

## What the CPU does

For each target pixel, in a fixed order, up to six passes:

1. take the nearest pixels that already have a value (the patch)
2. try where those neighbours came from, shifted
3. no perfect match: try up to 500 random corpus points
4. keep the best score, first one wins a tie

To match it we also need:

- GLib's sort of the offsets (ties end up in descending raster order)
- GLib's random stream, including rejected values; the target order draws from it first
- the table of recently tried points, which carries over between passes
- the early stop when a pass improves less than 10%

So a pixel depends on earlier ones through their values, their table entries and how many random numbers they used.

## Guess, check, commit

Take a window of upcoming targets (64 to 8192). Compute them all from what is known now. Then commit, in order, up to the first
one whose inputs turned out wrong. A bad guess costs a round, never correctness. `make test-faults` in `gpu/` guesses wrong on purpose.

| Phase | File | |
|---|---|---|
| A, B | `window.h` | guess random numbers per target, prefix sum |
| C, D | `commit.h` | check, commit the valid front |
| E | `commit.h` | pick what to compute next |
| F | `candidates.h` | score neighbour candidates |
| G | `probes.h` | set up random probes |
| H | `probe_kernels.cuh` | score them |
| I, Z | `finish.h` | store, advance |

## What makes it fast

- a round is one CUDA graph, up to 32 launched without waiting
- a target draws 0 or 500 numbers, so only that has to be guessed
- probes in a block share the best key (score, probe number) and stop early
- the corpus is stored in 4x2 tiles, one memory sector each
- the random stream is generated in parallel with jump-ahead
- neighbour lists are built on the GPU

## Careful when changing

Order every upload. Kernels run on non-blocking streams. I once uploaded the control block on the default stream: sometimes a kernel
saw the old one, used a stale stream position to compute and to check, and wrote a wrong image with the check passing.

Keep the check in `ph_Z`: stream position must equal the draws committed so far.

## Limits

RGB without alpha, no guide maps, no seamless tiling. Anything else runs on the CPU. The command line tool only does the uncrop order.

The command line tool has debug switches, `ENGINE_*` variables, see `host/options.h`.
