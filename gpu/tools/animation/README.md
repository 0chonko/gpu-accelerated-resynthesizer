# CPU vs GPU video

1. CPU recording: copy `../lib` and `reference/resynth-config.h` into a folder, run `trace_cpu.py FOLDER/lib`, build
   `reference/cpu_ref.c` against it (like `make cpu`), run with `TRACE_OUT=page.bin`. Takes a while for a large image.
2. GPU recording: run `build/resynth-gpu` with `ENGINE_TIMELINE=gpu.txt`.
3. `render.py CASE page.bin gpu.txt CPU_SECONDS out.mp4`

Add `--cpu-benchmark SECONDS` if the CPU was busy while recording; the video says so.
