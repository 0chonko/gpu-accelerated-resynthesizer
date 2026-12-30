/* Hand-made equivalent of meson's generated config for the CPU build:
   synth-threaded=false (true with -DREF_THREADED, for timing only), synth-use-glib=true, synth-use-glib-threads=true,
   synth-cuda=false, debug/animate/deep-progress=false. */
#ifdef REF_THREADED
#define SYNTH_THREADED 1
#else
#undef SYNTH_THREADED
#endif
#define SYNTH_USE_GLIB 1
#define SYNTH_USE_GLIB_THREADS 1
#undef SYNTH_CUDA
#undef SYNTH_DEBUG
#undef SYNTH_ANIMATE
#undef SYNTH_DEEP_PROGRESS
