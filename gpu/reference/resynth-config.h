/* Hand-made equivalent of meson's generated config for the CPU single-thread build:
   synth-threaded=false, synth-use-glib=true, synth-use-glib-threads=true,
   synth-cuda=false, debug/animate/deep-progress=false. */
#undef SYNTH_THREADED
#define SYNTH_USE_GLIB 1
#define SYNTH_USE_GLIB_THREADS 1
#undef SYNTH_CUDA
#undef SYNTH_DEBUG
#undef SYNTH_ANIMATE
#undef SYNTH_DEEP_PROGRESS
