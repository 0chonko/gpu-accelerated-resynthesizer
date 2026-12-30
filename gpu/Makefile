# Exact GPU Resynthesizer.  make help
NVCC   ?= /usr/local/cuda/bin/nvcc
ARCH   ?= sm_86
CC     ?= gcc
CLANG  ?= clang
B      := build
GLIB_C := $(shell pkg-config --cflags glib-2.0)
GLIB_L := $(shell pkg-config --libs glib-2.0)
LIBS   := $(GLIB_L) -lgomp -lpthread -lm

# The original engine's sources, unchanged. engine.c includes ../resynth-config.h, so they are compiled from a copy next to that file.
STAGE  := $(B)/stage
LIBSRC := engineParams imageFormat progress targetPixels map targetPointsOrder coordinates bounds
LIBOBJ := $(LIBSRC:%=$(B)/lib/%.o)
CFLAGS_LIB := -O3 -march=native -DG_LOG_DOMAIN='"r"' -I$(STAGE) -I$(STAGE)/lib $(GLIB_C) -w
L       := ../lib/cuda
HEADERS := $(wildcard $(L)/*.h $(L)/*/*.h $(L)/*/*.cuh)
INC     := -I$(L) -I$(L)/host
NVFLAGS = -O3 -std=c++17 -arch=$(ARCH) $(INC) -Xcompiler -mavx2 $(EXTRA)
JUMP   := data/mtjump_L131072_S128.bin

.PHONY: all help emu cpu cpu-threaded test test-emu test-pauses test-patch-sizes test-faults test-rng clean
all: $(B)/resynth-gpu            ## the GPU engine (default)
emu: $(B)/resynth-emu            ## the same algorithm on the CPU, for tests without a GPU
cpu: $(B)/resynth-cpu            ## the original single-threaded engine (reference)
cpu-threaded: $(B)/resynth-cpu-threaded  ## the original engine with synth-threaded, 12 threads: for timing only, its output varies

$(STAGE)/.done: $(wildcard ../lib/*.c ../lib/*.h) reference/resynth-config.h
	rm -rf $(STAGE) && mkdir -p $(STAGE) $(B)/lib && cp -rL ../lib $(STAGE)/lib && mkdir $(STAGE)/enginePlugin && cp ../enginePlugin/debug.h $(STAGE)/enginePlugin/ && cp reference/resynth-config.h $(STAGE)/ && touch $@
$(B)/lib/%.o: $(STAGE)/.done
	$(CC) $(CFLAGS_LIB) -c $(STAGE)/lib/$*.c -o $@
$(B)/prep.o: src/prep.c $(L)/host/prep.h $(STAGE)/.done
	$(CC) $(CFLAGS_LIB) $(INC) -fopenmp -c $< -o $@
$(B)/main_cuda.o: src/main.cu $(HEADERS)
	@mkdir -p $(B)
	$(NVCC) $(NVFLAGS) -DUSE_CUDA -DJUMP_TABLE_PATH=\"$(abspath $(JUMP))\" -c $< -o $@
$(B)/main_emu.o: src/main.cu $(HEADERS)
	@mkdir -p $(B)
	$(CXX) -O3 -march=native -DEMU $(INC) $(EXTRA) -x c++ -c $< -o $@
$(B)/resynth-gpu: $(B)/main_cuda.o $(B)/prep.o $(LIBOBJ)
	$(NVCC) -arch=$(ARCH) $^ -o $@ $(LIBS)
$(B)/resynth-emu: $(B)/main_emu.o $(B)/prep.o $(LIBOBJ)
	$(CXX) $^ -o $@ $(LIBS)
$(B)/resynth-cpu-threaded $(B)/resynth-cpu-threaded-clang: CFLAGS_LIB += -DREF_THREADED
$(B)/resynth-cpu $(B)/resynth-cpu-clang $(B)/resynth-cpu-threaded $(B)/resynth-cpu-threaded-clang: reference/cpu_ref.c $(STAGE)/.done
	$(if $(findstring clang,$@),$(CLANG),$(CC)) $(CFLAGS_LIB) $< $(STAGE)/lib/engine.c $(LIBSRC:%=$(STAGE)/lib/%.c) -o $@ $(GLIB_L) -lm

test: $(B)/resynth-gpu           ## all cases on the GPU against the CPU references
	tests/check.py $< --gpu
test-emu: $(B)/resynth-emu       ## the small cases with the CPU emulation, every commit rechecked
	ENGINE_VERIFY=1 tests/check.py $< --max-targets 30000
test-pauses: $(B)/resynth-gpu    ## smallest random-number ring: many pauses and restarts
	ENGINE_CHUNK=1 tests/check.py $< --gpu --cases heal_brick brick_uncrop medium_uncrop --repeats 5
test-patch-sizes: $(B)/resynth-gpu $(B)/resynth-cpu   ## patch sizes other than 16
	tests/check.py $< --gpu --cases heal_grass heal_donkey tiny_canvas_4x4 blobs_k40 --patch 2 5 9 31 48 64 --reference $(B)/resynth-cpu
test-faults:                     ## deliberately broken builds: bad guesses stay exact, an unordered upload never yields a wrong image
	tests/faults.sh
test-rng: $(B)/rng_glib_test $(B)/rng_sparse_test     ## random numbers against GLib, and the two GPU methods against each other
	$(B)/rng_glib_test 5000000
	tools/gpurun $(B)/rng_sparse_test $(JUMP) 6469120 1000000000
$(B)/rng_glib_test: tests/rng_glib_test.cpp $(L)/rng/mtstream.h
	@mkdir -p $(B)
	$(CXX) -O2 -march=native -std=c++17 $(GLIB_C) $< -o $@ $(GLIB_L)
$(B)/rng_sparse_test: tests/rng_sparse_test.cu $(wildcard $(L)/rng/*)
	@mkdir -p $(B)
	$(NVCC) $(NVFLAGS) -DUSE_CUDA $< -o $@
$(B)/mtjump_gen: $(L)/rng/mtjump_gen.cpp $(L)/rng/mtstream.h
	@mkdir -p $(B)
	$(CXX) -O3 -march=native -std=c++17 $< -o $@
clean:                           ## remove build/
	rm -rf $(B)
help:                            ## this list
	@grep -hE '^[a-zA-Z-]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 20

.PHONY: complexity
complexity:                      ## fail if a function got more complex than tools/complexity-baseline.json allows
	tools/complexity.py tools/complexity-baseline.json src ../lib/cuda
