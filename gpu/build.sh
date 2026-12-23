#!/usr/bin/env bash
# usage: [EXTRA='-DPROBE_REFILL=0 -DPROBE_ORDER=0'] [SUF=_k1] build.sh [emu|cuda|all]   -> build/engine_emu$SUF, engine_cuda$SUF
set -e
cd "$(dirname "$0")"; ROOT=$(cd .. && pwd); mode=${1:-all}
mkdir -p build; stage=build/stage
if [ ! -d $stage/lib ] || [ "$ROOT/lib/engine.c" -nt $stage/lib/engine.c ]; then rm -rf $stage; mkdir -p $stage; cp -r "$ROOT/lib" $stage/lib; cp "$ROOT/gpu/reference/resynth-config.h" $stage/; fi
GL=$(pkg-config --cflags glib-2.0); GLL="$(pkg-config --libs glib-2.0) -lgomp -lpthread"
LIBC="$stage/lib/engineParams.c $stage/lib/imageFormat.c $stage/lib/progress.c $stage/lib/targetPixels.c $stage/lib/map.c $stage/lib/targetPointsOrder.c $stage/lib/coordinates.c $stage/lib/bounds.c"
gcc -O3 -fopenmp -march=native -DG_LOG_DOMAIN='"r"' -I$stage -I$stage/lib $GL -w -c src/prep.c $LIBC
mv -f *.o build/
OBJS="build/prep.o build/engineParams.o build/imageFormat.o build/progress.o build/targetPixels.o build/map.o build/targetPointsOrder.o build/coordinates.o build/bounds.o"
if [ $mode = emu ] || [ $mode = all ]; then
  g++ -O3 -march=native -x c++ -DEMU ${EXTRA:-} -c src/engine.cu -o build/engine_emu${SUF:-}.o
  g++ build/engine_emu${SUF:-}.o $OBJS -o build/engine_emu${SUF:-} $GLL -lm
fi
if [ $mode = cuda ] || [ $mode = all ]; then
  /usr/local/cuda/bin/nvcc -O3 -arch=sm_86 -DUSE_CUDA -DJUMP_TABLE_PATH=\"$PWD/data/mtjump_L131072_S128.bin\" -std=c++17 -Xcompiler -mavx2 ${EXTRA:-} -x cu -c src/engine.cu -o build/engine_cuda${SUF:-}.o
  /usr/local/cuda/bin/nvcc -arch=sm_86 build/engine_cuda${SUF:-}.o $OBJS -o build/engine_cuda${SUF:-} $GLL -lm
fi
