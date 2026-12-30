#pragma once
/* One source, two builds: CUDA (nvcc), and a CPU emulation (g++ -DEMU) that runs the same phase functions in loops over lanes. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#ifdef USE_CUDA
#include <cuda_runtime.h>
#define HD __host__ __device__
#include <stdexcept>
/* throws: the library falls back to the CPU engine, the command line tool exits */
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(cudaGetErrorString(e_)) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)
#ifdef __CUDA_ARCH__
#define BSYNC() __syncthreads()
#else
#define BSYNC()
#endif
#define SYNCW() __syncwarp()
#else
#define HD
#define BSYNC()
#define SYNCW()
#endif

#define BS 128                             /* threads per block of the round kernels */
#define INF32 0xFFFFFFFFu
#define OUT_OF_CORPUS_COST (65535u * 3u)   /* MAX_WEIGHT for each of three channels */
