#!/usr/bin/env bash
# Fault injection. 1: a build that guesses wrong on purpose must still be exact. 2: a build with the unordered control upload must
# either be exact or stop with the self-check (exit 5), never write a wrong image.
set -e; cd "$(dirname "$0")/.."
for f in TEST_BAD_GUESS TEST_UNORDERED_UPLOAD; do rm -f build/main_cuda.o; make -s build/resynth-gpu EXTRA=-D$f; mv build/resynth-gpu build/resynth-gpu-$f; done
rm -f build/main_cuda.o
tests/check.py build/resynth-gpu-TEST_BAD_GUESS --gpu --cases heal_brick brick_uncrop blobs_k40 blocks2
out=$(ENGINE_CHUNK=1 tests/check.py build/resynth-gpu-TEST_UNORDERED_UPLOAD --gpu --cases heal_brick brick_uncrop --repeats 5 || true); echo "$out"
if echo "$out" | grep -q DIFFERENT; then echo "a wrong image was written"; exit 1; fi
if echo "$out" | grep FAILED | grep -qv 'exit 5'; then echo "unexpected failure"; exit 1; fi
