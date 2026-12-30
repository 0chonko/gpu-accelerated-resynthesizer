#!/usr/bin/env python3
"""Adds a recording to a COPY of the original engine (lib/synthesize.h in the given folder): every finished pixel, and the time every 4096 pixels.
usage: trace_cpu.py STAGED_LIB_DIR.  The build then writes $TRACE_OUT (x, y as uint16, r, g, b, 0) and $TRACE_OUT.times (doubles)."""
import sys
p = sys.argv[1] + '/synthesize.h'; s = open(p).read()
def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
sub('static inline void\nsetColor(', '''#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static void trace_pixel(Map *map, Coordinates p) {
  static FILE *f, *t; static unsigned long n; struct timespec c;
  if (!f) { char name[4096]; const char *o = getenv("TRACE_OUT"); snprintf(name, sizeof name, "%s.times", o); f = fopen(o, "wb"); t = fopen(name, "wb"); if (!f || !t) abort(); }
  const Pixelel *q = pixmap_index(map, p); unsigned short xy[2] = {(unsigned short)p.x, (unsigned short)p.y}; unsigned char c4[4] = {q[1], q[2], q[3], 0};
  fwrite(xy, 4, 1, f); fwrite(c4, 4, 1, f);
  if (++n % 4096 == 0) { clock_gettime(CLOCK_MONOTONIC, &c); double d = c.tv_sec + 1e-9 * c.tv_nsec; fwrite(&d, 8, 1, t); }
}
static inline void
setColor(''')
sub('    setHasValue(&position, TRUE, hasValueMap);\n', '    setHasValue(&position, TRUE, hasValueMap);\n    trace_pixel(targetMap, position);\n')
open(p, 'w').write(s)
