#!/usr/bin/env python3
"""usage: embed.py IN.bin OUT.h -> the bytes of IN as the array mtjump_table."""
import sys
data = open(sys.argv[1], 'rb').read()
with open(sys.argv[2], 'w') as out:
    out.write('static const unsigned char mtjump_table[] = {\n')
    out.writelines(','.join(map(str, data[i:i + 32])) + ',\n' for i in range(0, len(data), 32))
    out.write('};\n')
