#!/usr/bin/env python3
"""Gradcheck: each layer's backward against central differences of its own forward.

  reference/.venv/bin/python reference/gradcheck.py .scratch/gradcheck

`demo/gradcheck.bend` prints, per layer, the largest absolute and relative
difference between the analytic derivative (Layer.bwd) and the numeric one
(central differences of Layer.fwd) for the input and the parameters, as raw
32-bit words. This decodes them and gates on the relative difference.

A wrong sign, a missing term, a wrong accumulation order or a parameter read
from the wrong cell all show up as a relative difference of order 1; a correct
backward differs from central differences only by F32 rounding (~1e-5 here).
"""
import struct
import subprocess
import sys

ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
TOL = 1e-3
LAYERS = ("lin", "ln", "gn", "cv", "mp", "at")


def f32(word):
    return struct.unpack("f", struct.pack("I", word))[0]


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/.scratch/gradcheck"
    out = subprocess.run([binary], capture_output=True, text=True, check=True).stdout
    seen, bad = {}, []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        name, a, r = parts[0], f32(int(parts[1])), f32(int(parts[2]))
        seen[name] = (a, r)
        print(f"{name:<8} max |analytic - numeric| {a:.3e}   max relative {r:.3e}")
    for layer in LAYERS:
        for part in ("dx", "dp"):
            key = f"{layer}.{part}"
            if key not in seen:
                bad.append(f"{key}: missing")
                continue
            a, r = seen[key]
            if not (r < TOL and a < TOL):
                bad.append(f"{key}: relative {r:.3e} or absolute {a:.3e} over {TOL:.0e}")
    if bad:
        print("\n".join(bad))
        raise SystemExit("FAIL")
    print("PASS")


if __name__ == "__main__":
    main()
