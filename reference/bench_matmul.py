#!/usr/bin/env python3
"""Matmul size/split-depth matrix, against NumPy's BLAS.

  reference/.venv/bin/python reference/bench_matmul.py .scratch/bench_matmul

`demo/bench_matmul.bend` times one A·Bᵀ of side n with `par` split depth and
prints `matmul n=<n> par=<p> ms=<ms> cells=<n^2>`. This runs it over the sizes
and depths, takes the median of five, and prints GFLOP/s and the NumPy ratio.
Run it with the binary, or with no argument to look for `.scratch/bench_matmul`.
"""
import os
import statistics
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, ".scratch", "bench_matmul")
SIZES = (256, 512, 1024, 2048)
PARS = (0, 1, 2, 3, 4)
REPS = 5


def parse_ms(out):
    for line in out.splitlines():
        if line.startswith("matmul ") and " ms=" in line:
            return int(line.split(" ms=")[1].split()[0])
    raise SystemExit(f"no matmul line in: {out!r}")


def bend(binary, n, par):
    times = []
    for _ in range(REPS):
        out = subprocess.run([binary, str(n), str(par)], check=True,
                             capture_output=True, text=True).stdout
        times.append(parse_ms(out))
    return statistics.median(times)


def torch_ms(n):
    # A @ B^T, the same product as Mat.matmul_nt
    a = torch.ones(n, n)
    b = torch.ones(n, n)
    for _ in range(2):
        _time(a, b)
    return min(_time(a, b) for _ in range(REPS))


def _time(a, b):
    import time
    t0 = time.perf_counter()
    c = a @ b.T
    c.sum()
    return (time.perf_counter() - t0) * 1e3


def gflops(n, ms):
    return 2.0 * n ** 3 / (ms * 1e-3) / 1e9 if ms else float("inf")


def main():
    binary = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else BIN
    if not os.path.exists(binary):
        raise SystemExit(f"missing {binary}; run `bend demo/bench_matmul.bend -o {binary}`")
    print("| n | par | Bend ms | Bend GFLOP/s | PyTorch ms | PyTorch/Bend |")
    print("|---:|---:|---:|---:|---:|---:|")
    for n in SIZES:
        ref = torch_ms(n)
        for par in PARS:
            ms = bend(binary, n, par)
            print(f"| {n} | {par} | {ms} | {gflops(n, ms):.1f} | {ref:.3f} | {ref / ms if ms else float('inf'):.2f}x |")


if __name__ == "__main__":
    main()
