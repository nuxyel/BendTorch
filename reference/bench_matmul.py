#!/usr/bin/env python3
"""Matmul size, split-depth and thread matrix, against PyTorch.

  reference/.venv/bin/python reference/bench_matmul.py .scratch/bench_matmul

`demo/bench_matmul.bend` times one A·Bᵀ of side n with `par` split depth and
prints `matmul n=<n> par=<p> ms=<ms> cells=<n^2>`. This runs it and the same
product in PyTorch, alternated in rounds, with one thread pinned to CPU 3 and
with 16 threads. Both sides report the median of five.

Run it with the binary, or with no argument to look for `.scratch/bench_matmul`.
"""
import os
import shutil
import statistics
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, ".scratch", "bench_matmul")
SIZES = (1024, 2048)
PARS = (0, 2, 4)
THREADS = (1, 16)
REPS = 5
PIN_CPU = "3"


def parse_ms(out):
    for line in out.splitlines():
        if line.startswith("matmul ") and " ms=" in line:
            return int(line.split(" ms=")[1].split()[0])
    raise SystemExit(f"no matmul line in: {out!r}")


def bend_once(binary, n, par, threads):
    cmd = [binary, str(n), str(par), "+RTS", "--threads", str(threads), "-RTS"]
    if threads == 1 and shutil.which("taskset"):
        cmd = ["taskset", "-c", PIN_CPU] + cmd
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return parse_ms(out)


def torch_once(a, b):
    t0 = time.perf_counter()
    c = a @ b.T
    c.sum()
    return (time.perf_counter() - t0) * 1e3


def torch_group(n, threads):
    old = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    if threads == 1 and old is not None:
        os.sched_setaffinity(0, {int(PIN_CPU)})
    torch.set_num_threads(threads)
    a = torch.ones(n, n)
    b = torch.ones(n, n)
    for _ in range(2):
        torch_once(a, b)
    return a, b, old


def main():
    binary = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else BIN
    if not os.path.exists(binary):
        raise SystemExit(f"missing {binary}; run `bend demo/bench_matmul.bend -o {binary}`")
    print("| n | threads | par | Bend ms | Bend GFLOP/s | PyTorch ms | PyTorch/Bend |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for n in SIZES:
        for th in THREADS:
            a, b, old = torch_group(n, th)
            try:
                for par in PARS:
                    bend, ref = [], []
                    for _ in range(REPS):
                        bend.append(bend_once(binary, n, par, th))
                        ref.append(torch_once(a, b))
                    bm = statistics.median(bend)
                    rm = statistics.median(ref)
                    gf = 2.0 * n ** 3 / (bm * 1e-3) / 1e9 if bm else float("inf")
                    print(f"| {n} | {th} | {par} | {bm} | {gf:.1f} | {rm:.3f} | {rm / bm if bm else float('inf'):.2f}x |")
            finally:
                if old is not None:
                    os.sched_setaffinity(0, old)


if __name__ == "__main__":
    main()
