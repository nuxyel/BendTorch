#!/usr/bin/env python3
"""Conv2d split-depth and thread matrix, against PyTorch.

  reference/.venv/bin/python reference/bench_conv2d.py .scratch/bench_conv2d

`demo/bench_conv2d.bend` times one fixed forward (4 images of 33x33, 16
channels, 32 outputs, 3x3 kernel, padding 1, stride 2) with a runtime par
depth, ITERS times per call so the millisecond timer is not the noise floor.
This alternates it with `F.conv2d` on the same 33x33 input, one thread pinned
to CPU 3 and 16 threads, median of five on both sides. Each timed call on
both sides materializes its own input and weight tensors.
"""
import os
import shutil
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, ".scratch", "bench_conv2d")
PARS = (0, 2, 4)
THREADS = (1, 16)
REPS = 5
PIN_CPU = "3"
# the demo's fixed shape: hs = h + 2p - k = 32, so the image itself is 33x33
N, C, CO, H, W, K, STRIDE, PAD = 4, 16, 32, 33, 33, 3, 2, 1
ITERS = 8


def parse_ms(out):
    for line in out.splitlines():
        if line.startswith("conv2d ") and " ms=" in line:
            return int(line.split(" ms=")[1].split()[0])
    raise SystemExit(f"no conv2d line in: {out!r}")


def bend_once(binary, par, threads):
    cmd = [binary, str(par), "+RTS", "--threads", str(threads), "-RTS"]
    if threads == 1 and shutil.which("taskset"):
        cmd = ["taskset", "-c", PIN_CPU] + cmd
    return parse_ms(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def torch_once():
    t0 = time.perf_counter()
    for _ in range(ITERS):
        x = torch.ones(N, C, H, W)
        w = torch.ones(CO, C, K, K)
        y = F.conv2d(x, w, stride=STRIDE, padding=PAD)
    y.sum()
    return (time.perf_counter() - t0) * 1e3


def main():
    binary = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else BIN
    if not os.path.exists(binary):
        raise SystemExit(f"missing {binary}; run `bend demo/bench_conv2d.bend -o {binary}`")
    print(f"| threads | par | Bend ms ({ITERS} fwd) | PyTorch ms ({ITERS} fwd) | Bend/PyTorch |")
    print("|---:|---:|---:|---:|---:|")
    for th in THREADS:
        old = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        if th == 1 and old is not None:
            os.sched_setaffinity(0, {int(PIN_CPU)})
        torch.set_num_threads(th)
        for _ in range(2):
            torch_once()
        try:
            for par in PARS:
                bend, ref = [], []
                for _ in range(REPS):
                    bend.append(bend_once(binary, par, th))
                    ref.append(torch_once())
                bm = statistics.median(bend)
                rm = statistics.median(ref)
                print(f"| {th} | {par} | {bm} | {rm:.3f} | {bm / rm if rm else float('inf'):.2f}x |")
        finally:
            if old is not None:
                os.sched_setaffinity(0, old)


if __name__ == "__main__":
    main()
