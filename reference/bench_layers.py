#!/usr/bin/env python3
"""Norm and attention forward matrix, against PyTorch.

  reference/.venv/bin/python reference/bench_layers.py .scratch/bench_layers

`demo/bench_layers.bend` times one fixed forward for LayerNorm, RMSNorm,
GroupNorm, causal attention and full attention. This alternates it with the
same work in PyTorch, one thread pinned to CPU 3 and 16 threads, median of
five on both sides.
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
BIN = os.path.join(ROOT, ".scratch", "bench_layers")
MODES = ("ln", "rms", "gn", "attn", "full")
THREADS = (1, 16)
REPS = 7
PIN_CPU = "3"
ROWS, CH = 4096, 1024
B, T, KV, G, HD = 8, 64, 4, 4, 64
SCALE = 0.125


def parse_ms(out):
    for line in out.splitlines():
        if " ms=" in line:
            return int(line.split(" ms=")[1].split()[0])
    raise SystemExit(f"no timing in: {out!r}")


def bend_once(binary, mode, threads):
    cmd = [binary, mode, "+RTS", "--threads", str(threads), "-RTS"]
    if threads == 1 and shutil.which("taskset"):
        cmd = ["taskset", "-c", PIN_CPU] + cmd
    return parse_ms(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def torch_once(mode, tensors):
    x, xg, w, b, q, k, v = tensors
    t0 = time.perf_counter()
    if mode == "ln":
        y = F.layer_norm(x, (CH,), w, b, 1e-5)
    elif mode == "rms":
        y = F.rms_norm(x, (CH,), w, 1e-5)
    elif mode == "gn":
        y = F.group_norm(xg, 8, w, b, 1e-5)
    else:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(mode == "attn"), scale=SCALE)
    return (time.perf_counter() - t0) * 1e3


def make_tensors():
    x = torch.ones(ROWS, CH)
    # BendTorch's image layout is channels last, (n*hw) rows of c channels, so the
    # fold to (N, C, H*W) is a view plus a transpose; each side is timed on its own
    # layout, laid out once, outside the loop.
    xg = x.view(8, 512, CH).transpose(1, 2).contiguous()
    w = torch.ones(CH)
    b = torch.zeros(CH)
    q = torch.ones(B, T, KV * G, HD)
    k = torch.ones(B, T, KV, HD).repeat_interleave(G, dim=2)
    v = torch.ones(B, T, KV, HD).repeat_interleave(G, dim=2)
    return x, xg, w, b, q, k, v


def main():
    binary = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else BIN
    if not os.path.exists(binary):
        raise SystemExit(f"missing {binary}; run `bend demo/bench_layers.bend -o {binary}`")
    print("| mode | threads | Bend ms | PyTorch ms | Bend/PyTorch |")
    print("|---|---:|---:|---:|---:|")
    tensors = make_tensors()
    for th in THREADS:
        old = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        if th == 1 and old is not None:
            os.sched_setaffinity(0, {int(PIN_CPU)})
        torch.set_num_threads(th)
        for _ in range(2):
            torch_once("ln", tensors)
        try:
            for mode in MODES:
                bend, ref = [], []
                bend_once(binary, mode, th)
                torch_once(mode, tensors)
                for _ in range(REPS):
                    bend.append(bend_once(binary, mode, th))
                    ref.append(torch_once(mode, tensors))
                bm = statistics.median(bend)
                rm = statistics.median(ref)
                print(f"| {mode} | {th} | {bm} | {rm:.3f} | {bm / rm if rm else float('inf'):.2f}x |")
        finally:
            if old is not None:
                os.sched_setaffinity(0, old)


if __name__ == "__main__":
    main()
