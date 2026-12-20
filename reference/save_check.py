#!/usr/bin/env python3
"""The safetensors writer against Python's reader.

  reference/.venv/bin/python reference/save_check.py .scratch/save_test

`demo/save_test.bend` writes w, b and a 100,000-cell ramp with
`torch/save.bend`, then this loads the file with
`safetensors.torch.load_file` and compares names, shapes, dtype, and every
number bit for bit. The raw JSON header gives the stored order and offsets.
"""
import json
import os
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def vals(n, start):
    return [((i * 7) % 11 - 5) / 4 for i in range(start, start + n)]


def main():
    binary = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, ".scratch", "save_test")
    with tempfile.TemporaryDirectory() as tmp:
        check(binary, os.path.join(tmp, "model.safetensors"))


def check(binary, path):
    subprocess.run([binary, path], check=True, timeout=60)
    got = load_file(path)
    want = {
        "w": torch.tensor(vals(6, 0), dtype=torch.float32).reshape(3, 2),
        "ramp": (torch.arange(100_000) % 256).to(torch.float32),
        "b": torch.tensor(vals(3, 7), dtype=torch.float32).reshape(1, 3),
    }
    bad = []
    if sorted(got) != sorted(want):
        bad.append(f"tensors {sorted(got)} against {sorted(want)}")
    for name, ref in want.items():
        if name not in got:
            continue
        t = got[name]
        if tuple(t.shape) != tuple(ref.shape):
            bad.append(f"{name}: shape {tuple(t.shape)} against {tuple(ref.shape)}")
        elif t.dtype != ref.dtype:
            bad.append(f"{name}: dtype {t.dtype} against {ref.dtype}")
        elif not torch.equal(t.view(torch.int32), ref.view(torch.int32)):
            bad.append(f"{name}: F32 words differ")
    # safetensors sorts its keys, so file order is checked on the raw header instead
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
    if list(head) != list(want):
        bad.append(f"header order {list(head)} against {list(want)}")
    offset = 0
    for name, ref in want.items():
        end = offset + ref.nbytes
        if head.get(name, {}).get("data_offsets") != [offset, end]:
            bad.append(f"{name}: expected data offsets {[offset, end]}")
        offset = end
    if (n % 8) != 0:
        bad.append(f"header length {n} is not a multiple of 8")
    if bad:
        print("\n".join(bad))
        raise SystemExit("FAIL")
    print(f"save: {os.path.getsize(path)} bytes, all F32 words match — PASS")


if __name__ == "__main__":
    main()
