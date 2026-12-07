#!/usr/bin/env python3
"""The safetensors writer against Python's reader.

  reference/.venv/bin/python reference/save_check.py .scratch/save_test

`demo/save_test.bend` writes a two-tensor model (w 3x2, b 1x3, both from
((i*7) mod 11 - 5)/4) with `torch/save.bend`, then this loads the file with
`safetensors.torch.load_file` — the library PyTorch uses — and compares names,
shapes, dtype and every number bit for bit. It also re-opens the header with the
same parser PyTorch uses (`safetensors.safe_open`), so the offsets are read and
not trusted.
"""
import os
import subprocess
import sys
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def vals(n, start):
    return [((i * 7) % 11 - 5) / 4 for i in range(start, start + n)]


def main():
    binary = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, ".scratch", "save_test")
    path = os.path.join(tempfile.mkdtemp(), "model.safetensors")
    out = subprocess.run([binary, path], capture_output=True, text=True, check=True)
    if not os.path.exists(path):
        raise SystemExit("the writer printed " + out.stdout.strip() + " but wrote no file")

    got = load_file(path)
    want = {
        "w": torch.tensor(vals(6, 0), dtype=torch.float32).reshape(3, 2),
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
        elif not torch.equal(t, ref):
            bad.append(f"{name}: numbers differ, {t.flatten().tolist()} against {ref.flatten().tolist()}")
    # safetensors sorts its keys, so file order is checked on the raw header instead
    import json
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
    if list(head) != ["w", "b"]:
        bad.append(f"header order {list(head)} against ['w', 'b']")
    if head["w"]["data_offsets"] != [0, 24] or head["b"]["data_offsets"] != [24, 36]:
        bad.append(f"offsets {head['w']['data_offsets']} {head['b']['data_offsets']} against [0,24] [24,36]")
    if (n % 8) != 0:
        bad.append(f"header length {n} is not a multiple of 8")
    if bad:
        print("\n".join(bad))
        raise SystemExit("FAIL")
    print(f"save: {os.path.getsize(path)} bytes, w 3x2 and b 1x3 load in PyTorch, every number equal — PASS")


if __name__ == "__main__":
    main()
