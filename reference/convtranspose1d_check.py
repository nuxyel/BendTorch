"""ConvTranspose1d's forward, backward into a nonzero gradient, and SGD against PyTorch."""
import sys

import torch
import torch.nn.functional as F

from oracle import close, run

# name, batch, input time, groups, channels per group (in, out), K, padding, stride, dilation, output_padding, bias
CASES = (
    ("overlap", 2, 4, 1, 2, 3, 3, 0, 1, 1, 0, True),
    ("grouped", 2, 3, 2, 2, 3, 4, 2, 2, 1, 1, False),
    ("depthwise", 1, 4, 3, 1, 1, 3, 1, 2, 1, 1, True),
    ("dilated", 1, 3, 1, 2, 1, 3, 1, 1, 3, 2, False),  # output_padding >= stride but < dilation
    ("single", 1, 1, 1, 1, 2, 3, 1, 1, 1, 0, True),  # a single output cell, only the center tap contributes
)


def vals(size, start):
    return ((torch.arange(start, start + size) * 7 % 31 - 15).float() / 8)


def main():
    torch.set_num_threads(1)
    got = run(*sys.argv[1:])
    failures = []
    for name, n, t, g, cig, cog, k, p, s, d, op, bias in CASES:
        ci, co = g * cig, g * cog
        nw = ci * cog * k
        x = vals(n * t * ci, 0).reshape(n, t, ci).requires_grad_()
        w = vals(nw, 5).reshape(ci, cog, k).requires_grad_()
        b = vals(co, 5 + nw).requires_grad_() if bias else None
        y = F.conv_transpose1d(x.transpose(1, 2), w, b, stride=s, padding=p,
                               output_padding=op, groups=g, dilation=d).transpose(1, 2)
        dy = vals(y.numel(), 9).reshape_as(y)
        # Preload PyTorch's gradients too, not just the expected answer after backward.
        w.grad = vals(nw, 17).reshape_as(w)
        if bias:
            b.grad = vals(co, 17 + nw)
        y.backward(dy)
        params = [w, b] if bias else [w]
        step = torch.optim.SGD(params, lr=0.125)
        step.step()
        grad, updated = got[name + ".grad"], got[name + ".step"]
        tensors = [("y", got[name + ".y"], y), ("dx", got[name + ".dx"], x.grad),
                   ("dw", grad[:nw], w.grad), ("step.w", updated[:nw], w)]
        if bias:
            tensors += [("db", grad[nw:], b.grad), ("step.b", updated[nw:], b)]
        elif grad.size != nw or updated.size != nw:
            failures.append(f"{name}: parameters beyond the no-bias weight")
        worst = max(close(name + "." + tag, actual, ref, failures) for tag, actual, ref in tensors)
        print(f"{name}: {t} -> {y.shape[1]} cells; y, dx, parameter gradients and SGD: {worst:.3g} of tolerance")
    if failures:
        sys.exit("\n".join(failures))
    print("ConvTranspose1d: PASS")


if __name__ == "__main__":
    main()
