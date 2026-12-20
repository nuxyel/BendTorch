"""ConvTranspose1d against PyTorch: forward, backward into a nonzero gradient and SGD; the parameters stored at an
offset between sentinels and loaded back; three steps of momentum and of Adam under MSE from a nonzero gradient."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from oracle import close, run

# name, batch, input time, value divisor, then each layer in order:
# groups, channels per group (in, out), K, padding, stride, dilation, output_padding, bias
CASES = (
    ("overlap", 2, 4, 8, ((1, 2, 3, 3, 0, 1, 1, 0, True),)),
    ("grouped", 2, 3, 8, ((2, 2, 3, 4, 2, 2, 1, 1, False),)),
    ("depthwise", 1, 4, 8, ((3, 1, 1, 3, 1, 2, 1, 1, True),)),
    ("dilated", 1, 3, 8, ((1, 2, 1, 3, 1, 1, 3, 2, False),)),  # output_padding >= stride but < dilation
    ("single", 1, 1, 8, ((1, 1, 2, 3, 1, 1, 1, 0, True),)),  # a single output cell, only the center tap contributes
    ("holes", 2, 3, 10, ((2, 1, 2, 2, 1, 4, 2, 3, True),)),  # both cropped and bias-only time cells
    ("point", 1, 4, 10, ((1, 3, 2, 1, 0, 1, 1, 0, False),)),
    ("stack", 2, 4, 8, ((1, 2, 3, 3, 0, 1, 1, 0, True), (1, 3, 2, 2, 1, 2, 1, 1, False))),  # Seq: 4 -> 6 -> 11 cells
)

# The probe's Train.step runs: three steps each, under MSE against vals(.., 13, ..).
STEPS = 3
OPTS = {
    "momentum": lambda ps: torch.optim.SGD(ps, lr=0.01, momentum=0.9),
    "adam": lambda ps: torch.optim.Adam(ps, lr=0.01, betas=(0.9, 0.999), eps=1e-8),
}
OFF, TAIL = 3, 2  # the probe stores at offset 3, with two sentinels after the parameters


def vals(size, start, den):
    return ((torch.arange(start, start + size) * 7 % 31 - 15).float() / den)


def bits(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float32).reshape(-1).view(np.uint32)


def flat(ts) -> torch.Tensor:
    return torch.cat([t.detach().reshape(-1) for t in ts])


def shapes(layers):
    """The parameters in dump order: each layer's W [Cin, Cout/groups, K], then its b."""
    out = []
    for g, cig, cog, k, p, s, d, op, bias in layers:
        out.append((g * cig, cog, k))
        if bias:
            out.append((g * cog,))
    return out


def params(layers, start, den):
    """Leaf tensors from one run of vals in dump order, as the probe's Layer.load fills them."""
    shp = shapes(layers)
    sizes = [int(np.prod(s)) for s in shp]
    return [c.reshape(s).clone().requires_grad_() for c, s in zip(torch.split(vals(sum(sizes), start, den), sizes), shp)]


def forward(x, layers, ps):
    """x and the result are [batch, time, channels], the probe's rows."""
    y, i = x.transpose(1, 2), 0
    for g, cig, cog, k, p, s, d, op, bias in layers:
        b = ps[i + 1] if bias else None
        y = F.conv_transpose1d(y, ps[i], b, stride=s, padding=p, output_padding=op, groups=g, dilation=d)
        i += 2 if bias else 1
    return y.transpose(1, 2)


def state(tag, ps, opt):
    """Train.dump's layout: the parameters, then the moments in use, then 1 - b1^t and 1 - b2^t for Adam."""
    out = [flat(ps)]
    st = [opt.state[p] for p in ps]
    if tag == "momentum":
        out.append(flat([s["momentum_buffer"] for s in st]))
    else:
        out += [flat([s["exp_avg"] for s in st]), flat([s["exp_avg_sq"] for s in st])]
        t = int(st[0]["step"])
        out.append(torch.tensor([1 - 0.9 ** t, 1 - 0.999 ** t], dtype=torch.float64))
    return torch.cat([o.to(torch.float64) for o in out])


def sgd(name, x, layers, den, got, failures):
    ps = params(layers, 5, den)
    y = forward(x, layers, ps)
    dy = vals(y.numel(), 9, den).reshape_as(y)
    # Preload PyTorch's gradients too, not just the expected answer after backward.
    for p, g in zip(ps, params(layers, 17, den)):
        p.grad = g.detach()
    y.backward(dy)
    torch.optim.SGD(ps, lr=0.125).step()
    tensors = [("y", got[name + ".y"], y), ("dx", got[name + ".dx"], x.grad),
               ("grad", got[name + ".grad"], flat([p.grad for p in ps])), ("step", got[name + ".step"], flat(ps))]
    return y.shape[1], max(close(name + "." + tag, actual, ref, failures) for tag, actual, ref in tensors)


def stored(name, layers, den, got, failures):
    """A store and a load copy bits: exact equality, no tolerance. The sentinel at cell i is 1000 + i."""
    want = bits(vals(sum(int(np.prod(s)) for s in shapes(layers)), 5, den))
    n = want.size
    cells = bits(np.arange(OFF + n + TAIL, dtype=np.float32) + 1000)
    cells[OFF:OFF + n] = want
    for tag, expected in (("stored", cells), ("kept", want), ("loaded", want)):
        actual = bits(got[name + "." + tag])
        if actual.size != expected.size or (actual != expected).any():
            failures.append(f"{name}.{tag}: not the parameters' bits at offset {OFF} between the sentinels")
    for tag in ("store_end", "load_end"):
        end = int(bits(got[name + "." + tag])[0])
        if end != OFF + n:
            failures.append(f"{name}.{tag}: next offset {end}, expected {OFF + n}")
    return n


def trained(name, x, layers, den, tag, got, failures):
    ps = params(layers, 5, den)
    for p, g in zip(ps, params(layers, 17, den)):
        p.grad = g.detach()
    opt = OPTS[tag](ps)
    losses, states = [], []
    for _ in range(STEPS):
        y = forward(x, layers, ps)
        loss = F.mse_loss(y, vals(y.numel(), 13, den).reshape_as(y))
        loss.backward()
        if any(not p.grad.any() for p in ps):
            failures.append(f"{name}.{tag}: a parameter's gradient is zero, so its step tests nothing")
        opt.step()
        opt.zero_grad()
        losses.append(loss.detach())
        states.append(state(tag, ps, opt))
    key = f"{name}.{tag}."
    zero = got[key + "g"]
    if zero.shape != (STEPS, sum(p.numel() for p in ps)) or bits(zero).any():
        failures.append(f"{key}g: the step did not hand back a zero gradient")
    return max(close(key + "loss", got[key + "loss"], torch.stack(losses), failures),
               close(key + "state", got[key + "state"], torch.stack(states), failures))


def main():
    torch.set_num_threads(1)
    got = run(*sys.argv[1:])
    failures = []
    for name, n, t, den, layers in CASES:
        ci = layers[0][0] * layers[0][1]
        x = vals(n * t * ci, 0, den).reshape(n, t, ci)
        cells, worst = sgd(name, x.clone().requires_grad_(), layers, den, got, failures)
        count = stored(name, layers, den, got, failures)
        opt = max(trained(name, x, layers, den, tag, got, failures) for tag in OPTS)
        print(f"{name}: {t} -> {cells} cells; y, dx, parameter gradients and SGD: {worst:.3g} of tolerance; "
              f"{count} parameters stored and loaded at offset {OFF} exactly; {STEPS} momentum and Adam steps: "
              f"{opt:.3g} of tolerance")
    if failures:
        sys.exit("\n".join(failures))
    print("ConvTranspose1d: PASS")


if __name__ == "__main__":
    main()
