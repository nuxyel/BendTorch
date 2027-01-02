# Changelog

BendTorch's releases, newest first. Version numbers follow bend-ml's `docs/VERSIONING.md`: MAJOR for a change in what
the packages are or in how they are used, MINOR for a new capability, PATCH for fixes, speed-ups and version bumps. The
four BendHub packages (`bendtorch`, `bendtorch-fast`, `bendtorch-gpu`, `bendtorch-load`) carry the release's number
with a fourth digit (`2.0.0.0`). The engineering log behind each entry, measurement by measurement, is `NOTES.md`.

## 3.1.0 (2027-01-02)

A minor release: a trained model can be written as a safetensors file and loaded in PyTorch, and the convolutions'
gathers and `MaxPool2d` walk their cells with counters instead of divisions. Nothing breaks, and every output of 3.0.0
is the same (`bench/bits.txt`).

- **Moving from 3.0.0**: the import lines, `3.0.0.0` to `3.1.0.0` in all four packages. A program that also imports
  bend-ml's tensors moves to `bend-ml-tensor-array@0.1.22.1`, `bend-ml-tensor-fork@0.1.7.4` and
  `bend-ml-tensor-gpu@0.1.5.5`, since Bend treats each version's `Mat` as its own type.

### New

- **`save.bend`, a safetensors writer** (#58, by @adeerkhan), in the core package: `save(path, tensors)` writes F32
  tensors with their names and shapes, in plain Bend with no foreign code. `make check-save` loads the file with
  PyTorch's `safetensors` and compares every word, name, shape and offset.

### Faster

- **Counters instead of `Nat.div`** (#54, by @adeerkhan) in `im2col`, `col2im`, `im2col1d`, `col2im1d` and `MaxPool2d`:
  the same cells in the same order, without rebuilding each one's coordinates from a flat index.
  `demo/counter_walk_test.bend` (`make check-counter-walks`) compares the new walks with the old ones, which stay in the
  code as the reference. I have not measured it on an idle machine yet, so I give no figure.

### Benchmarks

- `make bench-conv2d` (#52) and `make bench-layers` (#53): the `Conv2d` forward, and the norms' and attention's, against
  PyTorch, by split depth and thread count. The block's one-thread lane builds with `par` 0 (#57). All by @adeerkhan.

### Dependencies

- bend-ml-tensor-array 0.1.20.0 to 0.1.22.1, bend-ml-tensor-fork 0.1.7.1 to 0.1.7.4 and bend-ml-tensor-gpu 0.1.5.2 to
  0.1.5.5: new laws, `Mat.reshape`, and `Mat.of_list` refusing a shape past 2^31 cells. The products keep their bits.

## 3.0.0 (2026-12-19)

A major release, because two changes break how the package is used: `Layer` gains a ninth field, `init` (#50), and
`Conv2d` and `Conv2dNB` take two erased proofs that their image sides stay positive (#46). The rest is new layers and
compositions, most of them for a text-to-speech model (#43): `Conv1d`, `ConvTranspose1d`, `MaxPool2d`, `Rewire`,
InstanceNorm and AdaIN. Fourteen new laws, 58 in all. Every output of 2.1.0 is the same (`bench/bits.txt`).

- **Checks on Bend 2.0.40**: laws, check, bits, corpus, gpu, smol, smol-gpu, bits-smol, reader, check-js, mutate-smol
  and mutate (233 mutants: 230 caught, 3 surviving by design), the four packages built and tested at 3.0.0.0.
- **Moving from 2.1.0**: the import lines, `2.1.0.0` to `3.0.0.0` in all four packages; a program that builds
  `Layer{...}` itself adds the `init` field, and a `Conv2d` or `Conv2dNB` call adds `{==}, {==}` (both below).
  Checkpoints read as before.

### New

- **An initializer beside `zeros`** (#50, by @adeerkhan; breaking, see the migration below): `Layer` gains a ninth field, `init: Unit -> P`, the parameters a fresh model
  starts from, while `zeros` keeps its meaning as the additive identity. The split is what makes a nonzero start safe:
  `Train.new` still allocates the gradient and the optimizer's moments from `zeros` (so every existing program trains
  the same bits from the same parameters), and the new `Train.init(~P, ~X, ~Y, ~S, ~m, cfg)` takes the parameters from
  `init` and everything else from `zeros`. `WithInit(P, X, Y, S, layer, init)` replaces one layer's initializer, and a
  composite's `init` is its children's (`Seq`, `Seq.at`, `Fork`, `Both`, `Tie`, `Residual`). `RMSNorm`, `LayerNorm` and
  `GroupNorm` start their gain at 1 and their bias at 0 in `main.bend`, `fast.bend` and `gpu.bend`; the parametric layers
  still start at 0, because a fan-in policy is a decision about a model rather than about a layer. `demo/init_test.bend`
  (`make check-init`, 20 assertions) checks a gain of 1 beside a zero gradient, the composition through `Seq`, `Seq.at`,
  `Fork`, `Both`, `Tie` and `Residual`, `WithInit`, and `Train.init`; `demo/init_lanes_test.bend`
  (`make check-init-lanes`, 8) checks `fast.bend`'s and `gpu.bend`'s reimplemented norms the same way. A program
  that constructs `Layer{...}` itself gains one binder, as the `Train` record did in 1.x; `Layer.zeros`, `Train.new`,
  `OptState.new`, the combinators' `zeros` and every checkpoint are unchanged.
- **Migration** (#50): a program that builds `Layer{...}` itself adds a ninth binder after `count`, `u => <the
  parameters it starts from>` (`u => Unit{}` for a layer with no parameters, as `Id` and `Rewire` do), and one that
  matches on `Layer{...}` adds one more name. Programs that only use the package's layers and combinators change
  nothing.
- **InstanceNorm by `GroupNorm`** (#43): no new layer. `GroupNorm(n, len, c, 1n, eps)`, one channel per group, is
  `nn.InstanceNorm1d` over rows of positions with the channels last. `demo/instancenorm_probe.bend` and
  `reference/instancenorm_check.py` (`make check-instancenorm`) compare it with `F.instance_norm` and its autograd, with
  gain 1 and bias 0 (`affine=False`) and with a gain and a bias per channel: y, dX and both parameter gradients, 132
  numbers, the worst 0.06 of the tolerance. One group of all the channels and the statistics of the whole batch would be
  off by 0.57 and 0.47. The gain and the bias stay parameters, so a training step moves them (`docs/limitations.md`).
- **AdaIN by composition** (#43): no new layer. `demo/adain_probe.bend` builds adaptive instance normalization as
  adaLN is built, with `GroupNorm` at one channel per group in `LayerNorm`'s place: `Tile` broadcasts a multiplier and
  a shift per sequence over its steps, `Mul2` and `Add2` apply them, and two `Linear` layers of a style vector give the
  two rows. `reference/adain_check.py` (`make check-adain`) compares y and every gradient with PyTorch (406 numbers,
  the worst 0.16 of the tolerance), holds y to StyleTTS2's `AdaIN1d` written as it is (0.09), and checks that a
  multiplier of 1 and a shift of 0 give InstanceNorm's numbers.
- **`Tile` as nearest upsampling** (#43): with the rows read as time steps, `Tile(len, f, c)` is
  `F.interpolate(scale_factor=f, mode="nearest")`. `reference/tile_check.py` now compares the probe with it as well,
  forward and backward (`0.000e+00`). No change to the layer.
- **`ConvTranspose1d` and `ConvTranspose1dNB`** by @tryingET (#49, for #43): trainable grouped transposed
  convolution in the CPU and GPU lanes, with PyTorch weight order, stride, symmetric padding, dilation and output
  padding. `convtranspose1d_length` proves the output-length formula under the constructor guard. `make
  check-convtranspose1d` compares both passes and an SGD update with PyTorch; `make gpu-convtranspose1d` runs the same
  probe on CUDA, and `demo/gpu_layers_test.bend` (case 26) checks that `gpu.bend`'s two forms give `main.bend`'s bits,
  forward, backward and gradient, on the RTX 4050 and on 1 and 16 CPU threads.
- **A matmul benchmark** (#51, by @adeerkhan): `make bench-matmul` times one square `Mat.matmul_nt` at a size and split
  depth beside the same product in PyTorch, both on one pinned thread and on 16, alternated, the median of five.

### Conv2d padding guards (#46)

- **`Conv2d` and `Conv2dNB` require positive image sides**: their signatures gain two erased proofs,
  `2p < k + hs` and `2p < k + ws`, in `main.bend` and `gpu.bend`. `cimg` is `Nat.sub(k + hs, 2p)`, so without them
  an excessive padding could truncate an image side to 0 cells. `tests/bad_conv2d.bend` and
  `tests/bad_conv2d_width.bend` reject height-only and width-only violations independently.
- **Migration**: `Conv2d(n, c, co, k, hs, ws, p, s1, par)` becomes
  `Conv2d(n, c, co, k, hs, ws, p, s1, par, {==}, {==})`; `Conv2dNB` gains the same two arguments. Existing call
  sites add `{==}, {==}`. The arithmetic and parameter layout are unchanged.
- **Two new laws**, `conv2d_cimg_h_exact` and `conv2d_cimg_h_pos`, proved in `PROOF.bend` and checked by
  `bend PROOF.bend --verdict`: under the height guard, `cimg + 2p = k + hs` and `0 < cimg`. The same `cimg` covers
  the width. **57 laws in all.**

### Rewire (#47)

- **`Rewire(~X, ~Y, ~f, ~b)`**: a parameter-free `Layer<Unit, X, Y, Unit>` that applies the caller's `f` in the
  forward pass and `b` to the output gradient in the backward pass. For an inverse backward, the caller must make
  `b` the inverse of `f` on the gradient; the type checks the input and output types, not that relation. No state or
  optimizer step is needed.
- **`two_swap(A, B, C, x)`**: the pair involution `(a, (b, c))` to `(b, (a, c))`, for compositions that `Fork` and
  `Both` cannot express. Both `demo/adaln_probe.bend` and `demo/adain_probe.bend` now use the package layer and helper
  instead of local copies. The column split those compositions still need is unchanged (`docs/limitations.md`).

### Conv1d (#45, for #43)

- **`Conv1d`** by @tryingET (#45, reviewed by @adeerkhan): a 1-D convolution with groups, stride, padding and dilation,
  sequences channels last, `(n·t) x (g·cg)` to `(n·ot) x (g·cog)`, called as
  `Conv1d(n, g - 1, cg, cog, k - 1, ts, p, s - 1, d - 1, par, {==})` with `t + 2p = eff_k + ts` and
  `eff_k = 1 + d·(k - 1)`. `im2col1d` gathers each group's windows, one `Lin<cg·k, g·cog>` holds every group's weight
  and bias (PyTorch's `[C_out, C_in/groups, K]` and `[C_out]`), so the optimizer step, the zero parameters, AdamW's
  packed moments and the checkpoints serve it unchanged, depthwise (`cg = 1`, `cog = 1`) included. `col2im1d` adds the
  patch gradient back into the sequence. y, dX, dW and db are `0.000e+00` against `F.conv1d` and its autograd on five
  shapes: a padded border, an odd strided surplus, a dilation, groups with stride and dilation, and depthwise with
  `k = 7` (`reference/conv1d_check.py`, `make check-conv1d`).
- **Its sizes carry a proof**: an erased `2p < eff_k + ts`, so a padding that would leave a sequence of no cells is
  refused when the program is checked (`tests/bad_conv1d.bend`). `Conv2d` now has the matching 2-D guards (#46).
- **Nine new laws** in `LAWS.bend`, proved in `PROOF.bend` and checked by `bend PROOF.bend --verdict`, **55 laws in
  all**, by @tryingET:
  - `im2col1d_rows`: the gathered matrix has `g·n·ot` rows of `cg·k` numbers, at any size.
  - `conv1d_roundtrip_window`: `im2col1d` and `col2im1d` name the same sequence cell for every slot inside the
    sequence, at any group, stride, dilation and padding.
  - `conv1d_c1len_exact`, `conv1d_c1len_pos`, `conv1d_c1out_exact`: under the guard, the input length is exact and
    positive and the output length is `ts/s + 1`.
  - `conv1d_slot_decode`, `conv1d_kt_lt`, `conv1d_ok_pos_in`, `conv1d_ok_tx_in`: a slot the mask `p1_ok` keeps gives
    the round trip's hypotheses, so `PROOF.bend` reaches it with no extra assumption.
- **On the GPU lane**: `torch/gpu.bend`'s `Conv1d` gives `main.bend`'s bits, forward and backward, on the RTX 4050 and
  on 1 and 16 CPU threads (`demo/gpu_layers_test.bend`, case 25: a grouped, strided and dilated shape and a depthwise
  one). Not in `fast.bend`.
- **Eleven mutants**, each caught: the gather reading the padding, dilation ignored (law and numbers), every group
  reading group 0, the length subtracting `p` for `2p`, the mask losing either bound, the scatter adding a padding cell
  into the sequence, and on the device lane the gather reading the padding, a cell's sum skipping its last candidate
  and the weight gradient overwritten instead of accumulated. 230 mutants in all: 227 caught, 3 surviving by design.

### MaxPool2d (#42, for #39)

- **`MaxPool2d`** by @adeerkhan (#42, #44): max pooling for any `(n, c, h, w, k, s)`, no padding, images channels last,
  called as `MaxPool2d(n, c, h - k, w - k, k, s - 1)`. A tie
  keeps the first cell in row-major order, and windows that overlap (`s < k`) add their gradients into the same input
  cell. The state is the input, so the backward finds each window's cell again with the forward's scan, which starts
  from the window's own first cell: a window whose cells are all below `-1e38` gives its maximum and keeps its gradient
  inside the window. `y` and `dX` are `0.000e+00` against `F.max_pool2d(..., return_indices=True)` and its autograd on
  five cases: windows that tile, that overlap, two images, a tie and that low window (`reference/maxpool_check.py`,
  `make check-maxpool2d`). A window holding a NaN gives a number where PyTorch gives NaN (`docs/limitations.md`).
- **Its sizes are `Conv2d`'s** (#44, by @adeerkhan): the image is written as the kernel plus a surplus and the stride
  minus one, so a kernel larger than its image and a stride of 0, which PyTorch refuses, cannot be written. A kernel
  of 0 still can (`docs/limitations.md`).
- **Two new laws** in `LAWS.bend`, proved in `PROOF.bend` and checked by `bend PROOF.bend --verdict`, **46 laws in all**
  (with `dtype.bend`'s `unpair_pair`), both by @adeerkhan:
  - `mp_count`: with a surplus `h - k = q·s + r` and `r < s` (written `s = 1 + r + a`), the output count
    `(h - k)/s + 1` is `q + 1`, by `div_blocks` then `div_rest`.
  - `mp_scatter`: the two spellings of the backward's write cell name the same number, `mp_flat`'s
    `(image·h·w + plane)·c + ch` and the image base plus `plane·c`. The proof uses no bound on `ky` or `kx`; that the
    write stays inside its window is a test, not a claim of the law.
- **On the GPU lane**: `torch/gpu.bend`'s `MaxPool2d` gives `main.bend`'s bits, forward and backward, on the RTX 4050
  and on 1 and 16 CPU threads (`demo/gpu_layers_test.bend`, case 24, four shapes: windows that overlap by one row and
  column, windows that tile at a size past 2^14 leaves, 14,400 windows that all overlap, two thirds of them holding
  their maximum more than once, and a stride past the kernel). Its backward is a sum per input cell, over the windows
  that chose it, in `main.bend`'s order. Not in `fast.bend`.
- **Seven mutants**, each caught: on each lane, a tie going to the later cell and a scan started from 0.0; on the CPU
  lane, a cell two windows chose keeping only the last gradient, and `mp_flat` stepping a row by `h` (the law
  `mp_scatter` fails); on the device lane, a cell taking the gradient of every window over it. 219 mutants in all: 216
  caught, 3 surviving by design.

## 2.1.0 (2026-11-11)

A minor release: three layers for image models (`Conv2dNB`, `Tile`, `RoPE2d`, each on the CPU and the GPU lane),
gradient accumulation, attention that sums only what a position can see, and adaLN built from the layers there are.
Nine new laws, 44 in all. Every output of 2.0.2 is the same (`bench/bits.txt`), with one change of behavior in
attention: an infinity or a NaN at a position a row cannot see no longer reaches that row (below).

- **Checks on Bend 2.0.40**: laws, check, bits, corpus, gpu, smol, smol-gpu, bits-smol, reader, check-js, mutate-smol
  and mutate (212 mutants), and every mutant in CI.
- **Moving from 2.0.2**: the import lines, `2.0.2.0` to `2.1.0.0` in all four packages; nothing else changes for a
  program that does not call the new layers and functions, and checkpoints read as before.

### Gradient accumulation (#36)

- **`Train.accumulate` and `Train.flush`**: one optimizer step over k micro-batches, for an effective batch larger than
  the batch a program's types allow (a 64x64 image example cannot type more than two images, bendlang/bend#1071).
  `Train.accumulate` runs the forward pass, the loss and the backward pass into the state's gradient and stops there;
  `Train.flush` runs one optimizer step on the summed gradient, under the state's configuration, and zeroes it. Adam's t
  advances once a flush, as in PyTorch. `LossOut.div(n, c, k, r)` divides a micro-batch's loss and its gradient by k,
  PyTorch's `loss / k`, so the k gradients add up to the gradient of the mean over all k·B rows. `Train.accumulate_at`
  and `Train.flush_at` are the owned forms, as `Train.step_at`. Asked for by @adeerkhan.
- **Tests**: `demo/accum_test.bend` with `reference/test_accum.py` (`make check-accum`). With k = 1 the two calls give
  `Train.step`'s bits, in both forms. Four micro-batches of 5 rows a step against PyTorch's accumulated step, 3 steps of
  SGD, momentum, Adam, AdamW and AdamW with BF16 moments, 8 seeds: 6,578 numbers, 3,494 of them bit-identical, the worst
  0.04 of the tolerance. Against one step on the 20 rows at once, the same up to the order of the sums: the worst 0.02 of
  the tolerance, 1.2e-7 at most on a parameter. The owned forms and `fast.bend`'s linear layers give the same bits.
- **Over the parallel and device lanes**: `demo/accum_lanes.bend` with `reference/accum_lanes.py` (`make
  check-accum-lanes`, and in `make gpu`). Five small models (LinearFirst, RMSNorm and LinearNB; a SwiGLU block; an
  attention block with RoPE; GroupNorm, SiLU and Linear; Embedding and LinearNB under cross-entropy), each trained two
  AdamW steps four ways from one source whose layers come from `main.bend`, `fast.bend` or `gpu.bend`: four
  micro-batches a step, one step on their rows at once, k = 1, and `Train.step`. On the CPU threads both lanes give
  `main.bend`'s bits on 1 and 16 threads; k = 4 is the one big step within 0.03 of the tolerance. On the RTX 4050 the
  linear stack is exact, k = 1 is `Train.step` to the bit, and the other four differ by 80 to 468 ulps after two steps,
  all of it CUDA's float `exp` (with `exp_cr` every number is `main.bend`'s).
- **Mutants**: eight more (the 1/k left out of the gradient or the loss, a micro-batch starting from a zero gradient in
  either form, a step or an advance of t at every micro-batch, a flush that leaves t where it was, in either form), and
  four over the lanes (a `Fork` whose second layer starts its backward pass from a zero gradient, which only an
  accumulated step can see; the GroupNorm step trading the gain's and the bias's gradients in `gpu.bend` and in
  `fast.bend`; `gpu.bend`'s Residual dropping its skip connection).
### Attention (#28)

- **Attention sums only what a position can see** (#28). Its forward pass's `O = P·V` and its backward pass's
  `dQ = G·K`, `dK += Gᵀ·Q` and `dV += Pᵀ·dO` used to sum every key and every row, the masked half included, where `P`
  and `G` are 0; now row `i` sums keys `0 .. i` and key `j`'s row sums rows `j .. t-1`. On finite numbers the bits are
  the same (`bench/bits.txt` unchanged, and `make check-triangle` compares the two forms on every cell); counted with
  Cachegrind on one thread, SmolLM2-135M's attention runs 30% fewer instructions forward and 34% forward and backward,
  the ViT block's one-head attention (t = 16) 24% and 26%. `FullAttention` is unchanged. One difference: an infinity
  or a NaN in V or K at a position a row cannot see no longer makes that row's output or dQ NaN, as PyTorch's does
  (`docs/limitations.md`).
- **`fast.bend`'s `Attention` runs its forward pass in parallel blocks over shared arrays** (#28): `main.bend`'s units
  (one sequence's key/value group each) read Q, K and V and write the output where they are, instead of being copied
  out and back in on one thread. The same bits (`demo/fast_test.bend` compares y, dQ, dK and dV with `main.bend`'s).
  The core alone at the ViT block's shape (64 sequences of 16, one head of 64), on an idle machine: 0.27 ms a pass on
  16 threads against 0.73 with `main.bend`'s forward (0.77 before the triangle sums), and 0.54 against 0.89 on one;
  at SmolLM2-135M's, 3.4 against 4.1 ms on 16 threads and about the same on one. The backward pass is still
  `main.bend`'s.

### Laws

Four new laws in `LAWS.bend`, proved in `PROOF.bend` and checked again by `bend PROOF.bend --verdict`, 39 laws in all
(with `dtype.bend`'s `unpair_pair`). Two by @adeerkhan (#32), and two for attention's sums:

- `causal_pv`: every number of row `i` of attention's `O = P·V` (and `dQ = G·K`) is a sum of exactly `i + 1` products,
  the count `trow0` gives each of the row's dots.
- `causal_kv`: every number of key `j`'s row of `dK` and `dV` is a sum of exactly `1 + r` products when `r` keys come
  after `j`, so `t - j`, the count `tcol0` gives each dot.
- `conv_roundtrip_window`: the round trip at **any** stride and padding, per cell. Slot `(ch, ky, kx)` of output
  position `(oy, ox)` is image cell `(oy·s + ky - p, ox·s + kx - p)`, channel `ch`, so the gather and the scatter name
  the same cell for every kernel, stride and padding — the UNet's `k = 3, s = 2, p = 1` among them. The decode does
  not care about `s` or `p`, so this is one subtraction lemma (`(p + t) - p = t`) away from `conv_roundtrip_ks`, which
  is now proved as its instance (`s = k`, `p = 0`) rather than by a second proof. The bounds are four hypotheses:
  `k = 1 + ky + a`, `k = 1 + kx + b`, and the window being inside the image, `oy·s + ky = p + ty`, `ox·s + kx = p + tx`.
- `conv_roundtrip_ks`: the im2col/col2im round trip at a stride equal to the kernel size. With `s = k` and no
  padding, slot `(ch, ky, kx)` of output position `(oy, ox)` is image cell `(oy·k + ky, ox·k + kx)` of channel `ch`,
  so the gather and the scatter name the same cell — `p_src` both times. That needs the mixed-radix decode
  `i = (p_ch·k + p_ky)·k + p_kx`, which is Bend's unary division twice: the proof of `Nat.divmod.go`'s invariant
  (`divmod_go_spec`, a `def` beside `divmod_one`) then one block count plus a rest per level. `ky < k` and
  `kx < k` are `k = 1 + ky + a` and `k = 1 + kx + b`, as `gqa_head` writes one bound; the bound that `k·k` leaves
  for the inner cell is `radix_bound`. #29's numbers at `k = s = 2, 3, 4` were already exact; the law is what makes
  them so for every `k`.

Two more in the same file, proved the same way, **41 laws in all** (with `dtype.bend`'s `unpair_pair`), both by
@adeerkhan (#34):

- `tile_row`: the `t` output rows of image row `i` are all image row `i`, in order — `i·t + j` divided by `t` is `i`
  for `j ≤ s`, the division fact under the broadcast and under the backward's sum (`div_blocks` then `div_rest`).
- `tile_sum`: every one of the `t` rows of image `i` reads (forward) and adds into (backward) the same cell of image
  row `i`, column `k`, which is what makes the backward a **sum** of the `t` rows rather than the last of them.

Three more in the same file, proved the same way, **44 laws in all** (with `dtype.bend`'s `unpair_pair`), all by
@adeerkhan (#33):

- `rope2_partition`: a head's `2·half_y + 2·half_x` numbers are tiled by `RoPE2d`'s two runs with no gap and no
  overlap, each pair once — the y run starts at `0` and the x run one `half_y` past it, at `j = half_y`.
- `rope2_is_rope`: at `tw = 1` and `half_x = 0` the y run **is** `RoPE`: the same pair `(c, c + half)` of head `head`
  in row `r`, at the same address `r·w + head·(half+half) + c`.
- `rope2_is_rope_tab`: the same for the table entry: at `tw = 1`, `(r mod (th·1))/1 · half + j` is `RoPE`'s
  `(r mod th)·half + j`.

### New

- **`Conv2dNB`**: `Conv2d` without the bias, for the image reference's no-bias convolutions (BendTorch#39). The same
  `im2col` and `col2im` around `LinearNB`'s forward, backward and optimizer step; `P` is the `co x c*k*k` weight
  alone, so the parameter count drops by `co`. Tested against `F.conv2d(..., bias=None)` and its autograd on the
  three shapes `reference/conv2d_check.py` uses: y, dX and dW are **0.000e+00** on all three
  (`reference/conv2dnb_check.py`). By @adeerkhan (#40).

- **`Tile`**: a per-image row broadcast, for adaLN-conditioned blocks (BendTorch#19). Row `i` of a `b x c` input
  becomes rows `i·t .. i·t+t-1` of a `(b·t) x c` output, and the backward sums each image's `t` rows back into its
  row, so `x * (1 + scale)` with a per-image scale is `Tile` then `Mul2` with the tiling on the device. The addressing
  is two `Nat` defs the loop calls through `U32.from_nat` (no division in the hot path: the walk is images → rows →
  row → cells). Two laws: `tile_row` (the `t` rows of image `i` are image row `i` — a division fact, `div_blocks`
  then `div_rest`) and `tile_sum` (all `t` rows read and add into the same cell, so the backward is a sum). Tested
  against PyTorch `repeat_interleave` and its autograd: `0.000e+00` on both, with a last-row backward off by
  `2.000e+00`.

- **`RoPE2d`**: 2D rotary positions, for an image transformer (BendTorch#18). A head's `2*half_y` numbers rotate
  by the row's `y` and its `2*half_x` by its `x`, so rows `(0,1)` and `(1,0)` of a 2x2 grid rotate by different
  angles at the same distance — the case one 1D rotation cannot express. `RoPE` itself is untouched. The pairs are
  walked in two runs over disjoint dimensions rather than one run with a per-pair choice, which also removes a
  `F32.pow` per pair (`Bool.pick` evaluates both branches). Tested against a hand-built 2D rotation
  (`reference/rope2d_check.py`): `1.192e-07` forward and `1.192e-07` backward, tolerance `1e-6`. Three laws:
  `rope2_partition` (the two runs tile the head: no gap, no overlap, each pair once) and `rope2_is_rope` /
  `rope2_is_rope_tab` (at `tw = 1`, `half_x = 0` the y run is `RoPE`, address and entry). Stated over the addressing
  defs in `main.bend` (`rope2_ht`, `rope2_yy`, `rope2_xx`, `rope2_yaddr`, `rope2_xaddr`, `rope2_yentry`,
  `rope2_xentry`), which the layer's own `U32` code calls through `U32.from_nat`: no comparison, no pick, no `U32`
  arithmetic left in the addressing, so the laws are about the code and not a copy of it. That move is free:
  `1024x64`, 20 passes, 0.02 s before and 0.02 s after (median of three).

- **adaLN by composition** (#19): no new layer. `demo/adaln_probe.bend` builds a DiT block conditioned per image from
  the layers there are: `Tile` broadcasts the per-image gate, multiplier and shift over their tokens, `LayerNorm`,
  `Mul2` and `Add2` modulate, and `Fork(Id, f)`, `Mul2` and `Add2` make the gated residual; the three per-image rows
  come from three `Linear` layers of `silu(cond)`. `reference/adaln_check.py` (`make check-adaln`) compares the gated
  residual, the modulation and the whole block with PyTorch, y and every gradient (390 numbers, the worst 0.38 of the
  tolerance), and checks that the modulation with a multiplier of 1 and a shift of 0 gives `LayerNorm`'s numbers. The
  probe writes one helper of its own, `Rewire`, a layer without parameters that regroups a pair's parts.

### GPU lane

- `Tile` and `RoPE2d` in `torch/gpu.bend`: both passes give `main.bend`'s bits on the RTX 4050 and on 1 and 16 CPU
  threads (`demo/gpu_layers_test.bend`, cases 19 to 22, so `make gpu` runs 23 cases). RoPE2d's angle tables are built
  on the host, as `RoPE`'s are: CUDA's float `cos` and `sin` round 1 ulp away from the host's on 6 to 20% of a table's
  entries.
- `Conv2dNB` in `torch/gpu.bend`: both passes give `main.bend`'s bits on the RTX 4050 and on 1 and 16 CPU threads, at
  `Conv2d`'s four shapes (`demo/gpu_layers_test.bend`, case 23, so `make gpu` runs 24 cases).

### Tests

- Twelve more mutants: three device mutants each of `Tile` and `RoPE2d`, and six on the CPU (`Tile`'s sum, its source
  row and its destination row; `RoPE2d`'s x position, the x run's offset and the y run's table entry).
- Six mutants of `Conv2dNB`, three on each lane: the forward pass with a zero weight, the input gradient through a
  zero weight, and the weight gradient from zero patches (CPU) or from a zero starting gradient (device).
- Eight mutants of attention's sums and of `fast.bend`'s Attention (#28).
- 212 mutants in all: 209 caught, 3 surviving by design.
- `reference/rope2d_check.py` takes the probe from the command line, as `tile_check.py` does. It always read
  `.scratch/rope2d_probe` before, so `make mutate` tested a mutant of `RoPE2d`'s CPU code against the unmutated binary.

## 2.0.2 (2026-11-07)

A patch release: the tensor packages bend-ml published on 2026-11-06, and the speed numbers on Bend 2.0.40. No layer,
law or API changes, and every output is `bench/bits.txt`'s.

- **bend-ml-tensor-array 0.1.20.0, -tensor-fork 0.1.7.1 and -tensor-gpu 0.1.5.2** in every import (from 0.1.18.0,
  0.1.5.0 and 0.1.5.0), which take the same `Mat` again. What changed under BendTorch: tensor-array's dot product
  unrolled by four and `Mat.to_list` without a reverse (0.1.19.0), tensor-fork's `softmax_ce` (0.1.6.0) and its
  products' cells read with `Array.get_unchecked` (0.1.7.x, which needs Bend 2.0.40); tensor-gpu's code is 0.1.5.0's.
  The products keep their bits.
- **The speed table and `BENCHMARK.md` on Bend 2.0.40**, from a round on an idle machine on 2026-11-07: SmolLM2-135M's
  step on 16 threads 4.3 s to 3.3 s, the decoder block 12% faster on 16 threads and 8% on the GPU; one thread did not
  move. Bend and the code both changed since the last round (2026-10-24), so the numbers do not say which gave what.
  The block's first loss on the GPU is now the CPU's bits; it was 1 ulp off before.
- **Checks on Bend 2.0.40**: laws, check, bits, corpus, gpu, smol, smol-gpu, bits-smol, reader, check-js and
  mutate-smol, and every mutant in CI.
- **Moving from 2.0.1**: the import lines only, `2.0.1.0` to `2.0.2.0` in all four packages; checkpoints read as before.

## 2.0.1 (2026-11-06)

A patch release: Bend 2.0.40, and the weights reader on bend-ml-binary-read 0.2.0.1. No layer, law or API changes,
and every output is `bench/bits.txt`'s.

- **Bend 2.0.40.** The pin moves from 2.0.39; `make setup` installs it, checked by SHA256.
- **The reader on bend-ml-binary-read 0.2.0.1.** Bend 2.0.40 removed a runtime binding that binary-read 0.2.0.0's
  JavaScript lane called (bendlang/bend#2063), so on 2.0.40 its reads fail there with `sys.pread is not a function`,
  and `bendtorch-load@2.0.0.0` imports 0.2.0.0. 0.2.0.1 reads through `fs`, as Base's own reads do; the C lane is the
  same code. `torch/load.bend` and the reader test import it.
- **Checks on Bend 2.0.40**: laws, check, bits, corpus, gpu, smol, smol-gpu, bits-smol, reader and check-js, and every
  mutant in CI.
- **CI** runs what a change reads on pushes and pull requests to `devel` (`make affected`, `scripts/affected.py`);
  releases, Sundays and manual runs still run everything.
- **Moving from 2.0.0**: the import lines only, `2.0.0.0` to `2.0.1.0` in all four packages; checkpoints read as before.

## 2.0.0 (2026-11-03)

A major release, with two changes. The optimizer configuration has one owner, the training state: until 1.3.0 a
`Train` was made with one configuration and every step was given another, and the step's won; now `Train.new` takes the
configuration once, every step runs under it, and a step whose configuration does not fit the state's buffers is
refused (#24, #27). And convolution: `Conv2d` on the CPU and GPU lanes, with `im2col` and `col2im` (#22), which with
`GroupNorm` and `FullAttention` completes the layers an unconditional image model (a UNet) needs (#15). The first breaks
how the package is used (`Train.step`'s arguments and the record's fields), hence the major; the second is new names
only. Both by or with @adeerkhan.

### What was wrong in 1.3.0 (#24)

- **The learning rate given to `Train.new` was never read.** `Train.new(cfg)` used its configuration only to choose
  the buffers (and for `OptCfg.ok`), and `Train.step(cfg)` ran under its own argument: three `Train`s made at three
  learning rates and stepped at one gave one curve, digit for digit. A learning-rate sweep that set the rate in
  `Train.new` measured nothing.
- **A configuration of another family than the state's buffers did nothing, with no error.** It fell to `Opt.mat`'s
  last case, which hands the weights back unchanged: a `Train` made for SGD or momentum and stepped with AdamW kept its
  loss for every step (0.272812 for 20 steps in the test below), no error and no NaN.
- **Or it mixed two optimizers.** A `Train` made for AdamW and stepped with SGD ran SGD, with the moments frozen.
- **A configuration that `OptCfg.ok` rejects ran unchecked at the step**, since the check ran only in `Train.new`.

### Breaking changes

- `type Train<P>` has a seventh field, the configuration, after `st`:
  `Train{p: P, g: P, st: OptState<P>, cfg: OptCfg, p1: F32, p2: F32, loss: F32}`. Every pattern on the record and every
  construction of it gains one field.
- `Train.step(~P, ~X, ~Y, ~S, ~T, ~m, ~loss, tr, x, t)` and `Train.step_at(P, X, Y, S, Target, m, loss, tr, x, t)` no
  longer take a configuration: they run under the record's.
- `q_start` is removed. `Train.new` starts Adam's 1 - b1^t and 1 - b2^t at 0 for every configuration; a configuration
  that `OptCfg.ok` rejects is refused at every step instead (below), so every loss after the first is still NaN.

### New

- `Train.with_cfg(P, cfg, state)`: the same training state under another configuration from the next step on, for a
  schedule (warmup, decay) or a deliberate change mid-run. It keeps the parameters, the gradient, the moments and Adam's
  1 - b1^t and 1 - b2^t, so a change of learning rate continues the run. It must be of the state's family and pass
  `OptCfg.ok`; otherwise the next step is refused, since the moments of another optimizer cannot be made up.
- `Opt.guard(P, cfg, q1, q2, st) -> Guarded<P>`: the check every step makes. The step runs under its configuration's
  optimizer (`Opt.at`) only when the configuration is of the state's family (SGD on `NoMom`, momentum on `OneMom`,
  Adam or AdamW on `TwoMom`, AdamW with BF16 moments on `Packed`) and passes `OptCfg.ok`. Any other step runs with the
  optimizer of the state's own family with every number NaN (`SGD{nan()}`, `nan_mom()`, `nan_adam()`), so the
  parameters and every loss after it are NaN: a dead run, never a wrong one that looks right.
- `OptCfg.kind(cfg) -> U32` (0 SGD, 1 momentum, 2 Adam or AdamW, 3 AdamW with BF16 moments), `Opt.when(ok, cfg, q1,
  q2, refused) -> Opt`, `type Guarded<P>` with `Guarded.opt`, and `nan()`, `nan_mom()`, `nan_adam()`: the pieces of the
  guard, public so that the laws can speak about them.

### Conv2d (#22, for #15)

- `Conv2d(n, c, co, k, hs, ws, p, s1, par)`: a 2-D convolution of `n` images, `c` channels in and `co` out, a `k x k`
  kernel, padding `p` and stride `1 + s1` (so it is never 0), images channels last. The image's size is written as the
  kernel plus a surplus, `h + 2p = k + hs` (and `ws` for the width), so a window bigger than its image cannot be
  written and no call site needs a lemma; a UNet's `k = 3`, `s = 2`, `p = 1` at 64 x 64 is `hs = ws = 63`.
- It is `im2col` then `Linear`'s three products, so its parameters are `Lin<c·k·k, co>` and the optimizer, the zero
  parameters and the checkpoints serve it unchanged; the patch matrix is the forward's state, not rebuilt in the
  backward.
- `im2col` and `col2im` in `bendtorch`, the gather and its scatter, channel-major inside a patch as PyTorch's `unfold`;
  a padded cell reads 0 and no out-of-bounds cell is touched. In `bendtorch-gpu` both are cell bangs; a device
  `col2im` leaf sums the patches that read its cell in the CPU lane's order, so the device gives the CPU's bits.
- Laws `im2col_rows` (the gathered list holds `n·oh·ow·c·k·k` numbers) and `conv_roundtrip` (with a 1 x 1 kernel, no
  padding and stride 1, `col2im(im2col(x)) = x` cell for cell). The general `k = s` round trip and Conv2d's adjoint law
  are tested, not proved: #29.
- Tests: `demo/conv2d_probe.bend` with `reference/conv2d_check.py` (y, dX, dW and db against `F.conv2d` and its
  autograd at three shapes: a padded border, stride 2 with an even and an odd surplus, where the last window floors;
  every difference 0), `demo/im2col_probe.bend` with `reference/im2col_check.py` (against `F.unfold`, and the round
  trips at `k = 1` and `k = s = 2`), and case 16 of `demo/gpu_layers_test.bend` (2 images of 5 x 3 and of CIFAR's
  32 x 32, 3 x 3, padding 1): the device lane gives the CPU lane's bits, 0 ulps, and 0 with `exp_cr` too.
- The two probes are built with the demos and passed to their checks, so `make check` tests the current code (before,
  a probe that already existed was not rebuilt).

### Laws

Six new laws in `LAWS.bend`, proved in `PROOF.bend` and checked again by `bend PROOF.bend --verdict`, 35 laws in all
(with `dtype.bend`'s `unpair_pair`): Conv2d's two (above) and the guard's four:

- `guard_nomom`, `guard_onemom`, `guard_twomom`, `guard_packed`: for every configuration and each kind of state (no
  buffers, one, two, two packed in BF16), the optimizer `Opt.guard` hands the step is
  `Opt.when(OptCfg.kind(cfg) == <the state's kind> && OptCfg.ok(cfg), cfg, q1, q2, <the state's refused optimizer>)`:
  the configuration's own exactly when it is of the state's family and passes `OptCfg.ok`, the NaN one otherwise. Each
  proof takes the five configurations one by one, and in each both sides compute to the same optimizer. The guard is
  written as that `Opt.when` so that they do. What is read from the code rather than proved: that `Train.step` and
  `Train.step_at` hand the guard's optimizer to `Layer.step` (`ts4g`, `train_at_g`).

### Tests

- `demo/cfg_test.bend` with `reference/test_cfg.py`, in `make check` and on the JavaScript lane (`make check-js`): a
  Linear(4 -> 2) under MSE against `torch.optim.AdamW` on the same weights, input and target.
  - A learning-rate sweep with the rate given once to `Train.new` (0.1, 0.01, 0.001) gives three runs, each equal to
    PyTorch's.
  - A warmup (0.002·(k + 1) for five steps, then 0.01) and a change from 0.01 to 0.001 after ten steps, through
    `Train.with_cfg`, match PyTorch with `param_groups[0]["lr"]` set before each step: the worst number is 0.027 of the
    shared tolerance (`reference/oracle.py`).
  - A checkpoint written after five steps and read back resumes bit for bit: into a `Train` at the same learning rate
    it gives the uninterrupted run's bits, into one at another rate it gives the bits of a `Train.with_cfg` change at
    that step (the configuration is the `Train`'s, not the file's).
  - Five refused steps, SGD -> AdamW, AdamW -> SGD, momentum -> AdamW, AdamW -> AdamW with BF16 moments and a `c1`
    that disagrees with `b1`: the first loss is finite, every later loss and every parameter NaN. A learning-rate change
    within AdamW is not refused.
  - The program takes no arguments and refuses any (a runtime option outside `+RTS ... -RTS` would be ignored).
- On the JavaScript lane a NaN made by arithmetic has its sign bit set (`0xffc00000` against the native `0x7fc00000`);
  the test reads a NaN as a NaN.
- `reference/test_infra.py` passes unchanged: a configuration `OptCfg.ok` rejects still stops a program that checks it
  (`OptCfg.check`), and without the check its weights are NaN after a step; checkpoint sizes are unchanged.

### Mutation testing

`make mutate`: 167 mutants, 167 as expected (149 at 1.3.0); 164 caught, and the same three surviving by design.

- Seven new against `cfg_test`: the guard letting another family run on a `NoMom` state (1.3.0's silent no-op) and on
  a `TwoMom` state (SGD over AdamW's moments), the guard skipping `OptCfg.ok`, `Train.with_cfg` keeping the old
  configuration or restarting 1 - b^t, `Train.new` keeping a fixed configuration instead of its argument, and a restored
  Adam state taking a fixed configuration instead of the `Train`'s.
- Three new against the laws: a `NoMom` state taking a configuration of another family, a packed state skipping
  `OptCfg.ok`, and AdamW's kind set to the packed state's.
- Moved: the mutant that started a rejected configuration's 1 - b^t at 0 instead of NaN (`q_start`) survived once the
  guard refused that configuration at every step; an equivalent mutant is dead code, so `q_start` is gone and the
  mutant now lets the guard run a rejected configuration, against `test_infra`.
- Updated: three checkpoint mutants spell the record's new field.
- Eight new for Conv2d: on `main.bend`, the gather reading the padding cells, a patch's row taking the kernel's column
  offset, the channel inside a patch read from the kernel's row, `col2im` adding padding cells into the image (against
  `conv2d_check`), and `col2im`'s scatter starting one gathered cell late (against `im2col_check`: every case of
  `conv2d_check` is padded, so its first gathered cell is padding and the shift there changes nothing); on the device
  lane, the gather reading the padding, a cell's sum skipping its last candidate along x, and the candidates along y
  starting one row late (against the GPU layers gate).

### Compatibility

- **Bits**: `bench/bits.txt` does not move: the tiny Llama's training and sampling, MNIST and SmolLM2-135M's loss and
  steps give 1.3.0's bits on 1 and 16 threads, and the GPU builds give the CPU's. A program that passed the same
  configuration to `Train.new` and to every step gets the same bits after moving; one that passed each step its own
  (a schedule) gets the same bits through `Train.with_cfg`.
- **Checkpoints**: the file layout is unchanged (the parameters, the moments in use, then Adam's 1 - b1^t and
  1 - b2^t); a 1.x checkpoint reads into 2.0.0. The configuration is not in the file: a checkpoint resumes under the
  configuration of the `Train` it is read into. One edge: a `Train` made with a configuration `OptCfg.ok` rejects and
  saved before its first step holds 0 for 1 - b^t where 1.3.0 held NaN; any step on it is still refused.
- **Lanes**: `bendtorch-fast` is unchanged; `bendtorch-gpu` adds `im2col`, `col2im` and `Conv2d` and is otherwise
  unchanged. Both lanes' optimizer steps receive the guard's optimizer from the core's `Train.step`. `bendtorch-load`'s
  `train` carries the record's new field. `Conv2d` is new names only: nothing that worked before changes.
- **Toolchain**: Bend 2.0.39, Lean 4.34.0, bend-ml-tensor-array 0.1.18.0, bend-ml-tensor-fork and bend-ml-tensor-gpu
  0.1.5.0, bend-ml-binary-read 0.2.0.0, all as in 1.3.0.

### Performance

One thread pinned to a performance core, the versions alternated in each round, the same bits in every run:

| | 1.3.0 | 2.0.0 |
|---|---:|---:|
| tiny Llama, one AdamW step (median of 5, range) | 0.821 ms (0.815-0.834) | 0.817 ms (0.803-0.853) |
| MNIST, one SGD epoch | 1.7 s | 1.7 s |
| Linear(4 -> 2), instructions a step (100,000 AdamW steps, 10-30 runs) | 14,060 | 14,246 |

On a real model the difference is inside the runs' spread. On the smallest step there is, carrying the configuration in
the record costs about 180 instructions a step (1.3%); the guard itself costs nothing measurable. For comparison, option
(2) of #24, a step that compares its configuration with the record's field by field, measured 690 a step (4.9%) there.

### Why this design

The four candidates were built on branches and run through every gate: (1) the record carries the configuration and
the steps lose their argument; (2) the record carries it and a step given another one is refused; (3) (2) plus a step
without the argument, the old one to go later; (4) no API change, the guard alone. Adding a field to the record breaks
every pattern on it, not only the calls to the step (42 in the demos, 8 in `load.bend`, about 30 in `main.bend`), so
(2) and (3) break callers as much as (1) and keep two sources of one value; (4) breaks nothing but leaves the learning
rate given to `Train.new` unread. 2.0.0 is (1) with (4)'s guard, which is also what makes `Train.with_cfg` safe. Getters
in place of patterns would not help in Bend 2 (a `match` only inspects parameters, so every caller would need a helper
def for the getter's result), and an `OptState` indexed by the optimizer's kind would change `Layer`'s `step` type and
with it every layer. Every option passed every gate except one mutant, the same on all four: `q_start`'s, above.

### Moving from 1.x

A training loop moves in about five lines. The configuration goes to `Train.new` once:

```python
# 1.x
T.Train.step(~P, ~X, ~Y, ~S, ~T, ~Model(), ~loss, cfg, state, x, targets)
# 2.0.0
T.Train.step(~P, ~X, ~Y, ~S, ~T, ~Model(), ~loss, state, x, targets)
```

A pattern on the record gains `cfg` after `st` (any name; it is passed back as it came):

```python
# 1.x
case T.Train{p, g, st, p1, p2, +l}: ... T.Train{p, g, st, p1, p2, l}
# 2.0.0
case T.Train{p, g, st, c, p1, p2, +l}: ... T.Train{p, g, st, c, p1, p2, l}
```

A helper that receives the record's fields one by one and builds it again takes the configuration too (the repository's
`demo/smol.bend` had one, `ev_print`).

A schedule, which gave each step its own configuration, sets it with `Train.with_cfg` before the step, with the same
numbers, and gets the same bits:

```python
# 1.x
T.Train.step(~P, ~X, ~Y, ~S, ~T, ~Model(), ~loss, adamw(lr(k)), state, x, targets)
# 2.0.0
T.Train.step(~P, ~X, ~Y, ~S, ~T, ~Model(), ~loss, T.Train.with_cfg(P, adamw(lr(k)), state), x, targets)
```

Switching optimizer family still needs a fresh state (`Train.new`): `Train.with_cfg` to another family is refused at the
next step. Checkpoints need no change.

### Also in this release

- `docs/design.md`, `docs/limitations.md`, `torch/README.md` (the API, the rule, the move from 1.x, Conv2d, the laws in
  plain language) and the README (the example, Conv2d in place of "no convolution yet", 35 laws, 167 planted faults, the
  mutants figure rendered again from `scripts/mutate.py`) describe the new design.
- `docs/media/mutants.mjs`: the figure's tally keeps its spaces under librsvg (`xml:space="preserve"`), and the header
  says how to render it without a browser.
- CI: the job's limit is 90 minutes (the full run, with the mutants and the JavaScript lane, took 57 to 60 minutes at
  1.3.0, and the 2026-11-02 nightly passed every step and was cut at 60).

Thanks to @adeerkhan for #22, Conv2d and its laws on both lanes, and for #24, the report, the repro and its
measurements.

## Earlier releases

Their notes, in full, are on GitHub: https://github.com/nuxyel/BendTorch/releases

- **1.3.0** (2026-11-01): `GroupNorm` and `FullAttention` on the CPU and GPU lanes, the tensor stack at
  tensor-array 0.1.18.0, 29 laws, 149 mutants.
- **1.2.0** (2026-10-27): the fast and GPU lanes take `main.bend`'s names, so a program switches lanes by its import
  line; SmolLM2-1.7B fine-tunes from the repository at a rate that converges.
- **1.1.1** (2026-10-25): two parts of a training step that ran on one or two threads run in parallel.
- **1.1.0** (2026-10-25): weights from safetensors files, AdamW with BF16 moments, SmolLM2-1.7B training on a 32 GB
  machine.
- **1.0.2** (2026-10-23): the law `block_sum`, the packages at 1.0.1.0, guards for the runtime options.
- **1.0.1** (2026-10-23): Bend 2.0.38.
- **1.0.0** (2026-10-22): the first public release: typed layers, combinators, losses, four optimizers and one training
  step for any model, MNIST and a two-layer Llama trained against PyTorch twins, the backward formulas as laws.
