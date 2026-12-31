# Design

How BendTorch is built and why: each decision, the alternatives I weighed and the evidence behind the choice. The
measurements are in [`NOTES.md`](../NOTES.md); the milestones in [`plan.md`](plan.md).

## The goal

Train real networks in Bend 2 with general pieces (layers, losses, optimizers, a training step that does not know the
model), keep the guarantees Bend can give (shapes in the types, laws checked by the kernel), and check every number
against PyTorch. Speed matters, but is measured, never assumed.

## Tensors

**A tensor is `bend-ml-tensor-array`'s `Mat<r, c>`**: `r·c` F32 numbers in one flat `Array<F32>`, row by row, with `r`
and `c` erased type parameters. In the compiled program an `Array` is one block of memory and a read is an index mask
and a load (bend-ml NOTES, 2026-10-13), so a `Mat` is a contiguous buffer with its shape in the type.

- **Higher ranks are folded into rows and columns.** A batch of `b` sequences of `t` positions is `b·t` rows; `h` heads
  of `d` numbers are `h·d` columns. The layers that need the structure (RoPE, attention) take the sizes as arguments,
  with proofs that the folded sizes match (`n == b·t`, `w == kv·g·d`). This covers an MLP and a Llama; it does not give a
  general rank-N API.
- **Why not a dynamic tensor** (shape as a run-time value, checked at each operation)? It is the usual design and works in
  Bend, but it moves every shape error from the checker to run time, which gives up what Bend adds.
- **General tensors: `Tensor<s>`** (`torch/tensor.bend`, plan M7, 2026-10-16). The shape is a list of sizes in the type,
  any rank. A prototype measured the costs that were open: the checker takes 0.15 s for the whole module and for a
  program with literal rank-3 shapes, whose broadcast proof it computes; a type such as `Tensor<remove(s, k)>` reduces
  to a literal shape on its own; the laws about shapes are short inductions over the list (`--verdict` 0.5 s for every
  proof of the repository). **Decision: `Tensor<s>` is the layer of general operations, next to `Mat`, not a
  replacement.** `Tensor<[r, c]>` and `Mat<r, c>` are the same array under two types (`of_mat`/`to_mat`, no copy; law
  `mat_numel`), the layers stay on `Mat` and bend-ml's fast products, and M6 keeps working on `Mat`. Porting the layers
  would change nothing they compute and lose nothing to keep.
- **One kernel for many operations.** Every tensor operation is a gather (`out[j] = f(x[m(j)])`) or a scatter
  (`g[m(j)] += x[j]`) over an index map: for each position, the position to read or write, from per-axis sizes and
  strides (stride 0 on a broadcast axis), or "the position with one axis taken out" for reductions. The gradient of a
  broadcast is a scatter over the same map as its forward gather; the gradient of a reduction is a gather.
- **Shape conditions as Bool functions.** Broadcasting (`bc_ok`), a window (`narrow_ok`), a join (`cat_ok`), a
  permutation (`is_perm`) are functions of the shapes; an operation asks for the proof that its condition is `True`,
  which the checker computes for literal shapes and a program checks once (`Bool.check`) where shapes read at run time
  enter. `reshape` asks for the equality of the two counts.
- **Storage.** One owner per array: every operation hands back what it reads (`MMul{a, b, c}` returns both operands with
  the product). No views or strides: a reshape that keeps the row-major order is free in principle (the same array under
  another type, with a `product` proof, as bend-ml's `Mat.reshape`), a transpose is a copy. `Array.clone` is the only
  copy, and the code calls it only where a value is needed twice (the output an activation saves, the input `Fork` gives
  to two layers).
- **Rows over arrays.** The row-wise layers (attention, RMSNorm, LayerNorm, softmax, log-softmax, RoPE, the embedding,
  cross-entropy, MSE and NLL) work on the matrix's own array a row at a time, by index, in loops that keep the order of operations of
  the list versions they replaced (M6), so the bits did not move. A backward pass keeps the input matrix (the norms) or a
  copy of the output (softmax, log-softmax). Lists remain for ids, labels and the scores of one query (`qrow`), the
  things the laws count. The first version turned each matrix into a list of rows; taking those shared lists apart was
  two thirds of a tiny-Llama step.
- **Dtypes.** F32 arithmetic. Bend has `U32` and `F32` words and no F64, so `torch/dtype.bend` (M11, 2026-10-18) packs
  BF16 and F16 two to a `U32` with PyTorch's rounding (bit for bit against `tensor.to(torch.bfloat16)`), stores int8 by
  rows with a scale for inference, offers BF16 storage with F32 compute and master weights (mixed precision), and a
  two-F32 accumulator for long sums (NOTES, M11).

## Autograd: typed forward/backward pairs

```python
type Layer<-P: Type, -X: Type, -Y: Type, -S: Type> is Type:
  Layer{fwd: P -> X -> Fwd<P, Y, S>, bwd: P -> S -> Y -> P -> Bwd<P, X>, step: Opt -> P -> P -> OptState<P> -> Step<P>,
        zeros: Unit -> P, dump: P -> PL<P>, load: P -> Array<F32> -> U32 -> PA<P>, store: P -> Array<F32> -> U32 -> PA<P>,
        count: Unit -> U32, init: Unit -> P}
```

(As in `torch/main.bend` since M9: an optimizer state per family, `OptState<P>`; weights loaded from and stored into one
flat `Array<F32>` at an offset; `count` a closure, so a composite does not build its children's records to count them.
`init` is a second closure of the same parameters' type, added later: it is what a model starts from, while `zeros`
stays the additive identity `Train.new` gives the gradient and `OptState.new` the moments, so the two cannot be confused
by a layer that wants a gain of 1 at the start.)

The alternatives:

| | What it is | In Bend 2 |
|---|---|---|
| **Typed pairs** (chosen) | each layer has a forward that returns its saved values `S` and a backward from `dY` to `dX` and `dP`; composition is code | The types of `dX` and `dP` are those of `X` and `P`, checked. What is saved is a visible record. No run-time graph. Needs the composition combinators. |
| Dynamic tape | the forward pass records operations on a list of nodes, the backward pass walks it | Nodes of different shapes need a dynamic tensor type, so shapes are checked at run time. A tape is first-order data, which makes laws about the sweep easy to state. |
| Pullback closures | each operation returns its result and a closure for its backward pass | Closures are affine: a value used twice needs an explicit copy, and a law cannot look inside a closure. |
| Forward mode (dual numbers) | each value carries its derivative along one direction | One forward pass per parameter: unusable for training. Good as an independent check. |

Typed pairs were the plan since 2026-10-05, and a first prototype of a linear layer showed a forward and backward pass
with no clone of the weights, the input or the gradient, matching PyTorch. What made them
general here is Bend's **templates**: a `Layer` record passed as `~l` is substituted at compile time, so
`Seq(~la, ~lb)` can call `la`'s and `lb`'s functions in both passes although each closure may run only once.

- **Composition.** `Seq` (pairs the parameters, saved values and optimizer state of its two layers; its backward runs
  the second layer's first), `Fork` (copies the input to two layers and sums their input gradients), `Both` (two layers
  on a pair), `Residual` (`Seq(Fork(Id, f), Add2)`). A Llama block is written with these, nothing model-specific.
- **Accumulation.** A backward pass adds into the gradient it receives (`P` typed), so repeated uses and two backward
  passes add up, as PyTorch's `.grad`; the optimizer step zeroes it.
- **What it does not do yet.** No graph built at run time, so control flow that depends on values is written in Bend
  around the layers, not recorded; no higher-order derivatives; no gradient checkpointing (a layer that recomputes its
  forward in its backward is possible, attention does it for its probabilities).

## Neural network API and training

- Layers: `Linear`, `LinearNB`, `Embedding`, `RMSNorm`, `LayerNorm`, `GroupNorm`, the activations, `Softmax`, `LogSoftmax`, `RoPE`, `RoPE2d`,
  `Attention`, `FullAttention`, `Conv1d`, `ConvTranspose1d`, `ConvTranspose1dNB`, `Conv2d`, `Conv2dNB`, `MaxPool2d`, `Tile`; losses `CrossEntropy`, `NLL`, `MSE`; optimizers SGD, momentum, Adam, AdamW, in PyTorch's order of
  operations.
- `Train.step(~model, ~loss, state, x, targets)` is the whole training step for any layer and any loss. The state
  holds the parameters, their gradient, `OptState<P>` (no buffers for SGD, one for momentum, two for Adam/AdamW), the
  configuration its steps use and `1 - b1^t`, `1 - b2^t` (carried as `q + c (1 - q)`, never as a power), which retain
  Adam's bias corrections. `Train.new` receives the configuration once, to allocate that state and to keep it;
  `Train.with_cfg` replaces it (a schedule). The configuration has one owner because two owners were a bug (#24): the
  step's argument used to win, so the learning rate given to `Train.new` did nothing. Each step checks the configuration
  against the buffers (`Opt.guard`, and its laws): one of another family, or that `OptCfg.ok` rejects, runs with NaN.
- **Gradient accumulation** (#36) splits `Train.step` in two: `Train.accumulate` stops after the backward pass, so the
  gradient keeps adding up, and `Train.flush` runs the optimizer step, zeroes the gradient and advances `t` once, as
  PyTorch's k `backward()` calls and one `optimizer.step()`. The 1/k of the mean over all rows goes into each
  micro-batch's loss before its backward pass (`LossOut.div`, PyTorch's `loss / k`) rather than into the layers, which
  would need a closure that scales a `P` in every layer and combinator.
- **A generic walk over the parameters.** `dump` gives every number of a layer's parameters in a fixed order and `load`
  overwrites them from one `Array<F32>` at an element offset; the combinators thread the array and next offset.
  `Layer.count` gives the serialized size, so `load.bend` checks the file length before loading. `Train.save` writes
  only the optimizer buffers in use (plus Adam's 1 - b1^t and 1 - b2^t); `load.bend`'s `train` restores them, with identical resumed bits.
- **Run-time dimensions.** `Seq.at` composes owned records by distributing each child closure to its matching composite
  closure; `Train.step_at` consumes a model once across the three passes. MNIST uses both for its command-line batch
  size and its last partial batch. The shape checks still apply, including a rejected run-time-size composition.
  The existing laws refer to the template combinators; the owned path is numerically tested.
- **A loading-only module.** `torch/load.bend` imports the temporary foreign binary reader; the main package and every
  law stay independent of it. Files are raw little-endian F32 in dump order. SGD checkpoints contain parameters only,
  momentum adds one buffer, Adam/AdamW add two and their 1 - b^t. Array writing remains an M10 task.
- **State that is not learned** lives in `P` too when it must survive a step: `Dropout`'s step counter is its parameter,
  incremented by the optimizer step and kept by checkpoints, so the mask is reproducible.
- **Shared parameters.** `Tie(first, mid, last)` runs `first` and `last` with one parameter and adds both gradients into
  one accumulator (tied embeddings).
- **Work nobody reads is skipped**: `LinearFirst` does not compute the gradient of a model's input.

## Verification

### What is proved, tested and trusted

| Claim | Kind | Where |
|---|---|---|
| Every operation gets operands of the right shapes; every gradient has the shape of its value | **types**, checked | every program; rejected examples in `tests/` |
| Attention's and RoPE's folded sizes are consistent (`n == b·t`, `w == kv·g·d`, `w == h·2·half`) | **proof at construction**, erased | `Attention`, `RoPE` |
| A linear layer's backward pass is the adjoint of its forward, for the input and the weights; two linear layers compose by the chain rule | **law** over the exact `Nat` model | `LAWS.bend`: `adjoint`, `weight_adjoint`, `adjoint_seq` |
| Attention gives probability 0 to later positions: the softmax of row i runs over exactly i + 1 positions, the count its own division loop reports (that the rest of the row keeps its zeros is read from the code, not proved) | **law** about the package's own `prow` and `psmc` | `causal` |
| Attention reads only keys 0..i for the query at position i (the loop that reads them builds i + 1 scores) | **law** about the package's own `qrow` | `causal_keys` |
| The backward pass sends no gradient to a key or value after the query's position: row i of G is computed over i + 1 positions | **law** about the package's own `grow` | `causal_grad` |
| Attention's products read only what a position can see: every number of row i of O and dQ sums i + 1 products, every number of key j's row of dK and dV sums t - j (on finite numbers the same bits as summing every key and row) | **law** about the package's own `trow0` and `tcol0` (the counts); **tested** cell by cell against the full sums (`pmul`, `pacc`) | `causal_pv`, `causal_kv`; `demo/triangle_probe.bend`, `make check-triangle` |
| Query head `j·g + i` belongs to key/value head `j`, through the function both passes of attention call and the columns both read | **law** about the package's `kv_of`, `head_cols` (and `Nat.div`) | `kv_of_group`, `gqa_head`, `kv_cols` |
| Attention's tree of sequences gives the sequential result at every depth and split | **law** about the package's `fpar`/`bpar` against `fleaf`/`bleaf` | `attn_par_fwd`, `attn_par_bwd` |
| FullAttention reads all t keys for every query, its softmax and its row of G run over all t positions, and its trees give the sequential result | **law** about the package's own `frow`, `fprow`, `fgrow` and `fpar_full`/`bpar_full` | `full_keys`, `full`, `full_grad`, `attn_par_fwd_full`, `attn_par_bwd_full` |
| `Seq`, `Fork`, `Both` and `Residual` compose backward passes correctly (chain rule, sum of input gradients, sides kept apart, skip connection plus layer) | **law** about the combinators' own code, on the `Nat` model's linear layers | `seq_chain`, `fork_sum`, `both_sum`, `residual` |
| Each layer's output and gradients equal PyTorch's within the tolerance | **tested**, 10 seeds, with IEEE edge cases for the activations | `reference/test_ops.py` |
| The optimizers equal `torch.optim` step by step | **tested** | `reference/test_mlp.py` |
| k micro-batches through `Train.accumulate` and one `Train.flush` equal PyTorch's accumulated step (`loss / k`, k backward passes, one optimizer step), and one step on the k·B rows up to the order of the sums; with k = 1 they give `Train.step`'s bits | **tested**: SGD, momentum, Adam, AdamW, AdamW with BF16 moments, 8 seeds, 8 mutants | `reference/test_accum.py` |
| The same over `fast.bend`'s and `gpu.bend`'s layers gives `main.bend`'s bits (five small models: LinearFirst, Linear, LinearNB, RMSNorm, SwiGLU, attention with RoPE, Residual, GroupNorm, Embedding; AdamW), k = 1 is `Train.step` and k = 4 one step on the four micro-batches | **tested** on the CPU threads; on the GPU exact for the model without an exponential, the others through CUDA's float `exp` only (`exp_cr`: 0); 4 mutants | `reference/accum_lanes.py` |
| A step runs under its configuration only when it is of the state's family and passes `OptCfg.ok`, and with NaN otherwise | **law** about the package's own `Opt.guard`, for every configuration and each kind of state | `guard_nomom`, `guard_onemom`, `guard_twomom`, `guard_packed` |
| The configuration given to `Train.new` is the one every step uses; `Train.with_cfg` changes it and keeps the moments; a checkpoint resumes under the configuration of the state it is read into | **tested** against `torch.optim.AdamW` (a sweep, a warmup, a mid-run change) and bit for bit (resume) | `reference/test_cfg.py` |
| An Adam configuration's `c1`, `c2` agree with its `b1`, `b2` (`OptCfg.ok`); a program stops on one that does not (`OptCfg.check`), and without the check every step refuses it, so every loss after the first is NaN | **tested** at run time (F32 is opaque to the checker, so it cannot be a law): 5,486 configurations, 5 mutants | `reference/test_infra.py` |
| MNIST and a two-layer Llama train like their PyTorch twins | **tested** | `test_mnist.py`, `test_tiny.py` |
| The F32 code computes the formulas of the `Nat` model | **tested only** | the same tests |
| `torch/fast.bend`'s layers (over bend-ml-tensor-fork, `@unsafe` `Array.fork`) give `main.bend`'s bits: the linear layers forward and backward, the optimizer step (SGD, momentum, AdamW), the element-wise layers (SiLU, Mul2, Residual's copies and sums), GroupNorm and Attention's forward pass | **tested**, bit for bit, at MNIST's, the tiny Llama's and splitting sizes, 1 and 16 threads and JavaScript; 18 mutants | `demo/fast_test.bend` (21 cases); `make laws` pins its defs outside the proofs |
| `torch/gpu.bend`'s linear layers (over bend-ml-tensor-gpu, one `!` call a product, `@unsafe` `Array.fork`) give `main.bend`'s bits | **tested**, bit for bit, forward and backward at MNIST's, the tiny Llama's and SmolLM2-135M's sizes, on the GPU and 1 and 16 CPU threads; MNIST and the tiny Llama trained on the GPU give `bench/bits.txt`'s outputs; 1 mutant (tensor-gpu's code is tested in bend-ml) | `demo/gpu_test.bend` (8 cases), `make gpu`; `make laws` pins its defs outside the proofs |
| `torch/gpu.bend`'s other layers and optimizer step (leaves in plain Bend over tensor-gpu's `run1`..`run4`) give `main.bend`'s bits | **tested** at SmolLM2-135M's sizes: exact with `+RTS --gpu off -RTS` on 1 and 16 threads; on the GPU exact except where CUDA's float `exp` is taken (SiLU up to 4 ulps, cross-entropy, attention, GELUErf's dX; accepted, debt in NOTES; exact with `exp_cr`); the block trained on the GPU against PyTorch; 34 mutants | `demo/gpu_layers_test.bend` (27 cases), `make gpu` |
| im2col's gathered matrix is `n·oh·ow` rows of `c·k·k` numbers, every one an image cell or 0 outside a padded window; with a 1 x 1 kernel, no padding and stride 1, `col2im` writes each cell back into the cell it came from; and for every kernel, stride and padding, slot `(ch, ky, kx)` of output position `(oy, ox)` is image cell `(oy·s + ky - p, ox·s + kx - p)`, channel `ch`, so the gather and the scatter name the same cell | **law** about the reference walk (`im2col_n`, `p_src`, `c2_go`); **tested** bit equality with the counter walk | `im2col_rows`, `conv_roundtrip`, `conv_roundtrip_ks`, `conv_roundtrip_window`; `make check-counter-walks` |
| `Conv2d` and `Conv2dNB` require `2p < k + hs` and `2p < k + ws`, so `cimg`'s `Nat.sub` never truncates either image side to 0 cells | **law** about `cimg`: under the height guard it is exact (`cimg + 2p = k + hs`) and positive; the same function covers the width; an invalid geometry is refused at compile time | `tests/bad_conv2d.bend`; `conv2d_cimg_h_exact`, `conv2d_cimg_h_pos` |
| `Tile` broadcasts each image's row over its `t` tokens (`Mat<b,c>` to `Mat<b·t,c>`) and its backward sums the `t` rows back into the image's row, so a per-image vector can modulate a per-token state without host staging | **tested** against PyTorch `repeat_interleave` and its autograd (`0.000e+00` forward and backward, and a last-row backward is off by `2.000e+00`), and against `F.interpolate(scale_factor=3, mode="nearest")` with the rows as time steps (`0.000e+00` both ways); on the GPU lane the same bits as `main.bend`, forward and backward (0 ulps on the RTX 4050 and on 1 and 16 CPU threads); **law** about its addressing (`tile_row`, `tile_sum`) | `reference/tile_check.py`; `demo/gpu_layers_test.bend` (cases 19, 20); `tile_row`, `tile_sum` |
| `Rewire` applies a caller-supplied `f` forward and `b` to the output gradient backward, with no parameters or saved state; `two_swap` is the pair involution `(a, (b, c))` to `(b, (a, c))` | **tested** exactly on three differently shaped matrices, forward and backward, in the native and JavaScript ops suites; the caller is responsible for making `b` the inverse of `f`, which the type does not check | `demo/ops_test.bend`; `reference/test_ops.py` |
| adaLN, the per-image modulation `LayerNorm(h)·m + sh` and the gated residual `h + g·f(h)`, is a composition of `Tile`, `Fork`, `Both`, `Seq`, `Id`, `Rewire`, `LayerNorm`, `Mul2` and `Add2`, with no layer of its own; `m = 1`, `sh = 0` gives `LayerNorm` | **tested** against PyTorch, the whole block with `g`, `m` and `sh` from three `Linear` layers of `silu(cond)`: y, the gradients of `h` and `cond`, and every parameter's (390 numbers, the worst 0.38 of the tolerance); the modulation at `m = 1`, `sh = 0` gives `LayerNorm`'s numbers, forward and backward | `reference/adaln_check.py` |
| InstanceNorm is `GroupNorm` with one channel per group, `GroupNorm(n, len, c, 1n, eps)` over rows of positions with the channels last, with no layer of its own | **tested** against PyTorch `F.instance_norm` and its autograd, with gain 1 and bias 0 (`affine=False`) and with a gain and a bias per channel (`affine=True`): y, dX and both parameter gradients (132 numbers, the worst 0.06 of the tolerance); one group of all the channels and the statistics of the whole batch are off by 0.57 and 0.47, so the check tells them apart | `reference/instancenorm_check.py` |
| AdaIN, `InstanceNorm(x)·m + sh` with a multiplier and a shift per sequence, is a composition of `Tile`, `Fork`, `Both`, `Seq`, `Id`, `Rewire`, `GroupNorm` (one channel per group), `Mul2` and `Add2`, with no layer of its own; `m = 1`, `sh = 0` gives InstanceNorm | **tested** against PyTorch, with `m` and `sh` given and with both from two `Linear` layers of a style vector: y, the gradients of `x` and the style, and every parameter's (406 numbers, the worst 0.16 of the tolerance); the same y against StyleTTS2's `AdaIN1d` written as it is, `(1 + gamma)·norm(x) + beta` (0.09 of the tolerance); the composition at `m = 1`, `sh = 0` gives `GroupNorm`'s numbers, forward and backward | `reference/adain_check.py` |
| `RoPE2d` rotates a head's first `2·half_y` numbers by the row's `y` and its last `2·half_x` by its `x`, so an image's two axes carry their own frequencies (row `r` of `b·th·tw`: `y = (r mod (th·tw))/tw`, `x = r mod tw`) | **tested** against a hand-built 2D rotation on a 2x2 grid with the head split 2+2, forward and backward, `1.192e-07` (tolerance `1e-6`); the two axes differ at the same distance, which a 1D rotation cannot do; and **law** about the addressing defs it calls (`rope2_yaddr`, `rope2_xaddr`, `rope2_yentry`, `rope2_xentry`): the two runs tile the head, and at `tw = 1`, `half_x = 0` the y run is `RoPE`; on the GPU lane the same bits as `main.bend`, forward and backward (0 ulps on the RTX 4050 and on 1 and 16 CPU threads) | `reference/rope2d_check.py`; `demo/gpu_layers_test.bend` (cases 21, 22); `rope2_partition`, `rope2_is_rope`, `rope2_is_rope_tab` |
| `Conv2dNB` is `Conv2d` without the bias: the same gather and scatter around `LinearNB`'s products, the weight alone as its parameters | **tested** against PyTorch `F.conv2d(..., bias=None)` and its autograd on three shapes (a padded border, an even and an odd strided surplus): y, dX and dW `0.000e+00`; on the GPU lane the same bits as `main.bend`, forward and backward (0 ulps on the RTX 4050 and on 1 and 16 CPU threads) | `reference/conv2dnb_check.py`; `demo/gpu_layers_test.bend` (case 23) |
| `MaxPool2d` gives each `k x k` window's maximum, and its backward adds each output's gradient to the cell its window chose, the first one of a tie, found again from the input | **tested** against PyTorch `F.max_pool2d(..., return_indices=True)` and its autograd: windows that tile, that overlap by one row and column, and that all overlap, over one and two images, a tie, and a window whose cells are all below `-1e38` (y and dX `0.000e+00`); on the GPU lane the same bits as `main.bend`, forward and backward, at four shapes (0 ulps on the RTX 4050 and on 1 and 16 CPU threads); **law** about the count formula `(h - k)/s + 1` and about the two spellings of the cell the backward writes, not about the write staying inside its window, which is the test's | `reference/maxpool_check.py`; `demo/gpu_layers_test.bend` (case 24); `mp_count`, `mp_scatter` |
| `ConvTranspose1d` expands each input row into a weighted patch, then sums overlapping patches within the requested output length. Backward gathers dY into patches for dX and dW; the optional output bias sums dY by channel. | **law**: the output length with its cropped borders restored is exactly the untrimmed span. **Tested**, not proved: forward, dX, accumulated dW and db, and an SGD step against PyTorch on dense, grouped, depthwise, dilated and single-cell shapes. | `convtranspose1d_length`; `reference/convtranspose1d_check.py`; `make check-convtranspose1d` and `make gpu-convtranspose1d`; `demo/gpu_layers_test.bend` (case 26) |
| `Conv1d` is a 1-D convolution with groups, stride, padding and dilation: `im2col1d` gathers each group's windows, one `Lin<cg·k, g·cog>` holds every group's weight and bias (PyTorch's `[C_out, C_in/groups, K]` and `[C_out]`), and `col2im1d` adds the patch gradient back into the sequence; the sizes are written as `t + 2p = eff_k + ts` with `eff_k = 1 + d·(k - 1)` and an erased proof of `2p < eff_k + ts`, so a sequence of no cells cannot be written | **tested** against PyTorch `F.conv1d` and its autograd on five shapes (a padded border, an odd strided surplus, a dilation, groups with stride and dilation, and depthwise with `k = 7`): y, dX, dW and db `0.000e+00`; on the GPU lane the same bits as `main.bend`, forward and backward, at a grouped, strided and dilated shape and a depthwise one (0 ulps on the RTX 4050 and on 1 and 16 CPU threads); **law** about the reference walk's gathered rows and the cell named by `p1_src` for each in-bounds slot, with the mask `p1_ok` giving the hypotheses; **tested** bit equality with the CPU counter walk; **laws** for the guard (the input length is exact and positive, the output length is `ts/s + 1`) | `reference/conv1d_check.py`; `demo/gpu_layers_test.bend` (case 25); `tests/bad_conv1d.bend`; `make check-counter-walks`; `im2col1d_rows`, `conv1d_roundtrip_window`, `conv1d_c1len_exact`, `conv1d_c1len_pos`, `conv1d_c1out_exact`, `conv1d_slot_decode`, `conv1d_kt_lt`, `conv1d_ok_pos_in`, `conv1d_ok_tx_in` |

| | The non-linear layers' gradient formulas | **tested only** | `test_ops.py` |
| Bend's checker and kernel, the translation to C, clang, the CPU | **trusted** | |

### Laws

The laws are in `LAWS.bend` and their proofs in `PROOF.bend`, at the root, the convention of the Bend guide: the law is
the specification a reader checks, the proof is the code that discharges it. `make laws` runs the checker, then
`--verdict` (Bend's kernel proved in Lean), and requires every program in `tests/` to be rejected with its expected error.

The linear laws are about `torch/spec.bend`, where vectors are lists of `Nat`: exact arithmetic, so the statement is the
algebra of the formulas (`dy·(W·x) == (Wᵀ·dy)·x`), with no rounding to reason about. F32 is opaque to the checker
(`F32.mul(3.0, 3.0)` does not reduce), so a law about F32 values can only treat the operations as uninterpreted; no
IEEE 754 property is claimed anywhere.

`scripts/mutate.py` changes the code and the specification on purpose (233 mutants) and checks that a gate fails. A
mutant that survives a gate is listed with the reason (today three: the whole-tensor sum's index map, which the
numbers miss by accident and a bounds check catches, and two equivalent mutants, the GPU cross-entropy's block size and
the packed AdamW's last block; since M8 the laws catch the two that used to slip past them, `kv_of` bypassed and a softmax over one
position too few).

## Numerical validation

- **Independent oracles.** The Python side (`reference/`) builds every model with PyTorch's own functions
  (`F.layer_norm`, `F.gelu(approximate="tanh")`, `torch.optim.AdamW`, ...); it never calls BendTorch, and the Bend
  programs never see a PyTorch result. Inputs and initial weights are written to files that both read.
- **Exact transport.** The Bend programs print each F32 as the decimal of its 32 bits, so nothing is lost between the
  two sides; the tests also count how many numbers are bit-identical.
- **One comparison policy for every test** (`reference/oracle.py`): `|bend - torch| <= 1e-6 + 1e-5·|torch|` element by
  element in float64; NaN matches NaN and an infinity matches the same infinity. On top of it, an **exact tier**: results
  that are a copy, a selection or one or two F32 operations in PyTorch's order (relu forward and backward, an embedding
  lookup, the gradients of MSE and NLL) must be the same bits, NaN included. Results whose order of additions or whose
  `exp`/`tanh` implementation differs from PyTorch's stay in the tolerance even when they happen to match today. The tolerance is never widened to make a
  test pass: when a comparison failed, the cause was found (relu's gradient at NaN) and the code fixed.
- **Trajectories.** Training is compared step by step for as long as the two runs are expected to stay together (50
  batches of MNIST, 20 steps of the Llama). Longer runs drift for a traced reason (NOTES.md, milestone 3); they are
  compared by statistics, and the drift is reported, not hidden.

## Execution and backends

- **Deterministic parallelism (Renan's call, 2026-10-16; not permanent).** Splitting work across threads never changes a
  bit of a result: blocks split rows, columns or heads, never the order of a sum, and the shape of every fork tree comes
  from the code and the sizes, not from the thread count. `make bits` (1 against 16 threads) and bend-ml's
  `tests/parseq.bend` (every split depth against depth 0) check it. A kernel that would need another order of sums to
  scale (split-k by thread count, reductions shaped by the core count, atomic adds on the GPU) is a decision for Renan,
  kernel by kernel, with its check moved from bits to the tolerance; a fixed split, the same at any thread count, keeps
  the rule.

- **CPU first.** Native code from Bend 2.0.40, clang. Products run in `2^par` parallel blocks (`par` is an argument of
  each linear layer; 8, 256 blocks, at SmolLM2's sizes, where 16 left the E-cores' blocks behind). In `torch/fast.bend`
  the optimizer step and the element-wise layers run in blocks of 16384 numbers from 131072 up, and the products pack
  their operands in blocks from 16384 cells up (bend-ml-tensor-fork); smaller work runs in one block, which is what the
  tiny Llama and MNIST get. Attention runs its sequences in parallel from 8 sequences. The norms, RoPE, softmax and
  the losses are sequential: RMSNorm and RoPE in blocks of rows gave the same bits and no measurable gain on a
  SmolLM2-sized block (NOTES, 2026-10-17).
- **GPU.** `torch/gpu.bend` (M12, 2026-10-18) runs every layer of a training step on CUDA through bend-ml-tensor-gpu's
  bangs, with plain-Bend leaves and no `@unsafe` of its own: the same bits as `main.bend` except CUDA's float `exp` in
  SiLU and softmax. The kernels sit behind the layer functions, so the GPU changed the kernels, not the protocol. It is
  slower than 16 CPU threads at the sizes trained here (`docs/limitations.md`), so the demos stay on `fast.bend`.
- **JavaScript.** `bend -o x.js` builds a program that runs sequentially under Bun (its file reads use `bun:ffi`, so not
  node). `make check-js` runs the test programs that way against the same oracles and compares the outputs of the
  training and generation programs with the native build's: the same bits (NOTES, 2026-10-16).

## Extensibility

A new layer is four functions and a constructor that builds the `Layer` record; a new optimizer is a constructor of
`Opt` and its per-element loop; a new loss is a function `Y -> T -> LossOut<Y>`. The tests follow one pattern: a section
in a Bend program that prints the results, and the same computation in PyTorch.
