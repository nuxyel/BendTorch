# Limitations

Everything I know BendTorch does not do, does worse than it could, or does differently from PyTorch, with the
measurement or the reason next to each. It is kept up to date as things are found; `NOTES.md` has the history.
Numbers marked "busy machine" were taken with other jobs running and are a first look, not a benchmark.

## What is proved, and what is not

- The laws (`LAWS.bend`, `PROOF.bend`, `torch/dtype.bend`) cover structure: shapes, composition, the backward formulas of
  the linear layers on an exact `Nat` model, the causal mask's count, head grouping, packing two 16-bit values a word.
  They do not cover F32 numbers. The link between the F32 code and the `Nat` model, the gradients of the non-linear
  layers, and every number are tested against PyTorch, not proved.
- A few steps inside proofs are read from the code, not proved: that the rest of an attention row keeps its zeros (the
  checker cannot follow writes into an array by index), the bit identities under the 16-bit packing (tested over all
  65,536 values).
- Trusted, not checked: Bend's checker and kernel, the translation to C or CUDA, clang, nvcc, the CPU and the GPU.

## Outside the proofs on purpose (`@unsafe` or foreign code)

- `torch/fast.bend` uses bend-ml-tensor-fork, and `torch/gpu.bend` uses bend-ml-tensor-gpu: both share arrays between
  parallel blocks through Base's `@unsafe` `Array.fork`/`Array.join`, which Bend's model does not describe. Nothing
  checks that two blocks never write the same cell; that is by construction, and the tests compare the bits with
  `main.bend`'s. No file with laws imports them; `make laws` pins the defs that reach `@unsafe` code.
- Loading weights uses bend-ml-binary-read, foreign C and JavaScript, because Bend 2.0.40 still reads files only as byte lists.
  It is temporary, and only loading code imports it.

## Numerics: where the results differ from PyTorch

- Every test compares with one tolerance, |bend - torch| <= 1e-6 + 1e-5 |torch| in float64 (`reference/oracle.py`),
  never widened to make a test pass. Training runs over many steps are judged against a float64 run instead, because
  rounding grows with every AdamW step in any F32 system, PyTorch's included.
- Sums run in a fixed order (a balanced tree for long reductions, partial sums of four in the products), so the bits are
  the same at any thread count, but they are not PyTorch's: a weight gradient summed over the batch in another order
  can differ by up to ~2 tolerances under heavy cancellation. The release-time corpus (`make corpus`) judges each number
  against float64 scaled by the size of the terms that produced it; under that rule every case passes.
- Long dot products: tensor-array's products keep four running partial sums, which lose small terms when k is very
  large (SmolLM2's head, 49,152 classes: the gradients were 1.8x further from float64 than PyTorch's float32). The
  linear layers' dX now uses the opt-in `matmul_precise` (k in blocks of 1024): 0.03x of PyTorch float32's error, for
  2.7% of a SmolLM2-135M step. The other products (the forward x·Wᵀ, dW) keep the plain four sums; none of them is that
  long in these models, but a model with a very wide input would meet it there.
- AdamW's `1 - b1` and `1 - b2` are given as constants next to the betas (`CAdamW{lr, b1, b2, eps, wd, c1, c2}`): F32
  cannot take `1 - 0.999` accurately, and with it computed the tiny Llama drifted from float64 38x as far as PyTorch over
  100 steps (0.50x with the constants). `OptCfg.check` stops a program whose `c1`, `c2` disagree with its betas, but
  only where the program calls it; `Train.new` cannot stop a pure computation, so without the call a wrong configuration
  shows up as NaN losses from the second step. The same holds for a configuration given to `Train.with_cfg` and for one
  of another family than the state's buffers: the step is refused with NaN, not stopped, and the NaN cannot say which
  field disagreed; a change of kind shows up only as NaN at the next step (#27). Adam/AdamW checkpoints written
  before 2026-10-18 cannot be resumed.
- Edge cases accepted for now, to be compared later:
  - attention gives a number where PyTorch gives NaN at a position that cannot see an infinity or a NaN in V or K:
    PyTorch multiplies the masked probability (or gradient) 0 by it. Since 2026-11-08 the causal products sum only the
    positions a row can see (#28), so this holds for the output and dQ too, not only for dQ through the softmax's
    backward pass; on finite numbers nothing changed, bit for bit;
  - RMSNorm's dX and LayerNorm's output and dX stay finite where the squares overflow F32, where PyTorch gives NaN.
  - `MaxPool2d` gives a number for a window holding a NaN: its scan compares with strict `>` and skips the NaN,
    while PyTorch's `max_pool2d` returns NaN for that window. Matching PyTorch would need NaN propagation in
    the scan, not a one-line change; recorded here instead.
- Cross-entropy is log-softmax as PyTorch computes it since 2026-10-18; before, it took log(max(p, 1e-12)) and a row's
  loss stopped at 27.63 where PyTorch's kept growing (the gradient was right).
- On the GPU, CUDA takes the float overload of `exp`, whose last bit differs from the host's on some inputs: SiLU
  differs by up to 2 ulps in its output and 4 in its gradient, the cross-entropy by up to 4, and attention by up to
  176,128 ulps on cells near zero (about 1e-7 of each output's largest value; 7,680 at small sizes). Until 2026-10-21 the test ran attention's
  bangs on the CPU threads and read 0; it now runs each case alone on the device. Accepted because of that cause:
  `make gpu` also builds the cases with `exp_cr` (the host's exponential bits in plain Bend, a test-only file) in place
  of `F32.exp`, and then every case gives the CPU's bits on the device.
- BF16 and F16 conversions are bit-exact against this machine's PyTorch 2.14.1 CPU kernel, which turns every NaN into
  0xFFFF in BF16; PyTorch's scalar code or another backend may encode NaN otherwise.

## Speed

- On the CPU, BendTorch is slower than PyTorch wherever matrix products dominate: 5.5x on MNIST, 6.5x (one thread) and
  3.4x (16 threads) on a SmolLM2-135M-sized block, about 6x on SmolLM2-135M itself (idle machine, 2026-10-18). Every
  number, against eleven systems, is in [`BENCHMARK.md`](../BENCHMARK.md).
- A SmolLM2-135M step is 3.4x faster on 16 threads than on one (idle machine, 2026-10-21). Until then it stopped at
  about 6 threads, because attention ran its 2 sequences one after the other; it now runs them in parallel. Inside a
  sequence the heads still run one after another.
- SmolLM2-135M's generation has a key/value cache (`genkv`, `drawkv` in `demo/smol.bend`), a demo mode and not a
  `torch/` API: about 80 ms a token on 16 threads at every window, against 783 ms without it at 128 positions. A cached
  step's products run on one thread each, except the output layer (one thread gives 7.9 s for 60 tokens, 16 give 5.6
  s). The tiny Llama's generation has none: its window slides from the first character, so nothing can be reused.
- The CPU builds use SSE only (4 numbers an instruction): `bend -o` calls `clang -O3` without a target, and Bend
  2.0.40, like 2.0.39, takes no compiler flags. Built for this machine (`-march=native`, with `bend X.bend -o x.c` and
  clang by hand), a SmolLM2-135M step is 12.5% faster on one thread and 6.8% on 16, with the same bits (idle machine, 3
  alternated rounds, 2026-10-20); I keep the default build so that the numbers are what anyone gets from `bend`.
- On the GPU (RTX 4050 Laptop), BendTorch is slower than on 16 CPU threads at every size I train. A SmolLM2-135M-sized
  block: 703 ms for 3 steps on the GPU against 416 on 16 CPU threads (idle machine). Where the GPU time goes, from one
  step profiled with nsys on a busy machine (about 460 ms in all, so not the idle average above): about 160 ms filling
  new arrays (Bend's `Array.new` on the device fills its block in one loop on one lane, ~4.6 ns a cell), about 140 ms of
  the work itself, and about 140 ms between bangs (62 gaps of 2.3 ms each there, 0.55 ms on a quieter machine). The work
  alone is already below the CPU's step; the rest is the runtime. The measurements are in
  bendlang/bend#1776 (the error poll) and #1780 (the leaf order).
- SmolLM2-135M itself trains on the GPU (`make smol-gpu` passes, 3.3 GB of the 6 GB), and is slower there too: 400
  fine-tuning steps with the held-out evaluations took 68 min on the GPU against 36 min on 16 CPU threads (one run each,
  2026-10-20); both pass the fine-tuning check against PyTorch. Alternated on an idle machine, 3 steps take 27.6 s on the
  GPU against 15.1 s on 16 CPU threads (1.82x, 3 rounds, 2026-10-20). Since 2026-10-21 the embedding and the
  cross-entropy run on the device too, and attention is written as one bang a cell: 20.9 s for those 3 steps (idle
  machine), against 12.3 s on 16 CPU threads after attention's thread fix. About half of attention's device time is
  still the runtime filling new arrays on one lane, and much of a step is allocating the training state before the
  first bang.
- Every bang has a fixed cost of about 0.3-1.4 ms, so small products are faster on the CPU.
- The precise product on the GPU runs one bang per block of 1024 steps (tensor-gpu 0.1.2.1), so products with
  k > 1024 pay one more bang each per block: in the SmolLM2-sized block about 1% of a step.
- The leaves of a bang run in a run-time order inside each group of 128 lanes, so loads are not fully coalesced (16
  sectors a request where 4 is possible).
- Keeping tensor-array's four partial sums (for its exact bits) costs registers on the GPU: a one-sum kernel was 2.3x
  faster with other bits.

## Memory

- An array is one block of a power of two cells, so a 2560 x 960 matrix takes a 4,194,304-cell block for 2,457,600
  numbers (1.71x); at whole-model sizes the overhead is 1.24x (135M) to 1.58x (360M).
- SmolLM2-1.7B trains on a 32 GB machine, with most of it. AdamW's state is 26.0 GiB in F32, plus about 8 GiB of
  activations. BF16 storage gives BF16's numbers, not its memory (the values sit in F32 arrays), except for the
  optimizer: `CAdamWBF16` packs m and v two a word, which brings the state to 19.5 GiB, at a measured cost in v's
  accuracy (`torch/README.md`). One AdamW step with both packed fits in 22.6 GB (from zero weights, 2026-10-21). The
  weights load from the BF16 `model.safetensors` piece by piece, a layer at a time, so no array of the whole model is
  made: the loss from the real weights peaks at 10.1 GB, and two AdamW steps from the real weights at 24.1 GB, in
  42 s a step on 16 threads against PyTorch's 13.3 s with the same BF16 moments (idle machine, 3 alternated rounds,
  2026-10-24). Both losses are within the tolerance of that PyTorch twin's; the second step has no float64
  reference, which does not fit in memory. So it trains here, but with most of the machine's memory.
- Offsets and sizes are 64-bit (two U32s), so files past 4 GiB (1.7B's F32 weights, a 360M AdamW checkpoint) are read;
  the reader takes up to 2^32 - 1 numbers a file.

- `RoPE2d` (`main.bend`, BendTorch#18) rotates a head's first `2·half_y` numbers by the row's `y` and its last
  `2·half_x` by its `x`, so an image's two axes carry their own frequencies: row `r` of `b·th·tw` gives
  `y = (r mod (th·tw))/tw`, `x = r mod tw`. `RoPE` is untouched. Tested at one shape against a hand-built 2D rotation
  (`reference/rope2d_check.py`: a 2x2 grid, head split 2+2, forward and backward, `1.192e-07` at a tolerance of
  `1e-6`); its three laws are stated over the addressing defs in `main.bend` (`rope2_yaddr`, `rope2_xaddr`,
  `rope2_yentry`, `rope2_xentry`, which the layer's `U32` code calls through `U32.from_nat`), so there is no
  comparison, no pick and no `U32` arithmetic left in the addressing. The float claims (identity at `(0,0)`; `(y,x)`
  then `(-y,-x)`) remain tests: a law cannot compare `F32`. On the GPU (`gpu.bend`) both passes give `main.bend`'s bits
  (`demo/gpu_layers_test.bend`, cases 21 and 22) because the angle tables are built on the host, as `RoPE`'s are:
  CUDA's float `cos` and `sin` round 1 ulp away from the host's on 6 to 20% of a table's entries.

- The layers work on matrices: a tensor is a `Mat<r, c>`, with batches and heads folded into rows and columns.
- Convolution is `Conv2d`, `im2col` then `Linear`'s three products, in `main.bend` and, with the gather and scatter as
  bangs, in `gpu.bend`: the patch matrix is `n·oh·ow` rows of `c·k·k`, the parameters are `Lin<c·k·k, co>`, so the
  optimizer, the checkpoint code and the layer plumbing serve it unchanged. The image is written as the kernel plus a
  surplus (`h + 2p = k + hs`), with erased guards `2p < k + hs` and `2p < k + ws` that keep both sides positive. The round
  trip is a law at any kernel, stride and padding, cell by cell: `conv_roundtrip_window` says slot `(ch, ky, kx)` of
  output position `(oy, ox)` is image cell `(oy·s + ky - p, ox·s + kx - p)`, channel `ch`, and the same numbers are
  still compared with PyTorch at three shapes (`reference/conv2d_check.py`). Still owed is the adjoint law
  ([#29](https://github.com/nuxyel/BendTorch/issues/29)): `col2im` is the gather's transpose, so `dy·im2col(x) =
  col2im(dy)·x`. It cannot be proved about the code as it stands — `col2im` accumulates into an array by index, and
  the checker cannot follow writes into an array by index (the same limit `causal`'s law records) — so it waits on
  `ASet.Apart` over `Array.new`'s tree, and on the four `U32` facts of nuxyel/bend-ml#26, which lets
  the accumulation be stated about the code rather than about a model of it. That is the work #29 carries.
- `GroupNorm` is in all three lanes: `main.bend`, `fast.bend` and `gpu.bend`.
- No `.pt` loading: weights come from a flat binary file in the twins' layout or from a `model.safetensors`
  (`torch/load.bend`, through the temporary foreign reader).
- The exact GELU (`GELUErf`) is in `main.bend` and `gpu.bend`, not in `fast.bend` (which has no GELU of either form).
  On the GPU its forward pass gives `main.bend`'s bits; its gradient takes CUDA's float `exp` and differs by up to 113
  ulps on the test's inputs (`make gpu`'s `exp_cr` check gives 0 there).
- `Tile` (a per-image row broadcast) is in `main.bend` and `gpu.bend`, not in `fast.bend`. On the GPU both passes give
  `main.bend`'s bits (`demo/gpu_layers_test.bend`, cases 19 and 20), and the CPU lane's numbers are
  `reference/tile_check.py`'s.
- adaLN (#19) has no layer: `demo/adaln_probe.bend` composes it from `Tile`, `LayerNorm`, `Fork`, `Both`, `Rewire`,
  `Mul2` and `Add2`. `Rewire` regroups a pair's parts with a caller-supplied forward and inverse backward; nothing
  checks that the backward is the inverse. A column split is still missing, so `g`, `m` and `sh` come from three
  `Linear` layers instead of one `Linear` of width `3c` cut in three. DiT's `1 + scale` is written as `m`,
  with the 1 folded into its `Linear`'s bias. The CPU lane only: `fast.bend` has no `Tile`, and the probe was not run
  through `gpu.bend`'s layers.
- InstanceNorm (#43) has no layer: it is `GroupNorm` with one channel per group, `GroupNorm(n, len, c, 1n, eps)`
  (`demo/instancenorm_probe.bend`, against `F.instance_norm`). Its gain and bias stay parameters: at 1 and 0 the numbers
  are `affine=False`'s, but a training step moves them, and the package has no combinator that holds a layer's
  parameters still. No running statistics (`track_running_stats`).
- AdaIN (#43) has no layer either: `demo/adain_probe.bend` composes it as adaLN is composed, with that `GroupNorm` in
  `LayerNorm`'s place and `Rewire` for the regrouping. A column split is still missing: two `Linear` layers stand in
  for `AdaIN1d`'s one of width `2c` cut in two. `AdaIN1d`'s `1 + gamma` is written as `m`, with the 1 in its
  `Linear`'s bias. The CPU lane only, and the probe's sequences have one length: a length that changes with the data
  is not a type this package has.
- `Conv2dNB` (`Conv2d` without the bias, #39) is in `main.bend` and `gpu.bend`, as `Conv2d` is. On the GPU both passes
  give `main.bend`'s bits (`demo/gpu_layers_test.bend`, case 23), and the CPU lane's numbers are
  `reference/conv2dnb_check.py`'s.
- `MaxPool2d` (#42) is in `main.bend` and `gpu.bend`, not in `fast.bend`. On the GPU both passes give `main.bend`'s
  bits (`demo/gpu_layers_test.bend`, case 24), and the CPU lane's numbers are `reference/maxpool_check.py`'s. One square
  kernel, no padding and no dilation. Like `Conv2d`, its geometry is guarded by construction: the caller passes the
  image as the kernel plus a surplus (`MaxPool2d(n, c, h-k, w-k, k, s-1)`), so a kernel bigger than its image is not
  writable, and the stride is passed minus one, so zero is not writable either (#44). A kernel of 0 still is:
  `MaxPool2d(1n, 1n, 2n, 2n, 0n, 0n)` type-checks and gives nine cells of 0.0 from a 2 x 2 image, where PyTorch refuses
  the kernel. The law `mp_count` is about the formula `(h - k)/s + 1`, not about the def `mp_oh` that computes it.
- `Conv1d` (#45, by @tryingET) is in `main.bend` and `gpu.bend`, not in `fast.bend`. On the GPU both passes give
  `main.bend`'s bits (`demo/gpu_layers_test.bend`, case 25), and the CPU lane's numbers are `reference/conv1d_check.py`'s.
  Its sizes carry an erased proof of `2p < eff_k + ts`, so a padding that would leave a sequence of no cells is refused
  when the program is checked (`tests/bad_conv1d.bend`). `Conv2d` and `Conv2dNB` now carry the matching 2-D
  guards, `2p < k + hs` and `2p < k + ws`, so neither image side can truncate to 0 cells (#46,
  `tests/bad_conv2d.bend`). Callers pass `{==}, {==}` after the existing arguments.
- `ConvTranspose1d` and `ConvTranspose1dNB` train F32 sequences in `main.bend` and `gpu.bend`, not `fast.bend`.
  The batch, both channels per group and both sequence lengths must be nonempty. Kernel, stride, dilation, symmetric
  padding and right `output_padding` are fixed by the constructor; no runtime `output_size` argument. The GPU lane
  runs the grouped products and window operations on device; output bias addition and its column sum use the shared
  matrix operations. `make gpu-convtranspose1d` checks the numbers on CUDA; it is not a throughput benchmark. Both
  passes and the gradient give `main.bend`'s bits on the GPU and on 1 and 16 CPU threads (`demo/gpu_layers_test.bend`,
  case 26: the bias form at stride 4, dilation 2 and output_padding 3, and the grouped form without it).
- Gradient accumulation (`Train.accumulate`, `Train.flush`, #36) relies on every backward pass adding into the
  gradient it receives, the layer protocol. It is tested against PyTorch on a 7-6-3 MLP (`reference/test_accum.py`),
  and over the three lanes on five small models (`demo/accum_lanes.bend`: LinearFirst, Linear, LinearNB, RMSNorm,
  SwiGLU, attention with RoPE, Residual, GroupNorm, Embedding, MSE and cross-entropy, AdamW only): `fast.bend`'s and
  `gpu.bend`'s layers give `main.bend`'s bits on the CPU threads. On the GPU the models with an exponential (SiLU,
  softmax, cross-entropy) differ by up to 468 ulps after two steps, all through CUDA's float `exp` (`exp_cr` gives 0);
  the one without is exact. Not in it: `gpu.bend`'s `Conv2d`, `GELUErf` and `FullAttention`, AdamW with packed BF16
  moments, and SGD and momentum on those two lanes.
- `LossOut.div`, the 1/k of each micro-batch's loss, takes a matrix output (`LossOut<Mat<n, c>>`); a loss over another
  output type divides its own gradient. After a flush, the state's `loss` is the last micro-batch's (divided by k), not
  the step's: a loop that reports the step's loss adds up the k it saw.
- A checkpoint holds the parameters and the optimizer's moments, not the gradient: one written between two
  `Train.accumulate` calls loses the micro-batches summed so far, so a resumed run starts that step's micro-batches
  again.
- int8 is for inference only (weights quantized by rows, activations in F32).
- Mixed precision is BF16 storage with F32 arithmetic and F32 master weights, measured on the tiny Llama only. It
  costs time: 200 steps take 180 ms against 160 in F32 on one thread and 330 against 220 on 16
  (idle machine, whole-program wall time at 10 ms resolution, medians of 5 rounds).
- One GPU, CUDA only: Bend also builds for Metal on macOS, which I have not tested; no multi-GPU, no ROCm.

## Machine and versions

- Measured on one laptop: Core Ultra 7 155H, 32 GB, RTX 4050 Laptop 6 GB; PyTorch 2.14.1; Bend 2.0.37 for the numbers
  dated up to 2026-10-21, 2.0.39 for those from 2026-10-24 to 2026-11-05, and 2.0.40, the pinned version, for those
  since 2026-11-07. Numbers on other machines will differ; the bits on the CPU should not.
