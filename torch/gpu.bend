# BendTorch's layers with their work on the GPU (bend-ml-tensor-gpu): the same layers, types and bits as
# torch/main.bend's and torch/fast.bend's.
#
#   import ../torch/main.bend as T
#   import ../torch/gpu.bend as F
#   F.LinearFirstF(100n, 784n, 128n, 4n)     # this layer's products and optimizer step run as bangs
#
# Every layer here runs its work as bangs (one `!` call each), which run on the GPU in a binary built with CUDA and on
# the CPU threads otherwise:
# - LinearF, LinearFirstF and LinearNBF: their three products (x·Wᵀ, dY·W, dYᵀ·X added into dW) from tensor-gpu, and
#   their optimizer step.
# - SiLU, GELUErf, Mul2, Add2, Residual, Mat.dup and Mat.sum2: their element-wise loops.
# - RMSNorm, RoPE, RoPE2d and Attention (main.bend's names; fast.bend's are main.bend's, on the CPU).
# - im2col, col2im and Conv2d: the gather and its scatter as cell bangs, then the linear layer's three products.
# - im2col1d, col2im1d, c1_fwd, c1_bwd and Conv1d: 1D gather/scatter and grouped forward/backward as cell bangs.
# - Tile: its broadcast and the sum of its rows as cell bangs.
# - MaxPool2d: its windows' maxima, and the sum of the gradients each input cell receives, as cell bangs.
# - MSE, CrossEntropy and Embedding (its rows, its gradient and its step), so that a training step's work, the loss
#   included, stays on the device; the host reads back a few numbers a row for the loss.
# The names are fast.bend's, so a program switches by its import line alone (the Makefile builds the GPU demos so).
#
# Each bang is one of tensor-gpu's run1..run4 (outputs in place) or run1_new..run4_new (outputs made on the device):
# a tree of leaves, every node sharing the arrays. The code of a leaf is below, in plain Bend, and computes each number
# with main.bend's own expression or row code (rmsf_row, ssq, rmsb_dot, rope_one, dot0, psmc, g_set2, adam_m..), so the bits
# are main.bend's, except where an exponential is taken on the device (SiLU, GELUErf's gradient, attention's softmax,
# cross-entropy): CUDA takes the float overload of exp there and its last bit can differ from the host's (the known
# limit of bendlang/bend#1305); 1 ulp is accepted there, my decision of 2026-10-18 (tests: demo/gpu_test.bend
# and demo/gpu_layers_test.bend). Sizes, depths and capacities are
# computed on the host and passed in. The arrays stay on the device from one bang to the next as long as the host only
# passes their handles; a bang that follows the host's parallel lets in one evaluation runs on the CPU threads.
# A sum whose order fixes the bits (a row's softmax, a row's squares) is a row bang: a leaf a row, a tail loop along
# it. Everything else is a cell bang: a leaf takes cells t, t + l, .., each one number (a dot product, or one
# expression of a row's sums), so a bang has as many independent pieces of work as the output has numbers.
#
# Outside the proofs, on purpose, like fast.bend: tensor-gpu shares arrays between the leaves of a bang through Base's
# @unsafe Array.fork, so `bend` names the defs below that reach it, and no file with laws imports this one (`make laws`
# checks both). This file writes no @unsafe of its own. All of it is Bend.

import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import bend-ml-tensor-gpu@0.1.5.2/main.bend as TG
import ./main.bend as T

# ---- Linear: y = x·Wᵀ + b ----

def lin_fwd(+n: Nat, +i: Nat, +o: Nat, p: T.Lin<i, o>, x: TA.Mat<n, i>) -> T.Fwd<T.Lin<i, o>, TA.Mat<n, o>, TA.Mat<n, i>>:
  match p:
    case T.Lin{w, b}:
      T.lin_f2(n, i, o, b, TG.matmul_nt(n, i, o, 0n, x, w))

def lin_b2(+n: Nat, +i: Nat, +o: Nat, b: TA.Mat<1n, o>, x: TA.Mat<n, i>, g: T.Lin<i, o>, r: TA.MMul<n, o, i>) -> T.Bwd<T.Lin<i, o>, TA.Mat<n, i>>:
  match g r:
    case T.Lin{gw, gb} TA.MMul{dy, w, dx}:
      T.lin_b3(n, i, o, w, b, dx, gb, TG.matmul_tn_acc(o, n, i, 0n, dy, x, gw))

def lin_bwd(+n: Nat, +i: Nat, +o: Nat, p: T.Lin<i, o>, x: TA.Mat<n, i>, dy: TA.Mat<n, o>, g: T.Lin<i, o>) -> T.Bwd<T.Lin<i, o>, TA.Mat<n, i>>:
  match p:
    case T.Lin{w, b}:
      lin_b2(n, i, o, b, x, g, TG.matmul_precise(n, o, i, 0n, dy, w))

# =====================================================================================================
# The leaves' shared pieces. A leaf gets its index t among l leaves, a record of scalars and four input arrays, and
# returns its outputs; an input it does not use is tensor-gpu's none(Unit{}). Element-wise leaves take the cells t,
# t + l, .. (TG.share), so neighbouring lanes read neighbouring cells; row and column leaves take one row or column
# each and leave their outputs unchanged past the last one.
# =====================================================================================================

type EN is Data:
  EN{n: U32}

def nn(u: Unit) -> Array<F32>:
  TG.none(u)

# out[i] = f(x[i]) for the leaf's cells
def ew1_loop(~f: @+a: F32 -> F32, k: Nat, +i: U32, +l: U32, o: Array<F32>, r: Array<F32> & F32) -> Array<F32>:
  match k r:
    case 0n Tuple{a, +x}: o
    case 1n+q Tuple{a, +x}: ew1_loop(~f, q, (i + l : U32), l, Array.set(F32, o, i, f(x)), Array.get(F32, a, (i + l : U32)))

def ew1(~f: @+a: F32 -> F32, +t: U32, +l: U32, +e: EN, x: Array<F32>, o: Array<F32>) -> Array<F32>:
  match e:
    case EN{+n}: ew1_loop(~f, TG.share(t, n, l), t, l, o, Array.get(F32, x, t))

# out[i] = f(x[i], y[i]) for the leaf's cells
def ew2_loop(~f: @+a: F32 -> @+b: F32 -> F32, k: Nat, +i: U32, +l: U32, o: Array<F32>, ra: Array<F32> & F32, rb: Array<F32> & F32) -> Array<F32>:
  match k ra rb:
    case 0n Tuple{a, +x} Tuple{b, +y}: o
    case 1n+q Tuple{a, +x} Tuple{b, +y}: ew2_loop(~f, q, (i + l : U32), l, Array.set(F32, o, i, f(x, y)), Array.get(F32, a, (i + l : U32)), Array.get(F32, b, (i + l : U32)))

def ew2(~f: @+a: F32 -> @+b: F32 -> F32, +t: U32, +l: U32, +e: EN, x: Array<F32>, y: Array<F32>, o: Array<F32>) -> Array<F32>:
  match e:
    case EN{+n}: ew2_loop(~f, TG.share(t, n, l), t, l, o, Array.get(F32, x, t), Array.get(F32, y, t))

# o[i] = f(o[i], y[i]) for the leaf's cells, in place (o's old value is the first argument)
def ewi_loop(~f: @+a: F32 -> @+b: F32 -> F32, k: Nat, +i: U32, +l: U32, ro: Array<F32> & F32, ry: Array<F32> & F32) -> Array<F32>:
  match k ro ry:
    case 0n Tuple{o, +x} Tuple{y, +v}: o
    case 1n+q Tuple{o, +x} Tuple{y, +v}: ewi_loop(~f, q, (i + l : U32), l, Array.get(F32, Array.set(F32, o, i, f(x, v)), (i + l : U32)), Array.get(F32, y, (i + l : U32)))

def ewi(~f: @+a: F32 -> @+b: F32 -> F32, +t: U32, +l: U32, +e: EN, o: Array<F32>, y: Array<F32>) -> Array<F32>:
  match e:
    case EN{+n}: ewi_loop(~f, TG.share(t, n, l), t, l, Array.get(F32, o, t), Array.get(F32, y, t))

def f32_id(+x: F32) -> F32:
  x

def lf_copy(+t: U32, +l: U32, +e: EN, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  ew1(~f32_id, t, l, e, x1, o)

def lf_silu(+t: U32, +l: U32, +e: EN, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  ew1(~T.silu_v, t, l, e, x1, o)

# o = dy, written in place, x1 = x: main.bend's silu_d(dy, x)
def lf_silud(+t: U32, +l: U32, +e: EN, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  ewi(~T.silu_d, t, l, e, o, x1)

# GELUErf: main.bend's gelu_erf_v(x), and gelu_erf_d(dy, x) with o = dy written in place, x1 = x
def lf_gelue(+t: U32, +l: U32, +e: EN, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  ew1(~T.gelu_erf_v, t, l, e, x1, o)

def lf_gelued(+t: U32, +l: U32, +e: EN, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  ewi(~T.gelu_erf_d, t, l, e, o, x1)

# o = a, written in place, x1 = b: a + b
def lf_add(+t: U32, +l: U32, +e: EN, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  ewi(~T.f32_add, t, l, e, o, x1)

def lf_mul(+t: U32, +l: U32, +e: EN, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  ew2(~T.f32_mul, t, l, e, x1, x2, o)

# x1 = dy; the saved a and b, written in place: a becomes db = dy * a and b becomes da = dy * b, in one bang
def mulb_loop(k: Nat, +i: U32, +l: U32, rd: Array<F32> & F32, ra: Array<F32> & F32, rb: Array<F32> & F32) -> TG.O2:
  match k rd ra rb:
    case 0n Tuple{d, +x} Tuple{a, +y} Tuple{b, +z}: TG.O2{a, b}
    case 1n+q Tuple{d, +x} Tuple{a, +y} Tuple{b, +z}:
      +u = (i + l : U32)
      mulb_loop(q, u, l, Array.get(F32, d, u), Array.get(F32, Array.set(F32, a, i, (x * y : F32)), u), Array.get(F32, Array.set(F32, b, i, (x * z : F32)), u))

def lf_mulb(+t: U32, +l: U32, +e: EN, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match e o:
    case EN{+n} TG.O2{a, b}: mulb_loop(TG.share(t, n, l), t, l, Array.get(F32, x1, t), Array.get(F32, a, t), Array.get(F32, b, t))

def en(+cnt: Nat) -> EN:
  EN{U32.from_nat(cnt)}

def r1_a(r: TG.R1) -> Array<F32>:
  match r:
    case TG.R1{x1, x2, x3, x4, a}: a

# ---- element-wise layers ----

def dup_fin(-r: Nat, -c: Nat, q: TG.R1) -> T.Two<TA.Mat<r, c>, TA.Mat<r, c>>:
  match q:
    case TG.R1{x1, x2, x3, x4, a}: T.Two{TA.Mat{x1}, TA.Mat{a}}

# two copies of a matrix, the second made on the device
def Mat.dup(+r: Nat, +c: Nat, m: TA.Mat<r, c>) -> T.Two<TA.Mat<r, c>, TA.Mat<r, c>>:
  match m:
    case TA.Mat{a}: dup_fin(r, c, TG.run1_new(~EN, ~lf_copy, TG.depth(Nat.mul(r, c)), en(Nat.mul(r, c)), a, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(r, c))))

# a + b, as main.bend's Mat.sum2 adds each cell, written over a (both are consumed)
def Mat.sum2(+r: Nat, +c: Nat, a: TA.Mat<r, c>, b: TA.Mat<r, c>) -> TA.Mat<r, c>:
  match a b:
    case TA.Mat{x} TA.Mat{y}: TA.Mat{r1_a(TG.run1(~EN, ~lf_add, TG.depth(Nat.mul(r, c)), en(Nat.mul(r, c)), y, nn(Unit{}), nn(Unit{}), nn(Unit{}), x))}

def silu_f2(-n: Nat, -c: Nat, q: TG.R1) -> T.Fwd<Unit, TA.Mat<n, c>, TA.Mat<n, c>>:
  match q:
    case TG.R1{x1, x2, x3, x4, a}: T.Fwd{Unit{}, TA.Mat{a}, TA.Mat{x1}}

def silu_f(+n: Nat, +c: Nat, x: TA.Mat<n, c>) -> T.Fwd<Unit, TA.Mat<n, c>, TA.Mat<n, c>>:
  match x:
    case TA.Mat{a}: silu_f2(n, c, TG.run1_new(~EN, ~lf_silu, TG.depth(Nat.mul(n, c)), en(Nat.mul(n, c)), a, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(n, c))))

def silu_b(+n: Nat, +c: Nat, s: TA.Mat<n, c>, dy: TA.Mat<n, c>) -> T.Bwd<Unit, TA.Mat<n, c>>:
  match s dy:
    case TA.Mat{x} TA.Mat{d}: T.Bwd{Unit{}, TA.Mat{r1_a(TG.run1(~EN, ~lf_silud, TG.depth(Nat.mul(n, c)), en(Nat.mul(n, c)), x, nn(Unit{}), nn(Unit{}), nn(Unit{}), d))}, Unit{}}

# SiLU: y = silu(x), the input saved; dx = silu'(x) * dy
def SiLU(+n: Nat, +c: Nat) -> T.Layer<Unit, TA.Mat<n, c>, TA.Mat<n, c>, TA.Mat<n, c>>:
  T.Layer{p => x => silu_f(n, c, x), p => s => dy => g => silu_b(n, c, s, dy), op => p => g => st => T.no_step(Unit, op, p, g, st), u => Unit{}, p => T.PL{p, Nil{}}, p => xs => off => T.PA{p, xs, off}, p => xs => off => T.PA{p, xs, off}, u => 0, u => Unit{}}

def gelue_f(+n: Nat, +c: Nat, x: TA.Mat<n, c>) -> T.Fwd<Unit, TA.Mat<n, c>, TA.Mat<n, c>>:
  match x:
    case TA.Mat{a}: silu_f2(n, c, TG.run1_new(~EN, ~lf_gelue, TG.depth(Nat.mul(n, c)), en(Nat.mul(n, c)), a, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(n, c))))

def gelue_b(+n: Nat, +c: Nat, s: TA.Mat<n, c>, dy: TA.Mat<n, c>) -> T.Bwd<Unit, TA.Mat<n, c>>:
  match s dy:
    case TA.Mat{x} TA.Mat{d}: T.Bwd{Unit{}, TA.Mat{r1_a(TG.run1(~EN, ~lf_gelued, TG.depth(Nat.mul(n, c)), en(Nat.mul(n, c)), x, nn(Unit{}), nn(Unit{}), nn(Unit{}), d))}, Unit{}}

# GELUErf, the exact GELU: y = gelu(x) with main.bend's erf in plain F32 arithmetic, the input saved; dx = gelu'(x) * dy,
# whose pdf takes F32.exp (CUDA's float exp on the device, as SiLU)
def GELUErf(+n: Nat, +c: Nat) -> T.Layer<Unit, TA.Mat<n, c>, TA.Mat<n, c>, TA.Mat<n, c>>:
  T.Layer{p => x => gelue_f(n, c, x), p => s => dy => g => gelue_b(n, c, s, dy), op => p => g => st => T.no_step(Unit, op, p, g, st), u => Unit{}, p => T.PL{p, Nil{}}, p => xs => off => T.PA{p, xs, off}, p => xs => off => T.PA{p, xs, off}, u => 0, u => Unit{}}

def mul2_f2(-n: Nat, -c: Nat, q: TG.R1) -> T.Fwd<Unit, TA.Mat<n, c>, T.Two<TA.Mat<n, c>, TA.Mat<n, c>>>:
  match q:
    case TG.R1{x1, x2, x3, x4, y}: T.Fwd{Unit{}, TA.Mat{y}, T.Two{TA.Mat{x1}, TA.Mat{x2}}}

def mul2_f(+n: Nat, +c: Nat, x: T.Two<TA.Mat<n, c>, TA.Mat<n, c>>) -> T.Fwd<Unit, TA.Mat<n, c>, T.Two<TA.Mat<n, c>, TA.Mat<n, c>>>:
  match x:
    case T.Two{TA.Mat{a}, TA.Mat{b}}: mul2_f2(n, c, TG.run1_new(~EN, ~lf_mul, TG.depth(Nat.mul(n, c)), en(Nat.mul(n, c)), a, b, nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(n, c))))

def mul2_b2(-n: Nat, -c: Nat, q: TG.R2) -> T.Bwd<Unit, T.Two<TA.Mat<n, c>, TA.Mat<n, c>>>:
  match q:
    case TG.R2{x1, x2, x3, x4, TG.O2{db, da}}: T.Bwd{Unit{}, T.Two{TA.Mat{da}, TA.Mat{db}}, Unit{}}

def mul2_b(+n: Nat, +c: Nat, s: T.Two<TA.Mat<n, c>, TA.Mat<n, c>>, dy: TA.Mat<n, c>) -> T.Bwd<Unit, T.Two<TA.Mat<n, c>, TA.Mat<n, c>>>:
  match s dy:
    case T.Two{TA.Mat{a}, TA.Mat{b}} TA.Mat{d}: mul2_b2(n, c, TG.run2(~EN, ~lf_mulb, TG.depth(Nat.mul(n, c)), en(Nat.mul(n, c)), d, nn(Unit{}), nn(Unit{}), nn(Unit{}), a, b))

# Mul2: y = a * b, the inputs saved; da = dy * b, db = dy * a
def Mul2(+n: Nat, +c: Nat) -> T.Layer<Unit, T.Two<TA.Mat<n, c>, TA.Mat<n, c>>, TA.Mat<n, c>, T.Two<TA.Mat<n, c>, TA.Mat<n, c>>>:
  T.Layer{p => x => mul2_f(n, c, x), p => s => dy => g => mul2_b(n, c, s, dy), op => p => g => st => T.no_step(Unit, op, p, g, st), u => Unit{}, p => T.PL{p, Nil{}}, p => xs => off => T.PA{p, xs, off}, p => xs => off => T.PA{p, xs, off}, u => 0, u => Unit{}}

def add2_f(+n: Nat, +c: Nat, x: T.Two<TA.Mat<n, c>, TA.Mat<n, c>>) -> T.Fwd<Unit, TA.Mat<n, c>, Unit>:
  match x:
    case T.Two{a, b}: T.Fwd{Unit{}, Mat.sum2(n, c, a, b), Unit{}}

def Add2(+n: Nat, +c: Nat) -> T.Layer<Unit, T.Two<TA.Mat<n, c>, TA.Mat<n, c>>, TA.Mat<n, c>, Unit>:
  T.Layer{p => x => add2_f(n, c, x), p => s => dy => g => T.Bwd{p, Mat.dup(n, c, dy), g}, op => p => g => st => T.no_step(Unit, op, p, g, st), u => Unit{}, p => T.PL{p, Nil{}}, p => xs => off => T.PA{p, xs, off}, p => xs => off => T.PA{p, xs, off}, u => 0, u => Unit{}}

# T.Residual with these copies and sums
def Residual(~n: Nat, ~c: Nat, ~P: Type, ~S: Type, ~f: T.Layer<P, TA.Mat<n, c>, TA.Mat<n, c>, S>) -> T.Layer<T.Two<T.Two<Unit, P>, Unit>, TA.Mat<n, c>, TA.Mat<n, c>, T.Two<T.Two<Unit, S>, Unit>>:
  T.Seq(~T.Two<Unit, P>, ~Unit, ~TA.Mat<n, c>, ~T.Two<TA.Mat<n, c>, TA.Mat<n, c>>, ~TA.Mat<n, c>, ~T.Two<Unit, S>, ~Unit, ~T.Fork(~Unit, ~P, ~TA.Mat<n, c>, ~TA.Mat<n, c>, ~TA.Mat<n, c>, ~Unit, ~S, ~(m => Mat.dup(n, c, m)), ~(a => b => Mat.sum2(n, c, a, b)), ~T.Id(~TA.Mat<n, c>), ~f), ~Add2(n, c))

# ---- the optimizer step in place, each cell as main.bend's sgd_l, mom_l and adam_l compute it ----

type ESGD is Data:
  ESGD{n: U32, lr: F32}

def sgd_loop(k: Nat, +i: U32, +l: U32, +lr: F32, rw: Array<F32> & F32, rg: Array<F32> & F32) -> TG.O2:
  match k rw rg:
    case 0n Tuple{w, +x} Tuple{g, +y}: TG.O2{w, g}
    case 1n+q Tuple{w, +x} Tuple{g, +y}:
      sgd_loop(q, (i + l : U32), l, lr, Array.get(F32, Array.set(F32, w, i, (x + (F32.neg(lr) * y : F32) : F32)), (i + l : U32)), Array.get(F32, Array.set(F32, g, i, 0.0), (i + l : U32)))

def lf_sgd(+t: U32, +l: U32, +e: ESGD, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match e o:
    case ESGD{+n, +lr} TG.O2{w, g}: sgd_loop(TG.share(t, n, l), t, l, lr, Array.get(F32, w, t), Array.get(F32, g, t))

type EMOM is Data:
  EMOM{n: U32, lr: F32, mu: F32}

def mom_loop(k: Nat, +i: U32, +l: U32, +lr: F32, +mu: F32, rw: Array<F32> & F32, rg: Array<F32> & F32, rm: Array<F32> & F32) -> TG.O3:
  match k rw rg rm:
    case 0n Tuple{w, +x} Tuple{g, +y} Tuple{m, +b}: TG.O3{w, g, m}
    case 1n+q Tuple{w, +x} Tuple{g, +y} Tuple{m, +b}:
      +nb = ((b * mu : F32) + y : F32)
      +u = (i + l : U32)
      mom_loop(q, u, l, lr, mu, Array.get(F32, Array.set(F32, w, i, (x + (F32.neg(lr) * nb : F32) : F32)), u), Array.get(F32, Array.set(F32, g, i, 0.0), u), Array.get(F32, Array.set(F32, m, i, nb), u))

def lf_mom(+t: U32, +l: U32, +e: EMOM, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O3) -> TG.O3:
  match e o:
    case EMOM{+n, +lr, +mu} TG.O3{w, g, m}: mom_loop(TG.share(t, n, l), t, l, lr, mu, Array.get(F32, w, t), Array.get(F32, g, t), Array.get(F32, m, t))

type EADAM is Data:
  EADAM{n: U32, lr: F32, c1: F32, b2: F32, c2: F32, eps: F32, wd: F32, dec: Bool, step: F32, bc2: F32}

def adam_loop(k: Nat, +i: U32, +l: U32, +lr: F32, +c1: F32, +b2: F32, +c2: F32, +eps: F32, +wd: F32, +dec: Bool, +step: F32, +bc2: F32, rw: Array<F32> & F32, rg: Array<F32> & F32, rm: Array<F32> & F32, rv: Array<F32> & F32) -> TG.O4:
  match k rw rg rm rv:
    case 0n Tuple{w, +x} Tuple{g, +y} Tuple{m, +a} Tuple{v, +b}: TG.O4{w, g, m, v}
    case 1n+q Tuple{w, +x} Tuple{g, +y} Tuple{m, +a} Tuple{v, +b}:
      +gg = T.adam_grad(dec, wd, x, y)
      +nm = T.adam_m(c1, a, gg)
      +nv = T.adam_v(b2, c2, b, gg)
      +nw = T.adam_w(step, bc2, eps, T.adam_decay(dec, lr, wd, x), nm, nv)
      +u = (i + l : U32)
      adam_loop(q, u, l, lr, c1, b2, c2, eps, wd, dec, step, bc2, Array.get(F32, Array.set(F32, w, i, nw), u), Array.get(F32, Array.set(F32, g, i, 0.0), u), Array.get(F32, Array.set(F32, m, i, nm), u), Array.get(F32, Array.set(F32, v, i, nv), u))

def lf_adam(+t: U32, +l: U32, +e: EADAM, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O4) -> TG.O4:
  match e o:
    case EADAM{+n, +lr, +c1, +b2, +c2, +eps, +wd, +dec, +step, +bc2} TG.O4{w, g, m, v}: adam_loop(TG.share(t, n, l), t, l, lr, c1, b2, c2, eps, wd, dec, step, bc2, Array.get(F32, w, t), Array.get(F32, g, t), Array.get(F32, m, t), Array.get(F32, v, t))

def sgd_fin(-r: Nat, -c: Nat, q: TG.R2) -> T.MatStep<r, c>:
  match q:
    case TG.R2{x1, x2, x3, x4, TG.O2{w, g}}: T.MatStep{TA.Mat{w}, TA.Mat{g}, T.NoMom{}}

def mom_fin(-r: Nat, -c: Nat, q: TG.R3) -> T.MatStep<r, c>:
  match q:
    case TG.R3{x1, x2, x3, x4, TG.O3{w, g, m}}: T.MatStep{TA.Mat{w}, TA.Mat{g}, T.OneMom{TA.Mat{m}}}

def opt_fin(-r: Nat, -c: Nat, q: TG.R4) -> T.MatStep<r, c>:
  match q:
    case TG.R4{x1, x2, x3, x4, TG.O4{w, g, m, v}}: T.MatStep{TA.Mat{w}, TA.Mat{g}, T.TwoMom{TA.Mat{m}, TA.Mat{v}}}

# one matrix's step, in place: SGD writes two arrays, momentum three, Adam four
def opt_mat(+r: Nat, +c: Nat, +o: T.Opt, w: TA.Mat<r, c>, g: TA.Mat<r, c>, st: T.OptState<TA.Mat<r, c>>) -> T.MatStep<r, c>:
  match o w g st:
    case T.SGD{+lr} TA.Mat{wa} TA.Mat{ga} _:
      sgd_fin(r, c, TG.run2(~ESGD, ~lf_sgd, TG.depth(Nat.mul(r, c)), ESGD{U32.from_nat(Nat.mul(r, c)), lr}, nn(Unit{}), nn(Unit{}), nn(Unit{}), nn(Unit{}), wa, ga))
    case T.Momentum{+lr, +mu} TA.Mat{wa} TA.Mat{ga} T.OneMom{TA.Mat{ma}}:
      mom_fin(r, c, TG.run3(~EMOM, ~lf_mom, TG.depth(Nat.mul(r, c)), EMOM{U32.from_nat(Nat.mul(r, c)), lr, mu}, nn(Unit{}), nn(Unit{}), nn(Unit{}), nn(Unit{}), wa, ga, ma))
    case T.Adam{+lr, +b1, +b2, +eps, +wd, +dec, +step, +bc2, +c1, +c2} TA.Mat{wa} TA.Mat{ga} T.TwoMom{TA.Mat{ma}, TA.Mat{va}}:
      opt_fin(r, c, TG.run4(~EADAM, ~lf_adam, TG.depth(Nat.mul(r, c)), EADAM{U32.from_nat(Nat.mul(r, c)), lr, c1, b2, c2, eps, wd, dec, step, bc2}, nn(Unit{}), nn(Unit{}), nn(Unit{}), nn(Unit{}), wa, ga, ma, va))
    # packed BF16 moments (CAdamWBF16): main.bend's step, in one block
    case o w g T.Packed{t}: T.Opt.mat(r, c, o, w, g, T.Packed{t})
    case _ w g st: T.MatStep{w, g, st}

def mat_step(+r: Nat, +c: Nat, +op: T.Opt, p: TA.Mat<r, c>, g: TA.Mat<r, c>, st: T.OptState<TA.Mat<r, c>>) -> T.Step<TA.Mat<r, c>>:
  T.mat_step_fin(r, c, opt_mat(r, c, op, p, g, st))

def lin_step2(+i: Nat, +o: Nat, +op: T.Opt, p: T.Lin<i, o>, g: T.Lin<i, o>, st: T.Two<T.OptState<TA.Mat<o, i>>, T.OptState<TA.Mat<1n, o>>>) -> T.Step<T.Lin<i, o>>:
  match p g st:
    case T.Lin{w, b} T.Lin{gw, gb} T.Two{sw, sb}:
      T.lin_s2(i, o, opt_mat(o, i, op, w, gw, sw), opt_mat(1n, o, op, b, gb, sb))

def lin_step(+i: Nat, +o: Nat, +op: T.Opt, p: T.Lin<i, o>, g: T.Lin<i, o>, st: T.OptState<T.Lin<i, o>>) -> T.Step<T.Lin<i, o>>:
  lin_step2(i, o, op, p, g, T.OptState.split(TA.Mat<o, i>, TA.Mat<1n, o>, T.OptState.map(T.Lin<i, o>, T.Two<TA.Mat<o, i>, TA.Mat<1n, o>>, st, x => T.lin_pair(i, o, x), x => T.lin_pair(i, o, x))))

# ---- the linear layers ----

def LinearF(+n: Nat, +i: Nat, +o: Nat, +par: Nat) -> T.Layer<T.Lin<i, o>, TA.Mat<n, i>, TA.Mat<n, o>, TA.Mat<n, i>>:
  T.Layer{p => x => lin_fwd(n, i, o, p, x), p => s => dy => g => lin_bwd(n, i, o, p, s, dy, g), op => p => g => st => lin_step(i, o, op, p, g, st), u => T.lin_zeros(i, o), p => T.lin_dump(i, o, p), p => xs => off => T.lin_load(i, o, p, xs, off), p => xs => off => T.lin_store(i, o, p, xs, off), u => U32.from_nat(Nat.mul(o, 1n+i)), u => T.lin_zeros(i, o)}

# LinearFirst: no dX (the first layer's input needs no gradient)
def linf_bwd(+n: Nat, +i: Nat, +o: Nat, p: T.Lin<i, o>, x: TA.Mat<n, i>, dy: TA.Mat<n, o>, g: T.Lin<i, o>) -> T.Bwd<T.Lin<i, o>, TA.Mat<n, i>>:
  match p g:
    case T.Lin{w, b} T.Lin{gw, gb}:
      T.linf_b3(n, i, o, w, b, gb, TG.matmul_tn_acc(o, n, i, 0n, dy, x, gw))

def LinearFirstF(+n: Nat, +i: Nat, +o: Nat, +par: Nat) -> T.Layer<T.Lin<i, o>, TA.Mat<n, i>, TA.Mat<n, o>, TA.Mat<n, i>>:
  T.Layer{p => x => lin_fwd(n, i, o, p, x), p => s => dy => g => linf_bwd(n, i, o, p, s, dy, g), op => p => g => st => lin_step(i, o, op, p, g, st), u => T.lin_zeros(i, o), p => T.lin_dump(i, o, p), p => xs => off => T.lin_load(i, o, p, xs, off), p => xs => off => T.lin_store(i, o, p, xs, off), u => U32.from_nat(Nat.mul(o, 1n+i)), u => T.lin_zeros(i, o)}

# LinearNB: y = x·Wᵀ, no bias (Llama's projections)
def lnb_b2(+n: Nat, +i: Nat, +o: Nat, x: TA.Mat<n, i>, g: TA.Mat<o, i>, r: TA.MMul<n, o, i>) -> T.Bwd<TA.Mat<o, i>, TA.Mat<n, i>>:
  match r:
    case TA.MMul{dy, w, dx}:
      T.lnb_b3(n, i, o, w, dx, TG.matmul_tn_acc(o, n, i, 0n, dy, x, g))

def LinearNBF(+n: Nat, +i: Nat, +o: Nat, +par: Nat) -> T.Layer<TA.Mat<o, i>, TA.Mat<n, i>, TA.Mat<n, o>, TA.Mat<n, i>>:
  T.Layer{w => x => T.lnb_f2(n, i, o, TG.matmul_nt(n, i, o, 0n, x, w)), w => s => dy => g => lnb_b2(n, i, o, s, g, TG.matmul_precise(n, o, i, 0n, dy, w)), op => p => g => st => mat_step(o, i, op, p, g, st), u => TA.Mat.zeros(o, i), p => T.Mat.dump(o, i, p), p => xs => off => T.Mat.restore(o, i, p, xs, off), p => xs => off => T.Mat.store(o, i, p, xs, off), u => U32.from_nat(Nat.mul(o, i)), u => TA.Mat.zeros(o, i)}

# ---- RMSNorm: a leaf a row with main.bend's own row code (rmsf_row) ----

type ERF is Data:
  ERF{n: U32, d: Nat, d32: U32, df: F32, eps: F32}

def r3_y(s: T.R3) -> Array<F32>:
  match s:
    case T.R3{x, g, y}: y

def rmsf_if(ok: Bool, +t: U32, +d: Nat, +d32: U32, +df: F32, +eps: F32, x: Array<F32>, g: Array<F32>, y: Array<F32>) -> Array<F32>:
  match ok:
    case True{}: r3_y(T.rmsf_row(d, (t * d32 : U32), df, eps, T.R3{x, g, y}))
    case False{}: y

# x1 = x, x2 = the gain g; y a row a leaf
def lf_rmsf(+t: U32, +l: U32, +e: ERF, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, y: Array<F32>) -> Array<F32>:
  match e:
    case ERF{+n, +d, +d32, +df, +eps}: rmsf_if(U32.is_lt(t, n), t, d, d32, df, eps, x1, x2, y)

def erf(+n: Nat, +d: Nat, +eps: F32) -> ERF:
  ERF{U32.from_nat(n), d, U32.from_nat(d), F32.from_nat(d), eps}

def rms_f2(-n: Nat, -d: Nat, q: TG.R1) -> T.Fwd<TA.Mat<1n, d>, TA.Mat<n, d>, TA.Mat<n, d>>:
  match q:
    case TG.R1{x1, x2, x3, x4, y}: T.Fwd{TA.Mat{x2}, TA.Mat{y}, TA.Mat{x1}}

def rms_f(+n: Nat, +d: Nat, +eps: F32, p: TA.Mat<1n, d>, x: TA.Mat<n, d>) -> T.Fwd<TA.Mat<1n, d>, TA.Mat<n, d>, TA.Mat<n, d>>:
  match p x:
    case TA.Mat{g} TA.Mat{a}: rms_f2(n, d, TG.run1_new(~ERF, ~lf_rmsf, TA.cap_depth(n), erf(n, d, eps), a, g, nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(n, d))))

# the backward pass in two bangs: a leaf a row writes dx and the row's 1/rms (main.bend's rmsb_row without dg), then a
# leaf a column sums dg down the rows in order from +0.0 and adds it to the gradient it is given, as main.bend adds each
# row's term into dg

def gdx_w(k: Nat, +j: U32, +off: U32, +r: F32, +m: F32, dx: Array<F32>, rx: Array<F32> & F32, rd: Array<F32> & F32, rg: Array<F32> & F32) -> Array<F32>:
  match k rx rd rg:
    case 0n Tuple{x, +a} Tuple{dy, +b} Tuple{g, +c}:
      +xh = (a * r : F32)
      Array.set(F32, dx, (off + j : U32), (((b * c : F32) - (xh * m : F32) : F32) * r : F32))
    case 1n+p Tuple{x, +a} Tuple{dy, +b} Tuple{g, +c}:
      +xh = (a * r : F32)
      gdx_w(p, (j + 1 : U32), off, r, m, Array.set(F32, dx, (off + j : U32), (((b * c : F32) - (xh * m : F32) : F32) * r : F32)), Array.get(F32, x, ((off + j : U32) + 1 : U32)), Array.get(F32, dy, ((off + j : U32) + 1 : U32)), Array.get(F32, g, (j + 1 : U32)))

def gdx_3(+d: Nat, +off: U32, +df: F32, +r: F32, +t: U32, dx: Array<F32>, rr: Array<F32>, q: T.R3S) -> TG.O2:
  match q:
    case T.R3S{x, dy, g, +s}:
      TG.O2{gdx_w(Nat.sub(d, 1n), 0, off, r, (s / df : F32), dx, Array.get(F32, x, off), Array.get(F32, dy, off), Array.get(F32, g, 0)), Array.set(F32, rr, t, r)}

def gdx_2(+d: Nat, +off: U32, +df: F32, +eps: F32, +t: U32, dy: Array<F32>, g: Array<F32>, dx: Array<F32>, rr: Array<F32>, q: T.AS) -> TG.O2:
  match q:
    case T.AS{x, +s}:
      +r = T.rms_inv(s, df, eps)
      gdx_3(d, off, df, r, t, dx, rr, T.rmsb_dot(Nat.sub(d, 1n), 0, off, r, 0.0, Array.get(F32, x, off), Array.get(F32, dy, off), Array.get(F32, g, 0)))

def gdx_if(ok: Bool, +t: U32, +d: Nat, +d32: U32, +df: F32, +eps: F32, x: Array<F32>, dy: Array<F32>, g: Array<F32>, dx: Array<F32>, rr: Array<F32>) -> TG.O2:
  match ok:
    case True{}: gdx_2(d, (t * d32 : U32), df, eps, t, dy, g, dx, rr, T.ssq(Nat.sub(d, 1n), (t * d32 : U32), 0.0, Array.get(F32, x, (t * d32 : U32))))
    case False{}: TG.O2{dx, rr}

# x1 = x, x2 = dy, x3 = g; outputs dx and 1/rms of each row
def lf_gdx(+t: U32, +l: U32, +e: ERF, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match e o:
    case ERF{+n, +d, +d32, +df, +eps} TG.O2{dx, rr}: gdx_if(U32.is_lt(t, n), t, d, d32, df, eps, x1, x2, x3, dx, rr)

# acc + dy[i]·(x[i]·r[row]) down a column, i from j by d
def gdg_loop(k: Nat, +i: U32, +d: U32, +row: U32, acc: F32, rx: Array<F32> & F32, rd: Array<F32> & F32, rr: Array<F32> & F32) -> F32:
  match k rx rd rr:
    case 0n Tuple{x, +a} Tuple{dy, +b} Tuple{r, +c}: (acc + (b * (a * c : F32) : F32) : F32)
    case 1n+p Tuple{x, +a} Tuple{dy, +b} Tuple{r, +c}:
      gdg_loop(p, (i + d : U32), d, (row + 1 : U32), (acc + (b * (a * c : F32) : F32) : F32), Array.get(F32, x, (i + d : U32)), Array.get(F32, dy, (i + d : U32)), Array.get(F32, r, (row + 1 : U32)))

def gdg_put(+j: U32, +s: F32, r: Array<F32> & F32) -> Array<F32>:
  match r:
    case Tuple{ga, +v}: Array.set(F32, ga, j, (v + s : F32))

type EDG is Data:
  EDG{d: U32, n: Nat}

def gdg_if(ok: Bool, +j: U32, +n: Nat, +d: U32, x: Array<F32>, dy: Array<F32>, rr: Array<F32>, ga: Array<F32>) -> Array<F32>:
  match ok:
    case True{}: gdg_put(j, gdg_loop(Nat.sub(n, 1n), j, d, 0, 0.0, Array.get(F32, x, j), Array.get(F32, dy, j), Array.get(F32, rr, 0)), Array.get(F32, ga, j))
    case False{}: ga

# x1 = x, x2 = dy, x3 = 1/rms; the gradient of the gain, in place: a leaf a column
def lf_gdg(+t: U32, +l: U32, +e: EDG, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, ga: Array<F32>) -> Array<F32>:
  match e:
    case EDG{+d, +n}: gdg_if(U32.is_lt(t, d), t, n, d, x1, x2, x3, ga)

def rms_b3(-n: Nat, -d: Nat, g: Array<F32>, dx: Array<F32>, q: TG.R1) -> T.Bwd<TA.Mat<1n, d>, TA.Mat<n, d>>:
  match q:
    case TG.R1{x1, x2, x3, x4, ga}: T.Bwd{TA.Mat{g}, TA.Mat{dx}, TA.Mat{ga}}

def rms_b2(+n: Nat, +d: Nat, ga: Array<F32>, q: TG.R2) -> T.Bwd<TA.Mat<1n, d>, TA.Mat<n, d>>:
  match q:
    case TG.R2{x, dy, g, x4, TG.O2{dx, rr}}: rms_b3(n, d, g, dx, TG.run1(~EDG, ~lf_gdg, TA.cap_depth(d), EDG{U32.from_nat(d), n}, x, dy, rr, x4, ga))

def rms_b(+n: Nat, +d: Nat, +eps: F32, p: TA.Mat<1n, d>, x: TA.Mat<n, d>, dy: TA.Mat<n, d>, gacc: TA.Mat<1n, d>) -> T.Bwd<TA.Mat<1n, d>, TA.Mat<n, d>>:
  match p x dy gacc:
    case TA.Mat{g} TA.Mat{xa} TA.Mat{da} TA.Mat{ga}: rms_b2(n, d, ga, TG.run2_new(~ERF, ~lf_gdx, TA.cap_depth(n), erf(n, d, eps), xa, da, g, nn(Unit{}), TA.cap_depth(Nat.mul(n, d)), TA.cap_depth(n)))

# RMSNorm over the last dimension, its gain trained (main.bend's RMSNorm)
def RMSNorm(+n: Nat, +d: Nat, +eps: F32) -> T.Layer<TA.Mat<1n, d>, TA.Mat<n, d>, TA.Mat<n, d>, TA.Mat<n, d>>:
  T.Layer{p => x => rms_f(n, d, eps, p, x), p => s => dy => g => rms_b(n, d, eps, p, s, dy, g), op => p => g => st => mat_step(1n, d, op, p, g, st), u => TA.Mat.zeros(1n, d), p => T.Mat.dump(1n, d, p), p => xs => off => T.Mat.restore(1n, d, p, xs, off), p => xs => off => T.Mat.store(1n, d, p, xs, off), u => U32.from_nat(d), u => TA.Mat.fill(1n, d, 1.0)}

# ---- GroupNorm: a leaf an (image, group) block with main.bend's own block code (gnf_grp, gn_mr, gnb_sums) ----
# Block t is image t / ng's group t % ng: its first cell is (t / ng)·hw·c and its first channel (t % ng)·cg, the
# offsets main.bend's gnf_images and gnf_groups reach by steps of hw·c and cg.

type EGN is Data:
  EGN{nb: U32, ng: U32, hw: Nat, hwc: U32, c: U32, cg: Nat, cg32: U32, nf: F32, eps: F32}

def egn(+n: Nat, +hw: Nat, +ng: Nat, +cg: Nat, +eps: F32) -> EGN:
  EGN{U32.from_nat(Nat.mul(n, ng)), U32.from_nat(ng), hw, U32.from_nat(Nat.mul(hw, Nat.mul(ng, cg))), U32.from_nat(Nat.mul(ng, cg)), cg, U32.from_nat(cg), F32.from_nat(Nat.mul(hw, cg)), eps}

def r4_y(s: T.R4) -> Array<F32>:
  match s:
    case T.R4{x, g, b, y}: y

def gnf_if(ok: Bool, +t: U32, +ng: U32, +hw: Nat, +hwc: U32, +c: U32, +cg: Nat, +cg32: U32, +nf: F32, +eps: F32, x: Array<F32>, g: Array<F32>, b: Array<F32>, y: Array<F32>) -> Array<F32>:
  match ok:
    case True{}: r4_y(T.gnf_grp(hw, (U32.div(t, ng) * hwc : U32), (U32.mod(t, ng) * cg32 : U32), c, cg, nf, eps, T.R4{x, g, b, y}))
    case False{}: y

# x1 = x, x2 = the gain g, x3 = the bias b; y a block a leaf
def lf_gnf(+t: U32, +l: U32, +e: EGN, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, y: Array<F32>) -> Array<F32>:
  match e:
    case EGN{+nb, +ng, +hw, +hwc, +c, +cg, +cg32, +nf, +eps}: gnf_if(U32.is_lt(t, nb), t, ng, hw, hwc, c, cg, cg32, nf, eps, x1, x2, x3, y)

def gn_f2(-n: Nat, -d: Nat, q: TG.R1) -> T.Fwd<T.LN<d>, TA.Mat<n, d>, TA.Mat<n, d>>:
  match q:
    case TG.R1{x1, x2, x3, x4, y}: T.Fwd{T.LN{TA.Mat{x2}, TA.Mat{x3}}, TA.Mat{y}, TA.Mat{x1}}

def gn_f(+n: Nat, +hw: Nat, +ng: Nat, +cg: Nat, +eps: F32, p: T.LN<Nat.mul(ng, cg)>, x: TA.Mat<Nat.mul(n, hw), Nat.mul(ng, cg)>) -> T.Fwd<T.LN<Nat.mul(ng, cg)>, TA.Mat<Nat.mul(n, hw), Nat.mul(ng, cg)>, TA.Mat<Nat.mul(n, hw), Nat.mul(ng, cg)>>:
  match p x:
    case T.LN{TA.Mat{g}, TA.Mat{b}} TA.Mat{a}: gn_f2(Nat.mul(n, hw), Nat.mul(ng, cg), TG.run1_new(~EGN, ~lf_gnf, TA.cap_depth(Nat.mul(n, ng)), egn(n, hw, ng, cg, eps), a, g, b, nn(Unit{}), TA.cap_depth(Nat.mul(Nat.mul(n, hw), Nat.mul(ng, cg)))))

# the backward pass in two bangs: a leaf a block writes its cells' dx (main.bend's lnb_w without dg and db) and the
# block's mean and 1/sqrt(var + eps) at 2t and 2t + 1; then a leaf a channel sums dy·xh and dy down its rows in order
# from +0.0, the order main.bend adds them in, and adds the sums to the gradients it is given

type GB is Type:
  GB{x: Array<F32>, dy: Array<F32>, g: Array<F32>, dx: Array<F32>}

def gb_dx(s: GB) -> Array<F32>:
  match s:
    case GB{x, dy, g, dx}: dx

# dx[off + j] = (((dy·g - ma) - xh·mb)·r) along one row's segment
def gnb_seg(k: Nat, +j: U32, +off: U32, +mu: F32, +r: F32, +ma: F32, +mb: F32, dx: Array<F32>, rx: Array<F32> & F32, rd: Array<F32> & F32, rg: Array<F32> & F32) -> GB:
  match k rx rd rg:
    case 0n Tuple{x, +a} Tuple{dy, +b} Tuple{g, +c}:
      +xh = ((a - mu : F32) * r : F32)
      GB{x, dy, g, Array.set(F32, dx, (off + j : U32), ((((b * c : F32) - ma : F32) - (xh * mb : F32) : F32) * r : F32))}
    case 1n+q Tuple{x, +a} Tuple{dy, +b} Tuple{g, +c}:
      +xh = ((a - mu : F32) * r : F32)
      gnb_seg(q, (j + 1 : U32), off, mu, r, ma, mb, Array.set(F32, dx, (off + j : U32), ((((b * c : F32) - ma : F32) - (xh * mb : F32) : F32) * r : F32)), Array.get(F32, x, ((off + j : U32) + 1 : U32)), Array.get(F32, dy, ((off + j : U32) + 1 : U32)), Array.get(F32, g, (j + 1 : U32)))

def gnb_segs(left: Nat, +off: U32, +j: U32, +c: U32, +cg: Nat, +mu: F32, +r: F32, +ma: F32, +mb: F32, s: GB) -> GB:
  match left s:
    case 0n GB{x, dy, g, dx}:
      gnb_seg(Nat.sub(cg, 1n), j, off, mu, r, ma, mb, dx, Array.get(F32, x, (off + j : U32)), Array.get(F32, dy, (off + j : U32)), Array.get(F32, g, j))
    case 1n+l GB{x, dy, g, dx}:
      gnb_segs(l, (off + c : U32), j, c, cg, mu, r, ma, mb, gnb_seg(Nat.sub(cg, 1n), j, off, mu, r, ma, mb, dx, Array.get(F32, x, (off + j : U32)), Array.get(F32, dy, (off + j : U32)), Array.get(F32, g, j)))

def gnb_blk3(+hw: Nat, +off: U32, +j: U32, +c: U32, +cg: Nat, +nf: F32, +mu: F32, +r: F32, +t: U32, dx: Array<F32>, mr: Array<F32>, q: T.R3SS) -> TG.O2:
  match q:
    case T.R3SS{x, dy, g, +sa, +sb}:
      TG.O2{gb_dx(gnb_segs(Nat.sub(hw, 1n), off, j, c, cg, mu, r, (sa / nf : F32), (sb / nf : F32), GB{x, dy, g, dx})), Array.set(F32, Array.set(F32, mr, (t * 2 : U32), mu), ((t * 2 : U32) + 1 : U32), r)}

def gnb_blk2(+hw: Nat, +off: U32, +j: U32, +c: U32, +cg: Nat, +nf: F32, +t: U32, dy: Array<F32>, g: Array<F32>, dx: Array<F32>, mr: Array<F32>, m: T.ASM) -> TG.O2:
  match m:
    case T.ASM{x, +mu, +r}:
      gnb_blk3(hw, off, j, c, cg, nf, mu, r, t, dx, mr, T.gnb_sums(Nat.sub(hw, 1n), off, j, c, cg, mu, r, T.lnb_sums(Nat.sub(cg, 1n), j, off, mu, r, 0.0, 0.0, Array.get(F32, x, (off + j : U32)), Array.get(F32, dy, (off + j : U32)), Array.get(F32, g, j))))

def gnb_blk(+hw: Nat, +off: U32, +j: U32, +c: U32, +cg: Nat, +nf: F32, +eps: F32, +t: U32, x: Array<F32>, dy: Array<F32>, g: Array<F32>, dx: Array<F32>, mr: Array<F32>) -> TG.O2:
  gnb_blk2(hw, off, j, c, cg, nf, t, dy, g, dx, mr, T.gn_mr(hw, (off + j : U32), c, cg, nf, eps, x))

def gnb_if(ok: Bool, +t: U32, +ng: U32, +hw: Nat, +hwc: U32, +c: U32, +cg: Nat, +cg32: U32, +nf: F32, +eps: F32, x: Array<F32>, dy: Array<F32>, g: Array<F32>, dx: Array<F32>, mr: Array<F32>) -> TG.O2:
  match ok:
    case True{}: gnb_blk(hw, (U32.div(t, ng) * hwc : U32), (U32.mod(t, ng) * cg32 : U32), c, cg, nf, eps, t, x, dy, g, dx, mr)
    case False{}: TG.O2{dx, mr}

# x1 = x, x2 = dy, x3 = g; outputs dx and each block's mean and 1/sqrt(var + eps)
def lf_gnb(+t: U32, +l: U32, +e: EGN, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match e o:
    case EGN{+nb, +ng, +hw, +hwc, +c, +cg, +cg32, +nf, +eps} TG.O2{dx, mr}: gnb_if(U32.is_lt(t, nb), t, ng, hw, hwc, c, cg, cg32, nf, eps, x1, x2, x3, dx, mr)

type GS is Type:
  GS{x: Array<F32>, dy: Array<F32>, mr: Array<F32>, sg: F32, sb: F32}

# sg + dy·xh and sb + dy down one image's rows of a channel, i its cell, by c
def gdw_rows(k: Nat, +i: U32, +c: U32, +mu: F32, +r: F32, sg: F32, sb: F32, mr: Array<F32>, rx: Array<F32> & F32, rd: Array<F32> & F32) -> GS:
  match k rx rd:
    case 0n Tuple{x, +a} Tuple{dy, +b}:
      GS{x, dy, mr, (sg + (b * ((a - mu : F32) * r : F32) : F32) : F32), (sb + b : F32)}
    case 1n+q Tuple{x, +a} Tuple{dy, +b}:
      gdw_rows(q, (i + c : U32), c, mu, r, (sg + (b * ((a - mu : F32) * r : F32) : F32) : F32), (sb + b : F32), mr, Array.get(F32, x, (i + c : U32)), Array.get(F32, dy, (i + c : U32)))

def gdw_blk2(+hw: Nat, +i: U32, +c: U32, +mu: F32, sg: F32, sb: F32, x: Array<F32>, dy: Array<F32>, rr: Array<F32> & F32) -> GS:
  match rr:
    case Tuple{mr, +r}: gdw_rows(Nat.sub(hw, 1n), i, c, mu, r, sg, sb, mr, Array.get(F32, x, i), Array.get(F32, dy, i))

def gdw_blk1(+hw: Nat, +i: U32, +bl: U32, +c: U32, sg: F32, sb: F32, x: Array<F32>, dy: Array<F32>, rm: Array<F32> & F32) -> GS:
  match rm:
    case Tuple{mr, +mu}: gdw_blk2(hw, i, c, mu, sg, sb, x, dy, Array.get(F32, mr, ((bl * 2 : U32) + 1 : U32)))

# block bl's mean and 1/sqrt(var + eps), then its rows
def gdw_blk(+hw: Nat, +i: U32, +bl: U32, +c: U32, s: GS) -> GS:
  match s:
    case GS{x, dy, mr, sg, sb}: gdw_blk1(hw, i, bl, c, sg, sb, x, dy, Array.get(F32, mr, (bl * 2 : U32)))

# a channel's images in order: i steps by hw·c to the next image's first row, bl by ng to its block of the same group
def gdw_imgs(left: Nat, +i: U32, +bl: U32, +hw: Nat, +hwc: U32, +c: U32, +ng: U32, s: GS) -> GS:
  match left:
    case 0n: gdw_blk(hw, i, bl, c, s)
    case 1n+q: gdw_imgs(q, (i + hwc : U32), (bl + ng : U32), hw, hwc, c, ng, gdw_blk(hw, i, bl, c, s))

def gdw_put(+j: U32, ga: Array<F32>, gb: Array<F32>, s: GS) -> TG.O2:
  match s:
    case GS{x, dy, mr, +sg, +sb}: TG.O2{gdg_put(j, sg, Array.get(F32, ga, j)), gdg_put(j, sb, Array.get(F32, gb, j))}

type EGW is Data:
  EGW{c: U32, n: Nat, hw: Nat, hwc: U32, ng: U32, cg: U32}

def gdw_if(ok: Bool, +t: U32, +n: Nat, +hw: Nat, +hwc: U32, +c: U32, +ng: U32, +cg: U32, x: Array<F32>, dy: Array<F32>, mr: Array<F32>, ga: Array<F32>, gb: Array<F32>) -> TG.O2:
  match ok:
    case True{}: gdw_put(t, ga, gb, gdw_imgs(Nat.sub(n, 1n), t, U32.div(t, cg), hw, hwc, c, ng, GS{x, dy, mr, 0.0, 0.0}))
    case False{}: TG.O2{ga, gb}

# x1 = x, x2 = dy, x3 = the blocks' means and 1/sqrt(var + eps); the gain's and the bias's gradients, in place: a leaf a
# channel
def lf_gdw(+t: U32, +l: U32, +e: EGW, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match e o:
    case EGW{+c, +n, +hw, +hwc, +ng, +cg} TG.O2{ga, gb}: gdw_if(U32.is_lt(t, c), t, n, hw, hwc, c, ng, cg, x1, x2, x3, ga, gb)

def gn_b3(-m: Nat, -d: Nat, g: Array<F32>, b: TA.Mat<1n, d>, dx: Array<F32>, q: TG.R2) -> T.Bwd<T.LN<d>, TA.Mat<m, d>>:
  match q:
    case TG.R2{x1, x2, x3, x4, TG.O2{ga, gb}}: T.Bwd{T.LN{TA.Mat{g}, b}, TA.Mat{dx}, T.LN{TA.Mat{ga}, TA.Mat{gb}}}

def gn_b2(+n: Nat, +hw: Nat, +ng: Nat, +cg: Nat, b: TA.Mat<1n, Nat.mul(ng, cg)>, ga: Array<F32>, gb: Array<F32>, q: TG.R2) -> T.Bwd<T.LN<Nat.mul(ng, cg)>, TA.Mat<Nat.mul(n, hw), Nat.mul(ng, cg)>>:
  match q:
    case TG.R2{x, dy, g, x4, TG.O2{dx, mr}}: gn_b3(Nat.mul(n, hw), Nat.mul(ng, cg), g, b, dx, TG.run2(~EGW, ~lf_gdw, TA.cap_depth(Nat.mul(ng, cg)), EGW{U32.from_nat(Nat.mul(ng, cg)), n, hw, U32.from_nat(Nat.mul(hw, Nat.mul(ng, cg))), U32.from_nat(ng), U32.from_nat(cg)}, x, dy, mr, x4, ga, gb))

def gn_b(+n: Nat, +hw: Nat, +ng: Nat, +cg: Nat, +eps: F32, p: T.LN<Nat.mul(ng, cg)>, x: TA.Mat<Nat.mul(n, hw), Nat.mul(ng, cg)>, dy: TA.Mat<Nat.mul(n, hw), Nat.mul(ng, cg)>, gacc: T.LN<Nat.mul(ng, cg)>) -> T.Bwd<T.LN<Nat.mul(ng, cg)>, TA.Mat<Nat.mul(n, hw), Nat.mul(ng, cg)>>:
  match p x dy gacc:
    case T.LN{TA.Mat{g}, b} TA.Mat{xa} TA.Mat{da} T.LN{TA.Mat{ga}, TA.Mat{gb}}: gn_b2(n, hw, ng, cg, b, ga, gb, TG.run2_new(~EGN, ~lf_gnb, TA.cap_depth(Nat.mul(n, ng)), egn(n, hw, ng, cg, eps), xa, da, g, nn(Unit{}), TA.cap_depth(Nat.mul(Nat.mul(n, hw), Nat.mul(ng, cg))), TA.cap_depth(Nat.mul(2n, Nat.mul(n, ng)))))

# the gain and the bias take this file's optimizer step, as Linear's two matrices do
def ln_step2(+d: Nat, +op: T.Opt, p: T.LN<d>, g: T.LN<d>, st: T.Two<T.OptState<TA.Mat<1n, d>>, T.OptState<TA.Mat<1n, d>>>) -> T.Step<T.LN<d>>:
  match p g st:
    case T.LN{w, b} T.LN{gw, gb} T.Two{sw, sb}:
      T.ln_s2(d, opt_mat(1n, d, op, w, gw, sw), opt_mat(1n, d, op, b, gb, sb))

def ln_step(+d: Nat, +op: T.Opt, p: T.LN<d>, g: T.LN<d>, st: T.OptState<T.LN<d>>) -> T.Step<T.LN<d>>:
  ln_step2(d, op, p, g, T.OptState.split(TA.Mat<1n, d>, TA.Mat<1n, d>, T.OptState.map(T.LN<d>, T.Two<TA.Mat<1n, d>, TA.Mat<1n, d>>, st, x => T.ln_pair(d, x), x => T.ln_pair(d, x))))

# GroupNorm over n images of hw pixels and ng groups of cg channels, channels last (main.bend's GroupNorm)
def GroupNorm(+n: Nat, +hw: Nat, +ng: Nat, +cg: Nat, +eps: F32) -> T.Layer<T.LN<Nat.mul(ng, cg)>, TA.Mat<Nat.mul(n, hw), Nat.mul(ng, cg)>, TA.Mat<Nat.mul(n, hw), Nat.mul(ng, cg)>, TA.Mat<Nat.mul(n, hw), Nat.mul(ng, cg)>>:
  T.Layer{p => x => gn_f(n, hw, ng, cg, eps, p, x), p => s => dy => g => gn_b(n, hw, ng, cg, eps, p, s, dy, g), op => p => g => st => ln_step(Nat.mul(ng, cg), op, p, g, st), u => T.LN{TA.Mat.zeros(1n, Nat.mul(ng, cg)), TA.Mat.zeros(1n, Nat.mul(ng, cg))}, p => T.ln_dump(Nat.mul(ng, cg), p), p => xs => off => T.ln_load(Nat.mul(ng, cg), p, xs, off), p => xs => off => T.ln_store(Nat.mul(ng, cg), p, xs, off), u => U32.from_nat(Nat.mul(2n, Nat.mul(ng, cg))), u => T.LN{TA.Mat.fill(1n, Nat.mul(ng, cg), 1.0), TA.Mat.zeros(1n, Nat.mul(ng, cg))}}

# ---- RoPE: the tables on the host (main.bend's rope_tab, so the host's cos and sin), each pair rotated in place by
# main.bend's rope_one, the pairs dealt to the leaves round-robin ----

type ERO is Data:
  ERO{n: U32, fwd: Bool, hh: U32, half: U32, w: U32, t: U32}

def rope_loop(k: Nat, +e: U32, +l: U32, +fwd: Bool, +hh: U32, +half: U32, +w: U32, +t: U32, st: T.RS3) -> T.RS3:
  match k:
    case 0n: st
    case 1n+q: rope_loop(q, (e + l : U32), l, fwd, hh, half, w, t, T.rope_one(e, fwd, hh, half, w, t, st))

def rs3_x(st: T.RS3) -> Array<F32>:
  match st:
    case T.RS3{x, c, s}: x

# x1 = cos, x2 = sin; x rotated in place
def lf_rope(+t: U32, +l: U32, +e: ERO, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, x: Array<F32>) -> Array<F32>:
  match e:
    case ERO{+n, +fwd, +hh, +half, +w, +tt}: rs3_x(rope_loop(TG.share(t, n, l), t, l, fwd, hh, half, w, tt, T.RS3{x, x1, x2}))

def rope_go2(+n: Nat, +w: Nat, +fwd: Bool, +t: Nat, +h: Nat, +half: Nat, x: Array<F32>, tb: T.CS) -> TA.Mat<n, w>:
  match tb:
    case T.CS{cs, sn}: TA.Mat{r1_a(TG.run1(~ERO, ~lf_rope, TG.depth(Nat.mul(n, Nat.mul(h, half))), ERO{U32.from_nat(Nat.mul(n, Nat.mul(h, half))), fwd, U32.from_nat(Nat.mul(h, half)), U32.from_nat(half), U32.from_nat(w), U32.from_nat(t)}, cs, sn, nn(Unit{}), nn(Unit{}), x))}

def rope_go(+n: Nat, +w: Nat, +fwd: Bool, +t: Nat, +h: Nat, +half: Nat, +base: F32, m: TA.Mat<n, w>) -> TA.Mat<n, w>:
  match m:
    case TA.Mat{x}: rope_go2(n, w, fwd, t, h, half, x, T.rope_tab(Nat.sub(Nat.mul(t, half), 1n), 0, U32.from_nat(half), base, T.CS{T.zeros_a(Nat.mul(t, half)), T.zeros_a(Nat.mul(t, half))}))

# RoPE on n = b·t rows of h heads of 2·half (main.bend's RoPE)
def RoPE(+n: Nat, +w: Nat, +t: Nat, +h: Nat, +half: Nat, +base: F32, -e: {w == Nat.mul(h, Nat.add(half, half)) : Nat}) -> T.Layer<Unit, TA.Mat<n, w>, TA.Mat<n, w>, Unit>:
  T.Layer{p => x => T.Fwd{p, rope_go(n, w, True{}, t, h, half, base, x), Unit{}}, p => s => dy => g => T.Bwd{p, rope_go(n, w, False{}, t, h, half, base, dy), g}, op => p => g => st => T.no_step(Unit, op, p, g, st), u => Unit{}, p => T.PL{p, Nil{}}, p => xs => off => T.PA{p, xs, off}, p => xs => off => T.PA{p, xs, off}, u => 0, u => Unit{}}

# ---- RoPE2d (main.bend's RoPE2d): the two tables on the host (main.bend's rope2_tabN, so the host's cos and sin, as
# RoPE's), then one bang over the pairs of both runs: pair e < n·h·half_y is the y run's pair e, rotated with the y
# table, and pair e >= n·h·half_y is the x run's pair e - n·h·half_y, with the x table, each by main.bend's rope_p2 at
# the addresses and table entries main.bend's rope2_yone and rope2_xone compute. The runs touch disjoint numbers, so one
# bang does both, and every number is main.bend's.

type ER2 is Data:
  ER2{n: U32, ny: U32, fwd: Bool, h: U32, hy: U32, hx: U32, w: U32, nt: U32, tw: U32}

def er2(+n: Nat, +fwd: Bool, +th: Nat, +tw: Nat, +h: Nat, +hy: Nat, +hx: Nat, +w: Nat) -> ER2:
  ER2{U32.from_nat(Nat.mul(n, Nat.mul(h, Nat.add(hy, hx)))), U32.from_nat(Nat.mul(n, Nat.mul(h, hy))), fwd, U32.from_nat(h), U32.from_nat(hy), U32.from_nat(hx), U32.from_nat(w), U32.from_nat(Nat.mul(th, tw)), U32.from_nat(tw)}

# the matrix rotated in place, and the y and x tables
type RS5 is Type:
  RS5{x: Array<F32>, yc: Array<F32>, ys: Array<F32>, xc: Array<F32>, xs: Array<F32>}

def r2_by(r: T.RS3, xc: Array<F32>, xs: Array<F32>) -> RS5:
  match r:
    case T.RS3{x, c, s}: RS5{x, c, s, xc, xs}

def r2_bx(r: T.RS3, yc: Array<F32>, ys: Array<F32>) -> RS5:
  match r:
    case T.RS3{x, c, s}: RS5{x, yc, ys, c, s}

# the y run's pair e: row e / (h·hy), head (e mod h·hy) / hy, j = e mod hy; the pair (base + j, base + j + hy), the
# table entry the row's y = (r mod nt) / tw times hy, plus j
def r2_y(+e: U32, +fwd: Bool, +h: U32, +hy: U32, +hx: U32, +w: U32, +nt: U32, +tw: U32, s: RS5) -> RS5:
  match s:
    case RS5{x, yc, ys, xc, xs}:
      +hh = (h * hy : U32)
      +r = U32.div(e, hh)
      +j = U32.mod(e, hy)
      +i1 = (((r * w : U32) + (U32.div(U32.mod(e, hh), hy) * ((hy + hy : U32) + (hx + hx : U32) : U32) : U32) : U32) + j : U32)
      +k = ((U32.div(U32.mod(r, nt), tw) * hy : U32) + j : U32)
      r2_by(T.rope_p2(fwd, i1, (i1 + hy : U32), k, yc, ys, Array.get(F32, x, i1)), xc, xs)

# the x run's pair e: row e / (h·hx), head (e mod h·hx) / hx, j = e mod hx; the head's last 2·hx numbers, so the pair
# is (base + 2·hy + j, base + 2·hy + j + hx), and the table entry the row's x = (r mod nt) mod tw times hx, plus j
def r2_x(+e: U32, +fwd: Bool, +h: U32, +hy: U32, +hx: U32, +w: U32, +nt: U32, +tw: U32, s: RS5) -> RS5:
  match s:
    case RS5{x, yc, ys, xc, xs}:
      +hh = (h * hx : U32)
      +r = U32.div(e, hh)
      +j = U32.mod(e, hx)
      +i1 = ((((r * w : U32) + (U32.div(U32.mod(e, hh), hx) * ((hy + hy : U32) + (hx + hx : U32) : U32) : U32) : U32) + (hy + hy : U32) : U32) + j : U32)
      +k = ((U32.mod(U32.mod(r, nt), tw) * hx : U32) + j : U32)
      r2_bx(T.rope_p2(fwd, i1, (i1 + hx : U32), k, xc, xs, Array.get(F32, x, i1)), yc, ys)

def r2_pick(isy: Bool, +e: U32, +ny: U32, +fwd: Bool, +h: U32, +hy: U32, +hx: U32, +w: U32, +nt: U32, +tw: U32, s: RS5) -> RS5:
  match isy:
    case True{}: r2_y(e, fwd, h, hy, hx, w, nt, tw, s)
    case False{}: r2_x((e - ny : U32), fwd, h, hy, hx, w, nt, tw, s)

def r2_loop(k: Nat, +e: U32, +l: U32, +g: ER2, s: RS5) -> RS5:
  match k g:
    case 0n _: s
    case 1n+q ER2{+n, +ny, +fwd, +h, +hy, +hx, +w, +nt, +tw}:
      r2_loop(q, (e + l : U32), l, g, r2_pick(U32.is_lt(e, ny), e, ny, fwd, h, hy, hx, w, nt, tw, s))

def rs5_x(s: RS5) -> Array<F32>:
  match s:
    case RS5{x, yc, ys, xc, xs}: x

def er2_n(+g: ER2) -> U32:
  match g:
    case ER2{+n, +ny, +fwd, +h, +hy, +hx, +w, +nt, +tw}: n

# x1, x2 = the y table's cos and sin, x3, x4 = the x table's; x rotated in place
def lf_r2(+t: U32, +l: U32, +g: ER2, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, x: Array<F32>) -> Array<F32>:
  rs5_x(r2_loop(TG.share(t, er2_n(g), l), t, l, g, RS5{x, x1, x2, x3, x4}))

def rope2_go2(+n: Nat, +w: Nat, +fwd: Bool, +th: Nat, +tw: Nat, +h: Nat, +hy: Nat, +hx: Nat, x: Array<F32>, yt: T.CS, xt: T.CS) -> TA.Mat<n, w>:
  match yt xt:
    case T.CS{yc, ys} T.CS{xc, xs}:
      TA.Mat{r1_a(TG.run1(~ER2, ~lf_r2, TG.depth(Nat.mul(n, Nat.mul(h, Nat.add(hy, hx)))), er2(n, fwd, th, tw, h, hy, hx, w), yc, ys, xc, xs, x))}

def rope2_go(+n: Nat, +w: Nat, +fwd: Bool, +th: Nat, +tw: Nat, +h: Nat, +hy: Nat, +hx: Nat, +base: F32, m: TA.Mat<n, w>) -> TA.Mat<n, w>:
  match m:
    case TA.Mat{x}: rope2_go2(n, w, fwd, th, tw, h, hy, hx, x, T.rope2_tabN(Nat.mul(th, hy), hy, base), T.rope2_tabN(Nat.mul(tw, hx), hx, base))

# RoPE2d on n = b·th·tw rows of h heads of 2·half_y + 2·half_x (main.bend's RoPE2d)
def RoPE2d(+n: Nat, +w: Nat, +th: Nat, +tw: Nat, +h: Nat, +half_y: Nat, +half_x: Nat, +base: F32,
  -e: {w == Nat.mul(h, Nat.add(Nat.mul(half_y, 2n), Nat.mul(half_x, 2n))) : Nat}) -> T.Layer<Unit, TA.Mat<n, w>, TA.Mat<n, w>, Unit>:
  T.Layer{p => x => T.Fwd{p, rope2_go(n, w, True{}, th, tw, h, half_y, half_x, base, x), Unit{}}, p => s => dy => g => T.Bwd{p, rope2_go(n, w, False{}, th, tw, h, half_y, half_x, base, dy), g}, op => p => g => st => T.no_step(Unit, op, p, g, st), u => Unit{}, p => T.PL{p, Nil{}}, p => xs => off => T.PA{p, xs, off}, p => xs => off => T.PA{p, xs, off}, u => 0, u => Unit{}}

type S4 is Type:
  S4{a: Array<F32>, b: Array<F32>, c: Array<F32>, d: Array<F32>}

# ---- attention in cell bangs and row bangs. A leaf handles cells or rows t, t + l, .. of one bang. A cell is one number
# of an output: a score, a dP, a number of o, dQ, dK or dV, each one dot product with main.bend's own code (dot0, or
# tdot, dot0's sum down a column of the packed triangle below; tsum_h adds the group's heads as main.bend's pacc). A
# row is one row of P (and of G), whose softmax and its backward pass are sums along the row in order: a leaf a row with
# main.bend's row code (psmc, g_set2), a tail loop over the row's i + 1 positions. Every number is computed by
# main.bend's expression in main.bend's order, so the bits are main.bend's (but CUDA's exp in the softmax).
#   forward:  0. cells: kᵀ  1. cells: P's scores (q·k scaled, j <= i)  2. rows: the softmax over the i + 1
#             3. cells: o = P·V over the query's i + 1 positions
#   backward: 0. cells: kᵀ and vᵀ  1. cells: P's scores again and dP = dO·V into G  2. rows: P's softmax, then
#             G = (P * (dP - s)) * sc with s = dP·P over the row, as gr3  3. cells: dQ = G·K, dK = Σ Gᵀ·Q and
#             dV = Σ Pᵀ·dO over the group's heads, dK written over kᵀ and dV over V (neither read any more)
# The old form (a leaf per row doing the scores, the softmax and the row's hd outputs, ~8,000 steps in a row at
# SmolLM2's t = 128, and dK and dV a leaf per key position) took 56 ms a layer's forward and backward at SmolLM2-135M's
# sizes on the RTX 4050; this one takes 17 ms, about half of it filling the new arrays (one lane, Array.new). ----

# the sizes; n is how many cells (or rows) the bang has, nw and nk the cells of dQ and of dK, tr = t(t + 1)/2 the cells
# of a head's P
type EAC is Data:
  EAC{n: U32, t: Nat, t32: U32, h: U32, g: U32, gn: Nat, hd: Nat, hd32: U32, w: U32, kvw: U32, sc: F32, nw: U32, nk: U32, tr: U32}

# where row i of head bh starts in P and G, which keep only the lower triangle (j <= i), row after row: main.bend's P
# and G are t·t with zeros above the diagonal, and a product by one of those zeros adds +0.0 or -0.0 to a sum that
# started at +0.0, which leaves it as it is; so the sums below skip them and give the same bits (for finite numbers:
# an infinity or a NaN in a masked key's row would reach main.bend's sums as 0·inf = NaN, and does not reach these)
def toff(+bh: U32, +i: U32, +tr: U32) -> U32:
  ((bh * tr : U32) + U32.div((i * (i + 1 : U32) : U32), 2) : U32)

def eac_n(+c: EAC) -> U32:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}: n

type S3 is Type:
  S3{a: Array<F32>, b: Array<F32>, c: Array<F32>}

def s3_c(s: S3) -> Array<F32>:
  match s:
    case S3{a, b, c}: c

def sc_fin(y: Array<F32>, s: S3) -> TG.O2:
  match s:
    case S3{q, k, p}: TG.O2{p, y}

# the cell e = row·w + col of o (a = P, b = V) or of dQ (a = G, b = K): row i of P (or G) for the query's head, its
# i + 1 positions, · V's (or K's) column of the head's key/value head
def pv_val(+e: U32, +c: EAC, a: Array<F32>, b: Array<F32>) -> T.D2:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}:
      +row = U32.div(e, w)
      +col = U32.mod(e, w)
      +bi = U32.div(row, t32)
      +hi = U32.div(col, hd32)
      +i = U32.mod(row, t32)
      T.dot0(U32.to_nat((i + 1 : U32)), toff(((bi * h : U32) + hi : U32), i, tr), ((((bi * t32 : U32) * kvw : U32) + (U32.div(hi, g) * hd32 : U32) : U32) + U32.mod(col, hd32) : U32), 1, kvw, a, b)

# acc + a[ia]·b[ib] + .. down column j of a head's packed triangle (row i + 1's cell is i + 1 after row i's) and b's
# rows (sb apart), from row i on: dot0's sum, but with the step in a growing by one a row
def tdot(k: Nat, +ia: U32, +ib: U32, +i: U32, +sb: U32, acc: F32, ra: Array<F32> & F32, rb: Array<F32> & F32) -> T.D2:
  match k ra rb:
    case 0n Tuple{a, x} Tuple{b, y}: T.D2{a, b, acc}
    case 1n+p Tuple{a, +x} Tuple{b, +y}: tdot(p, (ia + (i + 1 : U32) : U32), (ib + sb : U32), (i + 1 : U32), sb, (acc + (x * y : F32) : F32), Array.get(F32, a, (ia + (i + 1 : U32) : U32)), Array.get(F32, b, (ib + sb : U32)))

# acc + the group's heads' sums, in head order (main.bend's pacc): a's column j (tr apart a head) · b's column (hd
# apart a head), rows j..t-1
def tsum_h(k: Nat, +ia: U32, +ib: U32, +j: U32, +tn: Nat, +w: U32, +sa: U32, +sb: U32, acc: F32, r: T.D2) -> T.D2:
  match k r:
    case 0n T.D2{a, b, +s}: T.D2{a, b, (acc + s : F32)}
    case 1n+q T.D2{a, b, +s}: tsum_h(q, (ia + sa : U32), (ib + sb : U32), j, tn, w, sa, sb, (acc + s : F32), tdot(tn, (ia + sa : U32), (ib + sb : U32), j, w, 0.0, Array.get(F32, a, (ia + sa : U32)), Array.get(F32, b, (ib + sb : U32))))

# the cell e = row·kvw + col of dK (a = G, b = Q) or of dV (a = P, b = dO): key j = row % t, over the group's g query
# heads: the head's column j of a (rows j..t-1) · the head's column of b
def kv_val(+e: U32, +c: EAC, a: Array<F32>, b: Array<F32>) -> T.D2:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}:
      +row = U32.div(e, kvw)
      +col = U32.mod(e, kvw)
      +bi = U32.div(row, t32)
      +jj = U32.div(col, hd32)
      +j = U32.mod(row, t32)
      +ia = (toff(((bi * h : U32) + (jj * g : U32) : U32), j, tr) + j : U32)
      +ib = ((((bi * t32 : U32) + j : U32) * w : U32) + (((jj * g : U32) * hd32 : U32) + U32.mod(col, hd32) : U32) : U32)
      tsum_h(Nat.sub(gn, 1n), ia, ib, j, U32.to_nat((t32 - j : U32)), w, tr, hd32, 0.0, tdot(U32.to_nat((t32 - j : U32)), ia, ib, j, w, 0.0, Array.get(F32, a, ia), Array.get(F32, b, ib)))

# K and V transposed for the score cells (kᵀ: b·kv·hd·t, by sequence, key/value head, column c, position j), so
# that neighbouring lanes, which take neighbouring keys j, read neighbouring cells. dot0 reads kᵀ with stride t: the same
# numbers in the same order as reading k's row, so the same bits.
def tk_src(+e: U32, +t32: U32, +kv: U32, +hd32: U32, +kvw: U32) -> U32:
  +r = U32.div(e, t32)
  +bj = U32.div(r, hd32)
  +row = ((U32.div(bj, kv) * t32 : U32) + U32.mod(e, t32) : U32)
  ((row * kvw : U32) + ((U32.mod(bj, kv) * hd32 : U32) + U32.mod(r, hd32) : U32) : U32)

def tk_put(+e: U32, o: Array<F32>, r: Array<F32> & F32) -> TG.O2:
  match r:
    case Tuple{a, +x}: TG.O2{a, Array.set(F32, o, e, x)}

def tk_loop(k: Nat, +e: U32, +l: U32, +t32: U32, +kv: U32, +hd32: U32, +kvw: U32, s: TG.O2) -> TG.O2:
  match k s:
    case 0n r: r
    case 1n+q TG.O2{a, o}: tk_loop(q, (e + l : U32), l, t32, kv, hd32, kvw, tk_put(e, o, Array.get(F32, a, tk_src(e, t32, kv, hd32, kvw))))

def o2_b(s: TG.O2) -> Array<F32>:
  match s:
    case TG.O2{a, b}: b

# x1 = k; kᵀ written (made here)
def lf_tk(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  match c:
    case EAC{+n, +tt, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}: o2_b(tk_loop(TG.share(t, n, l), t, l, t32, U32.div(h, g), hd32, kvw, TG.O2{x1, o}))

# both: cells [0, nk) are kᵀ's from k, the next nk vᵀ's from v (S4{k, v, kᵀ, vᵀ})
def tkv_k(v: Array<F32>, vt: Array<F32>, r: TG.O2) -> S4:
  match r:
    case TG.O2{k, kt}: S4{k, v, kt, vt}

def tkv_v(k: Array<F32>, kt: Array<F32>, r: TG.O2) -> S4:
  match r:
    case TG.O2{v, vt}: S4{k, v, kt, vt}

def tkv_sel(lo: Bool, +e: U32, +nk: U32, +t32: U32, +kv: U32, +hd32: U32, +kvw: U32, s: S4) -> S4:
  match lo s:
    case True{} S4{k, v, kt, vt}: tkv_k(v, vt, tk_put(e, kt, Array.get(F32, k, tk_src(e, t32, kv, hd32, kvw))))
    case False{} S4{k, v, kt, vt}: tkv_v(k, kt, tk_put((e - nk : U32), vt, Array.get(F32, v, tk_src((e - nk : U32), t32, kv, hd32, kvw))))

def tkv_loop(k: Nat, +e: U32, +l: U32, +nk: U32, +t32: U32, +kv: U32, +hd32: U32, +kvw: U32, s: S4) -> S4:
  match k:
    case 0n: s
    case 1n+q: tkv_loop(q, (e + l : U32), l, nk, t32, kv, hd32, kvw, tkv_sel(U32.is_lt(e, nk), e, nk, t32, kv, hd32, kvw, s))

def tkv_o(dq: Array<F32>, s: S4) -> TG.O3:
  match s:
    case S4{k, v, kt, vt}: TG.O3{kt, vt, dq}

# x1 = k, x2 = v; outputs kᵀ and vᵀ (written), dQ (made here, written by backward 3)
def lf_tkv(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O3) -> TG.O3:
  match c o:
    case EAC{+n, +tt, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr} TG.O3{kt, vt, dq}: tkv_o(dq, tkv_loop(TG.share(t, n, l), t, l, nk, t32, U32.div(h, g), hd32, kvw, S4{x1, x2, kt, vt}))

# the score cells are P's lower triangle (j <= i), dealt in pairs of rows i and t - 1 - i (t + 1 cells a pair), so
# every lane gets real work: cell e is pair p of head bh, place c; c <= p is (p, c), the rest (t - 1 - p, c - p - 1);
# in the middle row of an odd t the second half repeats the first and is skipped (ok false)
type IJ is Data:
  IJ{ok: Bool, bh: U32, i: U32, j: U32}

def ij_of(+e: U32, +t32: U32) -> IJ:
  +np = U32.div((t32 + 1 : U32), 2)
  +c = U32.mod(e, (t32 + 1 : U32))
  +pr = U32.div(e, (t32 + 1 : U32))
  +p = U32.mod(pr, np)
  +lo = U32.is_le(c, p)
  IJ{Bool.or(lo, U32.is_ne(((t32 - 1 : U32) - p : U32), p)), U32.div(pr, np), Bool.pick(U32, lo, p, ((t32 - 1 : U32) - p : U32)), Bool.pick(U32, lo, c, ((c - p : U32) - 1 : U32))}

# forward 1: P's cell (i, j) = (q's row i · k's row j) * sc, as qrow's dot and pw's product (S3{q, kᵀ, p})
def sc_put(+e: U32, +sc: F32, p: Array<F32>, r: T.D2) -> S3:
  match r:
    case T.D2{q, k, +s}: S3{q, k, Array.set(F32, p, e, (s * sc : F32))}

def sc_if(ok: Bool, +e: U32, +qa: U32, +ka: U32, +hd: Nat, +t32: U32, +sc: F32, s: S3) -> S3:
  match ok s:
    case True{} S3{q, k, p}: sc_put(e, sc, p, T.dot0(hd, qa, ka, 1, t32, q, k))
    case False{} S3{q, k, p}: S3{q, k, p}

def sc_ij(+a: IJ, +t32: U32, +h: U32, +g: U32, +hd: Nat, +hd32: U32, +w: U32, +sc: F32, +tr: U32, s: S3) -> S3:
  match a:
    case IJ{+ok, +bh, +i, +j}: sc_if(ok, (toff(bh, i, tr) + j : U32), ((((U32.div(bh, h) * t32 : U32) + i : U32) * w : U32) + (U32.mod(bh, h) * hd32 : U32) : U32), (((U32.div(bh, g) * hd32 : U32) * t32 : U32) + j : U32), hd, t32, sc, s)

def sc_cell(+e: U32, +c: EAC, s: S3) -> S3:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}: sc_ij(ij_of(e, t32), t32, h, g, hd, hd32, w, sc, tr, s)

def sc_loop(k: Nat, +e: U32, +l: U32, +c: EAC, s: S3) -> S3:
  match k:
    case 0n: s
    case 1n+q: sc_loop(q, (e + l : U32), l, c, sc_cell(e, c, s))

# x1 = q, x2 = k; outputs P (written) and o (made here, written by forward 3)
def lf_sc(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match o:
    case TG.O2{p, y}: sc_fin(y, sc_loop(TG.share(t, eac_n(c), l), t, l, c, S3{x1, x2, p}))

# forward 2: P's row r (query i = r % t) by main.bend's softmax over its i + 1 positions
def sm_loop(k: Nat, +r: U32, +l: U32, +t32: U32, +tr: U32, p: Array<F32>) -> Array<F32>:
  match k:
    case 0n: p
    case 1n+q: sm_loop(q, (r + l : U32), l, t32, tr, T.pc_a(T.psmc(U32.to_nat((U32.mod(r, t32) + 1 : U32)), toff(U32.div(r, t32), U32.mod(r, t32), tr), p)))

def lf_sm(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, p: Array<F32>) -> Array<F32>:
  match c:
    case EAC{+n, +tt, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}: sm_loop(TG.share(t, n, l), t, l, t32, tr, p)

# forward 3 (and backward 3's dQ): o[e] from pv_val (S3{a, b, o})
def put_c(+e: U32, o: Array<F32>, r: T.D2) -> S3:
  match r:
    case T.D2{a, b, +s}: S3{a, b, Array.set(F32, o, e, s)}

def pv_loop(k: Nat, +e: U32, +l: U32, +c: EAC, s: S3) -> S3:
  match k s:
    case 0n r: r
    case 1n+q S3{a, b, o}: pv_loop(q, (e + l : U32), l, c, put_c(e, o, pv_val(e, c, a, b)))

# x1 = P, x2 = v; o written in place
def lf_pv(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  s3_c(pv_loop(TG.share(t, eac_n(c), l), t, l, c, S3{x1, x2, o}))

# backward 1: P's score cell as forward 1, and G's cell dP = dO's row · v's row, as drow's dot (S6{q, k, v, d, p, g})
type S6 is Type:
  S6{q: Array<F32>, k: Array<F32>, v: Array<F32>, d: Array<F32>, p: Array<F32>, g: Array<F32>}

def b1_g(+e: U32, q: Array<F32>, k: Array<F32>, p: Array<F32>, g: Array<F32>, r: T.D2) -> S6:
  match r:
    case T.D2{d, v, +s}: S6{q, k, v, d, p, Array.set(F32, g, e, s)}

def b1_p(+e: U32, +sc: F32, +qa: U32, +ka: U32, +hd: Nat, +t32: U32, v: Array<F32>, d: Array<F32>, p: Array<F32>, g: Array<F32>, r: T.D2) -> S6:
  match r:
    case T.D2{q, k, +s}: b1_g(e, q, k, Array.set(F32, p, e, (s * sc : F32)), g, T.dot0(hd, qa, ka, 1, t32, d, v))

def b1_if(ok: Bool, +e: U32, +qa: U32, +ka: U32, +hd: Nat, +t32: U32, +sc: F32, s: S6) -> S6:
  match ok s:
    case True{} S6{q, k, v, d, p, g}: b1_p(e, sc, qa, ka, hd, t32, v, d, p, g, T.dot0(hd, qa, ka, 1, t32, q, k))
    case False{} S6{q, k, v, d, p, g}: S6{q, k, v, d, p, g}

def b1_ij(+a: IJ, +t32: U32, +h: U32, +g: U32, +hd: Nat, +hd32: U32, +w: U32, +sc: F32, +tr: U32, s: S6) -> S6:
  match a:
    case IJ{+ok, +bh, +i, +j}: b1_if(ok, (toff(bh, i, tr) + j : U32), ((((U32.div(bh, h) * t32 : U32) + i : U32) * w : U32) + (U32.mod(bh, h) * hd32 : U32) : U32), (((U32.div(bh, g) * hd32 : U32) * t32 : U32) + j : U32), hd, t32, sc, s)

def b1_cell(+e: U32, +c: EAC, s: S6) -> S6:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}: b1_ij(ij_of(e, t32), t32, h, g, hd, hd32, w, sc, tr, s)

def b1_loop(k: Nat, +e: U32, +l: U32, +c: EAC, s: S6) -> S6:
  match k:
    case 0n: s
    case 1n+q: b1_loop(q, (e + l : U32), l, c, b1_cell(e, c, s))

def b1_o(s: S6) -> TG.O2:
  match s:
    case S6{q, k, v, d, p, g}: TG.O2{p, g}

# x1 = q, x2 = kᵀ, x3 = vᵀ, x4 = dO; outputs P and G (made here, written)
def lf_b1(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match o:
    case TG.O2{p, g}: b1_o(b1_loop(TG.share(t, eac_n(c), l), t, l, c, S6{x1, x2, x3, x4, p, g}))

# backward 2: row r of P by the softmax, then G's row: s = dP·P over the i + 1 positions and G = (P * (dP - s)) * sc,
# main.bend's gr3 and g_set2
def gr_2(+n: Nat, +off: U32, +sc: F32, g: Array<F32>, r: T.PC) -> T.A2:
  match r:
    case T.PC{p, c}: T.g_set2(n, sc, off, T.dot0(n, off, off, 1, 1, g, p))

def gr_loop(k: Nat, +r: U32, +l: U32, +t32: U32, +tr: U32, +sc: F32, s: T.A2) -> T.A2:
  match k s:
    case 0n r: r
    case 1n+q T.A2{p, g}: gr_loop(q, (r + l : U32), l, t32, tr, sc, gr_2(U32.to_nat((U32.mod(r, t32) + 1 : U32)), toff(U32.div(r, t32), U32.mod(r, t32), tr), sc, g, T.psmc(U32.to_nat((U32.mod(r, t32) + 1 : U32)), toff(U32.div(r, t32), U32.mod(r, t32), tr), p)))

def a2_o2(s: T.A2) -> TG.O2:
  match s:
    case T.A2{p, g}: TG.O2{p, g}

def lf_gr(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match c o:
    case EAC{+n, +tt, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr} TG.O2{p, gb}: a2_o2(gr_loop(TG.share(t, n, l), t, l, t32, tr, sc, T.A2{p, gb}))

# backward 3: cells [0, nw) are dQ's, [nw, nw + nk) dK's, the next nk dV's (S8{q, k, d, g, p, dq, dk, v})
type S8 is Type:
  S8{q: Array<F32>, k: Array<F32>, d: Array<F32>, g: Array<F32>, p: Array<F32>, dq: Array<F32>, dk: Array<F32>, v: Array<F32>}

def b3_q(+e: U32, q: Array<F32>, d: Array<F32>, p: Array<F32>, dq: Array<F32>, dk: Array<F32>, v: Array<F32>, r: T.D2) -> S8:
  match r:
    case T.D2{g, k, +s}: S8{q, k, d, g, p, Array.set(F32, dq, e, s), dk, v}

def b3_k(+e: U32, k: Array<F32>, d: Array<F32>, p: Array<F32>, dq: Array<F32>, dk: Array<F32>, v: Array<F32>, r: T.D2) -> S8:
  match r:
    case T.D2{g, q, +s}: S8{q, k, d, g, p, dq, Array.set(F32, dk, e, s), v}

def b3_v(+e: U32, q: Array<F32>, k: Array<F32>, g: Array<F32>, dq: Array<F32>, dk: Array<F32>, v: Array<F32>, r: T.D2) -> S8:
  match r:
    case T.D2{p, d, +s}: S8{q, k, d, g, p, dq, dk, Array.set(F32, v, e, s)}

def b3_sel(a: Bool, b: Bool, +e: U32, +nw: U32, +nk: U32, +c: EAC, s: S8) -> S8:
  match a b s:
    case True{} _ S8{q, k, d, g, p, dq, dk, v}: b3_q(e, q, d, p, dq, dk, v, pv_val(e, c, g, k))
    case False{} True{} S8{q, k, d, g, p, dq, dk, v}: b3_k((e - nw : U32), k, d, p, dq, dk, v, kv_val((e - nw : U32), c, g, q))
    case False{} False{} S8{q, k, d, g, p, dq, dk, v}: b3_v(((e - nw : U32) - nk : U32), q, k, g, dq, dk, v, kv_val(((e - nw : U32) - nk : U32), c, p, d))

def b3_cell(+e: U32, +c: EAC, s: S8) -> S8:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}: b3_sel(U32.is_lt(e, nw), U32.is_lt(e, (nw + nk : U32)), e, nw, nk, c, s)

def b3_loop(k: Nat, +e: U32, +l: U32, +c: EAC, s: S8) -> S8:
  match k:
    case 0n: s
    case 1n+q: b3_loop(q, (e + l : U32), l, c, b3_cell(e, c, s))

def b3_o(s: S8) -> TG.O4:
  match s:
    case S8{q, k, d, g, p, dq, dk, v}: TG.O4{p, dq, dk, v}

# x1 = q, x2 = k, x3 = dO, x4 = G; P read from the first output (unchanged), dQ, dK and dV (over V) written
def lf_b3(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O4) -> TG.O4:
  match o:
    case TG.O4{p, dq, dk, v}: b3_o(b3_loop(TG.share(t, eac_n(c), l), t, l, c, S8{x1, x2, x3, x4, p, dq, dk, v}))

# the sizes of a bang of cnt cells (or rows)
def eac(+cnt: Nat, +n: Nat, +w: Nat, +kvw: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32) -> EAC:
  EAC{U32.from_nat(cnt), t, U32.from_nat(t), U32.from_nat(Nat.mul(kv, g)), U32.from_nat(g), g, hd, U32.from_nat(hd), U32.from_nat(w), U32.from_nat(kvw), sc, U32.from_nat(Nat.mul(n, w)), U32.from_nat(Nat.mul(n, kvw)), U32.div((U32.from_nat(t) * (U32.from_nat(t) + 1 : U32) : U32), 2)}

# P's cells (b·h·t(t + 1)/2), the score cells dealt in pairs of rows (b·h·ceil(t/2)·(t + 1)) and P's rows (b·h·t)
def pcells(+b: Nat, +t: Nat, +kv: Nat, +g: Nat) -> Nat:
  Nat.mul(Nat.mul(b, Nat.mul(kv, g)), Nat.div(Nat.mul(t, 1n+t), 2n))

def tcells(+b: Nat, +t: Nat, +kv: Nat, +g: Nat) -> Nat:
  Nat.mul(Nat.mul(Nat.mul(b, Nat.mul(kv, g)), Nat.div(1n+t, 2n)), 1n+t)

def prows(+b: Nat, +t: Nat, +kv: Nat, +g: Nat) -> Nat:
  Nat.mul(Nat.mul(b, Nat.mul(kv, g)), t)

def af3(-n: Nat, -w: Nat, -kvw: Nat, q: Array<F32>, k: Array<F32>, r: TG.R1) -> T.Fwd<Unit, TA.Mat<n, w>, T.AttnS>:
  match r:
    case TG.R1{p, v, x3, x4, o}: T.Fwd{Unit{}, TA.Mat{o}, T.AttnS{q, k, v}}

def af2(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, q: Array<F32>, k: Array<F32>, v: Array<F32>, o: Array<F32>, r: TG.R1) -> T.Fwd<Unit, TA.Mat<n, w>, T.AttnS>:
  match r:
    case TG.R1{x1, x2, x3, x4, p}: af3(n, w, kvw, q, k, TG.run1(~EAC, ~lf_pv, TG.depth(Nat.mul(n, w)), eac(Nat.mul(n, w), n, w, kvw, t, kv, g, hd, sc), p, v, nn(Unit{}), nn(Unit{}), o))

def af1(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, k: Array<F32>, v: Array<F32>, r: TG.R2) -> T.Fwd<Unit, TA.Mat<n, w>, T.AttnS>:
  match r:
    case TG.R2{q, kt, x3, x4, TG.O2{p, o}}: af2(n, w, kvw, b, t, kv, g, hd, sc, q, k, v, o, TG.run1(~EAC, ~lf_sm, TG.depth(prows(b, t, kv, g)), eac(prows(b, t, kv, g), n, w, kvw, t, kv, g, hd, sc), nn(Unit{}), nn(Unit{}), nn(Unit{}), nn(Unit{}), p))

def af0(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, q: Array<F32>, v: Array<F32>, r: TG.R1) -> T.Fwd<Unit, TA.Mat<n, w>, T.AttnS>:
  match r:
    case TG.R1{k, x2, x3, x4, kt}: af1(n, w, kvw, b, t, kv, g, hd, sc, k, v, TG.run2_new(~EAC, ~lf_sc, TG.depth(tcells(b, t, kv, g)), eac(tcells(b, t, kv, g), n, w, kvw, t, kv, g, hd, sc), q, kt, nn(Unit{}), nn(Unit{}), TA.cap_depth(pcells(b, t, kv, g)), TA.cap_depth(Nat.mul(n, w))))

def attn_f(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, x: T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>) -> T.Fwd<Unit, TA.Mat<n, w>, T.AttnS>:
  match x:
    case T.Two{TA.Mat{q}, T.Two{TA.Mat{k}, TA.Mat{v}}}: af0(n, w, kvw, b, t, kv, g, hd, sc, q, v, TG.run1_new(~EAC, ~lf_tk, TG.depth(Nat.mul(n, kvw)), eac(Nat.mul(n, kvw), n, w, kvw, t, kv, g, hd, sc), k, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(n, kvw))))

def ab4(-n: Nat, -w: Nat, -kvw: Nat, r: TG.R4) -> T.Bwd<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>>:
  match r:
    case TG.R4{x1, x2, x3, x4, TG.O4{p, dq, dk, dv}}: T.Bwd{Unit{}, T.Two{TA.Mat{dq}, T.Two{TA.Mat{dk}, TA.Mat{dv}}}, Unit{}}

# backward 3 writes dK over kᵀ and dV over v (neither read any more)
def ab3(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, q: Array<F32>, k: Array<F32>, v: Array<F32>, d: Array<F32>, dq: Array<F32>, kt: Array<F32>, r: TG.R2) -> T.Bwd<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>>:
  match r:
    case TG.R2{x1, x2, x3, x4, TG.O2{p, gb}}: ab4(n, w, kvw, TG.run4(~EAC, ~lf_b3, TG.depth(Nat.add(Nat.mul(n, w), Nat.mul(2n, Nat.mul(n, kvw)))), eac(Nat.add(Nat.mul(n, w), Nat.mul(2n, Nat.mul(n, kvw))), n, w, kvw, t, kv, g, hd, sc), q, k, d, gb, p, dq, kt, v))

def ab2(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, k: Array<F32>, v: Array<F32>, dq: Array<F32>, r: TG.R2) -> T.Bwd<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>>:
  match r:
    case TG.R2{q, kt, vt, d, TG.O2{p, gb}}: ab3(n, w, kvw, b, t, kv, g, hd, sc, q, k, v, d, dq, kt, TG.run2(~EAC, ~lf_gr, TG.depth(prows(b, t, kv, g)), eac(prows(b, t, kv, g), n, w, kvw, t, kv, g, hd, sc), nn(Unit{}), nn(Unit{}), nn(Unit{}), nn(Unit{}), p, gb))

def ab1(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, q: Array<F32>, d: Array<F32>, r: TG.R3) -> T.Bwd<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>>:
  match r:
    case TG.R3{k, v, x3, x4, TG.O3{kt, vt, dq}}: ab2(n, w, kvw, b, t, kv, g, hd, sc, k, v, dq, TG.run2_new(~EAC, ~lf_b1, TG.depth(tcells(b, t, kv, g)), eac(tcells(b, t, kv, g), n, w, kvw, t, kv, g, hd, sc), q, kt, vt, d, TA.cap_depth(pcells(b, t, kv, g)), TA.cap_depth(pcells(b, t, kv, g))))

def attn_b(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, s: T.AttnS, dy: TA.Mat<n, w>) -> T.Bwd<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>>:
  match s dy:
    case T.AttnS{q, k, v} TA.Mat{d}: ab1(n, w, kvw, b, t, kv, g, hd, sc, q, d, TG.run3_new(~EAC, ~lf_tkv, TG.depth(Nat.mul(2n, Nat.mul(n, kvw))), eac(Nat.mul(2n, Nat.mul(n, kvw)), n, w, kvw, t, kv, g, hd, sc), k, v, nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(n, kvw)), TA.cap_depth(Nat.mul(n, kvw)), TA.cap_depth(Nat.mul(n, w))))

# ---- FullAttention on the device: the same leaves with a dense P. main.bend's full row is t wide, so P here is t x t
# per head (offset bh·t² + i·t) and every sum runs over all t keys; the causal lane packs the lower triangle instead.
# The cell map is direct, e -> (bh, i, j), because there is no triangle to pair up.

def toff_f(+bh: U32, +i: U32, +t32: U32, +tr: U32) -> U32:
  ((bh * tr : U32) + i * t32 : U32)

def pcf(+b: Nat, +t: Nat, +kv: Nat, +g: Nat) -> Nat:
  Nat.mul(Nat.mul(Nat.mul(b, Nat.mul(kv, g)), t), t)

def eacf(+cnt: Nat, +n: Nat, +w: Nat, +kvw: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32) -> EAC:
  EAC{U32.from_nat(cnt), t, U32.from_nat(t), U32.from_nat(Nat.mul(kv, g)), U32.from_nat(g), g, hd, U32.from_nat(hd), U32.from_nat(w), U32.from_nat(kvw), sc, U32.from_nat(Nat.mul(n, w)), U32.from_nat(Nat.mul(n, kvw)), U32.mul(U32.from_nat(t), U32.from_nat(t))}

def ij_of_f(+e: U32, +t32: U32) -> IJ:
  +tt = (t32 * t32 : U32)
  +r = U32.mod(e, tt)
  IJ{True{}, U32.div(e, tt), U32.div(r, t32), U32.mod(r, t32)}

def sc_ij_f(+a: IJ, +t32: U32, +h: U32, +g: U32, +hd: Nat, +hd32: U32, +w: U32, +sc: F32, +tr: U32, s: S3) -> S3:
  match a:
    case IJ{+ok, +bh, +i, +j}: sc_if(ok, (toff_f(bh, i, t32, tr) + j : U32), ((((U32.div(bh, h) * t32 : U32) + i : U32) * w : U32) + (U32.mod(bh, h) * hd32 : U32) : U32), (((U32.div(bh, g) * hd32 : U32) * t32 : U32) + j : U32), hd, t32, sc, s)

def sc_cell_f(+e: U32, +c: EAC, s: S3) -> S3:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}: sc_ij_f(ij_of_f(e, t32), t32, h, g, hd, hd32, w, sc, tr, s)

def sc_loop_f(k: Nat, +e: U32, +l: U32, +c: EAC, s: S3) -> S3:
  match k:
    case 0n: s
    case 1n+q: sc_loop_f(q, (e + l : U32), l, c, sc_cell_f(e, c, s))

def lf_sc_f(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match o:
    case TG.O2{p, y}: sc_fin(y, sc_loop_f(TG.share(t, eac_n(c), l), t, l, c, S3{x1, x2, p}))

# softmax over all t of row i, at the dense row start
def sm_loop_f(k: Nat, +r: U32, +l: U32, +t32: U32, +tr: U32, p: Array<F32>) -> Array<F32>:
  match k:
    case 0n: p
    case 1n+q: sm_loop_f(q, (r + l : U32), l, t32, tr, T.pc_a(T.psmc(U32.to_nat(t32), toff_f(U32.div(r, t32), U32.mod(r, t32), t32, tr), p)))

def lf_sm_f(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, p: Array<F32>) -> Array<F32>:
  match c:
    case EAC{+n, +tt, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}: sm_loop_f(TG.share(t, n, l), t, l, t32, tr, p)

def pv_val_f(+e: U32, +c: EAC, a: Array<F32>, b: Array<F32>) -> T.D2:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}:
      +row = U32.div(e, w)
      +col = U32.mod(e, w)
      +bi = U32.div(row, t32)
      +hi = U32.div(col, hd32)
      +i = U32.mod(row, t32)
      T.dot0(t, toff_f(((bi * h : U32) + hi : U32), i, t32, tr), ((((bi * t32 : U32) * kvw : U32) + (U32.div(hi, g) * hd32 : U32) : U32) + U32.mod(col, hd32) : U32), 1, kvw, a, b)

def pv_loop_f(k: Nat, +e: U32, +l: U32, +c: EAC, s: S3) -> S3:
  match k s:
    case 0n r: r
    case 1n+q S3{a, b, o}: pv_loop_f(q, (e + l : U32), l, c, put_c(e, o, pv_val_f(e, c, a, b)))

def lf_pv_f(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  s3_c(pv_loop_f(TG.share(t, eac_n(c), l), t, l, c, S3{x1, x2, o}))

def af3_f(-n: Nat, -w: Nat, -kvw: Nat, q: Array<F32>, k: Array<F32>, r: TG.R1) -> T.Fwd<Unit, TA.Mat<n, w>, T.AttnS>:
  match r:
    case TG.R1{p, v, x3, x4, o}: T.Fwd{Unit{}, TA.Mat{o}, T.AttnS{q, k, v}}

def af2_f(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, q: Array<F32>, k: Array<F32>, v: Array<F32>, o: Array<F32>, r: TG.R1) -> T.Fwd<Unit, TA.Mat<n, w>, T.AttnS>:
  match r:
    case TG.R1{x1, x2, x3, x4, p}: af3_f(n, w, kvw, q, k, TG.run1(~EAC, ~lf_pv_f, TG.depth(Nat.mul(n, w)), eacf(Nat.mul(n, w), n, w, kvw, t, kv, g, hd, sc), p, v, nn(Unit{}), nn(Unit{}), o))

def af1_f(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, k: Array<F32>, v: Array<F32>, r: TG.R2) -> T.Fwd<Unit, TA.Mat<n, w>, T.AttnS>:
  match r:
    case TG.R2{q, kt, x3, x4, TG.O2{p, o}}: af2_f(n, w, kvw, b, t, kv, g, hd, sc, q, k, v, o, TG.run1(~EAC, ~lf_sm_f, TG.depth(prows(b, t, kv, g)), eacf(prows(b, t, kv, g), n, w, kvw, t, kv, g, hd, sc), nn(Unit{}), nn(Unit{}), nn(Unit{}), nn(Unit{}), p))

def af0_f(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, q: Array<F32>, v: Array<F32>, r: TG.R1) -> T.Fwd<Unit, TA.Mat<n, w>, T.AttnS>:
  match r:
    case TG.R1{k, x2, x3, x4, kt}: af1_f(n, w, kvw, b, t, kv, g, hd, sc, k, v, TG.run2_new(~EAC, ~lf_sc_f, TG.depth(pcf(b, t, kv, g)), eacf(pcf(b, t, kv, g), n, w, kvw, t, kv, g, hd, sc), q, kt, nn(Unit{}), nn(Unit{}), TA.cap_depth(pcf(b, t, kv, g)), TA.cap_depth(Nat.mul(n, w))))

def attn_f_f(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, x: T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>) -> T.Fwd<Unit, TA.Mat<n, w>, T.AttnS>:
  match x:
    case T.Two{TA.Mat{q}, T.Two{TA.Mat{k}, TA.Mat{v}}}: af0_f(n, w, kvw, b, t, kv, g, hd, sc, q, v, TG.run1_new(~EAC, ~lf_tk, TG.depth(Nat.mul(n, kvw)), eacf(Nat.mul(n, kvw), n, w, kvw, t, kv, g, hd, sc), k, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(n, kvw))))

# ---- the full lane's backward. Every sum runs over all t keys, so the packed-triangle walks (tdot, tsum_h) become a
# stride-t dot on the dense row, and the row functions of backward 2 use the whole row. b1_if, b1_g, b1_p, b3_q, b3_k,
# b3_v, b3_o, gr_2 and the S6/S8 records are the causal lane's own code; only the cell map and the row bounds differ. ----

# backward 1, dense: the score cell as forward 1, and G's dP = dO's row · v's row, at the dense offsets
def b1_ij_f(+a: IJ, +t32: U32, +h: U32, +g: U32, +hd: Nat, +hd32: U32, +w: U32, +sc: F32, +tr: U32, s: S6) -> S6:
  match a:
    case IJ{+ok, +bh, +i, +j}: b1_if(ok, (toff_f(bh, i, t32, tr) + j : U32), ((((U32.div(bh, h) * t32 : U32) + i : U32) * w : U32) + (U32.mod(bh, h) * hd32 : U32) : U32), (((U32.div(bh, g) * hd32 : U32) * t32 : U32) + j : U32), hd, t32, sc, s)

def b1_cell_f(+e: U32, +c: EAC, s: S6) -> S6:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}: b1_ij_f(ij_of_f(e, t32), t32, h, g, hd, hd32, w, sc, tr, s)

def b1_loop_f(k: Nat, +e: U32, +l: U32, +c: EAC, s: S6) -> S6:
  match k:
    case 0n: s
    case 1n+q: b1_loop_f(q, (e + l : U32), l, c, b1_cell_f(e, c, s))

# x1 = q, x2 = kᵀ, x3 = vᵀ, x4 = dO; outputs P and G-dP (made here, written)
def lf_b1_f(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match o:
    case TG.O2{p, g}: b1_o(b1_loop_f(TG.share(t, eac_n(c), l), t, l, c, S6{x1, x2, x3, x4, p, g}))

# backward 2, dense: row r's softmax over all t, then G's row: s = dP·P over all t and G = (P * (dP - s)) * sc.
# gr_2's own arithmetic: it takes the row's count and offset, so the dense lane only changes those two numbers.
def gr_2_f(+n: Nat, +off: U32, +sc: F32, g: Array<F32>, r: T.PC) -> T.A2:
  gr_2(n, off, sc, g, r)

def gr_loop_f(k: Nat, +r: U32, +l: U32, +t32: U32, +tr: U32, +sc: F32, s: T.A2) -> T.A2:
  match k s:
    case 0n r: r
    case 1n+q T.A2{p, g}: gr_loop_f(q, (r + l : U32), l, t32, tr, sc, gr_2_f(U32.to_nat(t32), toff_f(U32.div(r, t32), U32.mod(r, t32), t32, tr), sc, g, T.psmc(U32.to_nat(t32), toff_f(U32.div(r, t32), U32.mod(r, t32), t32, tr), p)))

def lf_gr_f(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match c o:
    case EAC{+n, +tt, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr} TG.O2{p, gb}: a2_o2(gr_loop_f(TG.share(t, n, l), t, l, t32, tr, sc, T.A2{p, gb}))

# acc + a's cells ia, ia + sa, .. times b's ib, ib + sb, .. (k of them): dot0's sum with the strides given, as tdot
def ddot(k: Nat, +ia: U32, +ib: U32, +sa: U32, +sb: U32, acc: F32, ra: Array<F32> & F32, rb: Array<F32> & F32) -> T.D2:
  match k ra rb:
    case 0n Tuple{a, x} Tuple{b, y}: T.D2{a, b, acc}
    case 1n+p Tuple{a, +x} Tuple{b, +y}: ddot(p, (ia + sa : U32), (ib + sb : U32), sa, sb, (acc + (x * y : F32) : F32), Array.get(F32, a, (ia + sa : U32)), Array.get(F32, b, (ib + sb : U32)))

# acc + the group's heads' sums, in head order (main.bend's pacc): a's column j from row 0 (rows t32 apart) · b's
# column (rows w apart), all tn rows; the dense form of tsum_h and tdot
def dsum_h(k: Nat, +ia: U32, +ib: U32, +tn: Nat, +t32: U32, +w: U32, +sa: U32, +sb: U32, acc: F32, r: T.D2) -> T.D2:
  match k r:
    case 0n T.D2{a, b, +s}: T.D2{a, b, (acc + s : F32)}
    case 1n+q T.D2{a, b, +s}: dsum_h(q, (ia + sa : U32), (ib + sb : U32), tn, t32, w, sa, sb, (acc + s : F32), ddot(tn, (ia + sa : U32), (ib + sb : U32), t32, w, 0.0, Array.get(F32, a, (ia + sa : U32)), Array.get(F32, b, (ib + sb : U32))))

# the cell e = row·kvw + col of dK (a = G, b = Q) or of dV (a = P, b = dO), dense: key j = row % t, over the group's
# g query heads, each the head's column j of a from row 0 (t apart a row) · the head's column of b (w apart a row)
def kv_val_f(+e: U32, +c: EAC, a: Array<F32>, b: Array<F32>) -> T.D2:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}:
      +row = U32.div(e, kvw)
      +col = U32.mod(e, kvw)
      +bi = U32.div(row, t32)
      +jj = U32.div(col, hd32)
      +j = U32.mod(row, t32)
      +ia = (toff_f(((bi * h : U32) + (jj * g : U32) : U32), 0, t32, tr) + j : U32)
      +ib = (((bi * t32 : U32) * w : U32) + (((jj * g : U32) * hd32 : U32) + U32.mod(col, hd32) : U32) : U32)
      dsum_h(Nat.sub(gn, 1n), ia, ib, t, t32, w, tr, hd32, 0.0, ddot(t, ia, ib, t32, w, 0.0, Array.get(F32, a, ia), Array.get(F32, b, ib)))

# backward 3, dense: cells [0, nw) are dQ's, [nw, nw + nk) dK's, the next nk dV's (S8 as the causal lane's)
def b3_sel_f(a: Bool, b: Bool, +e: U32, +nw: U32, +nk: U32, +c: EAC, s: S8) -> S8:
  match a b s:
    case True{} _ S8{q, k, d, g, p, dq, dk, v}: b3_q(e, q, d, p, dq, dk, v, pv_val_f(e, c, g, k))
    case False{} True{} S8{q, k, d, g, p, dq, dk, v}: b3_k((e - nw : U32), k, d, p, dq, dk, v, kv_val_f((e - nw : U32), c, g, q))
    case False{} False{} S8{q, k, d, g, p, dq, dk, v}: b3_v(((e - nw : U32) - nk : U32), q, k, g, dq, dk, v, kv_val_f(((e - nw : U32) - nk : U32), c, p, d))

def b3_cell_f(+e: U32, +c: EAC, s: S8) -> S8:
  match c:
    case EAC{+n, +t, +t32, +h, +g, +gn, +hd, +hd32, +w, +kvw, +sc, +nw, +nk, +tr}: b3_sel_f(U32.is_lt(e, nw), U32.is_lt(e, (nw + nk : U32)), e, nw, nk, c, s)

def b3_loop_f(k: Nat, +e: U32, +l: U32, +c: EAC, s: S8) -> S8:
  match k:
    case 0n: s
    case 1n+q: b3_loop_f(q, (e + l : U32), l, c, b3_cell_f(e, c, s))

# x1 = q, x2 = k, x3 = dO, x4 = G; P read from the first output (unchanged), dQ, dK and dV (over V) written
def lf_b3_f(+t: U32, +l: U32, +c: EAC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O4) -> TG.O4:
  match o:
    case TG.O4{p, dq, dk, v}: b3_o(b3_loop_f(TG.share(t, eac_n(c), l), t, l, c, S8{x1, x2, x3, x4, p, dq, dk, v}))

# backward 3's bang: dense cells, dK over kᵀ and dV over V (neither read any more)
def ab3_f(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, q: Array<F32>, k: Array<F32>, v: Array<F32>, d: Array<F32>, dq: Array<F32>, kt: Array<F32>, r: TG.R2) -> T.Bwd<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>>:
  match r:
    case TG.R2{x1, x2, x3, x4, TG.O2{p, gb}}: ab4(n, w, kvw, TG.run4(~EAC, ~lf_b3_f, TG.depth(Nat.add(Nat.mul(n, w), Nat.mul(2n, Nat.mul(n, kvw)))), eacf(Nat.add(Nat.mul(n, w), Nat.mul(2n, Nat.mul(n, kvw))), n, w, kvw, t, kv, g, hd, sc), q, k, d, gb, p, dq, kt, v))

# backward 2's bang: the softmax over all t, then G, in place
def ab2_f(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, k: Array<F32>, v: Array<F32>, dq: Array<F32>, r: TG.R2) -> T.Bwd<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>>:
  match r:
    case TG.R2{q, kt, vt, d, TG.O2{p, gb}}: ab3_f(n, w, kvw, b, t, kv, g, hd, sc, q, k, v, d, dq, kt, TG.run2(~EAC, ~lf_gr_f, TG.depth(prows(b, t, kv, g)), eacf(prows(b, t, kv, g), n, w, kvw, t, kv, g, hd, sc), nn(Unit{}), nn(Unit{}), nn(Unit{}), nn(Unit{}), p, gb))

# backward 1's bang: dense P and G-dP (made here), kᵀ and vᵀ read
def ab1_f(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, q: Array<F32>, d: Array<F32>, r: TG.R3) -> T.Bwd<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>>:
  match r:
    case TG.R3{k, v, x3, x4, TG.O3{kt, vt, dq}}: ab2_f(n, w, kvw, b, t, kv, g, hd, sc, k, v, dq, TG.run2_new(~EAC, ~lf_b1_f, TG.depth(pcf(b, t, kv, g)), eacf(pcf(b, t, kv, g), n, w, kvw, t, kv, g, hd, sc), q, kt, vt, d, TA.cap_depth(pcf(b, t, kv, g)), TA.cap_depth(pcf(b, t, kv, g))))

# x1 = q, x2 = k, x3 = v, x4 = dO; kᵀ and vᵀ made here, then dQ, dK and dV
def attn_b_f(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, s: T.AttnS, dy: TA.Mat<n, w>) -> T.Bwd<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>>:
  match s dy:
    case T.AttnS{q, k, v} TA.Mat{d}: ab1_f(n, w, kvw, b, t, kv, g, hd, sc, q, d, TG.run3_new(~EAC, ~lf_tkv, TG.depth(Nat.mul(2n, Nat.mul(n, kvw))), eacf(Nat.mul(2n, Nat.mul(n, kvw)), n, w, kvw, t, kv, g, hd, sc), k, v, nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(n, kvw)), TA.cap_depth(Nat.mul(n, kvw)), TA.cap_depth(Nat.mul(n, w))))

# causal attention with grouped heads over b sequences of t positions (main.bend's Attention)
def Attention(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, -e1: {n == Nat.mul(b, t) : Nat}, -e2: {w == Nat.mul(Nat.mul(kv, g), hd) : Nat}, -e3: {kvw == Nat.mul(kv, hd) : Nat}) -> T.Layer<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>, TA.Mat<n, w>, T.AttnS>:
  T.Layer{p => x => attn_f(n, w, kvw, b, t, kv, g, hd, sc, x), p => s => dy => g2 => attn_b(n, w, kvw, b, t, kv, g, hd, sc, s, dy), op => p => g2 => st => T.no_step(Unit, op, p, g2, st), u => Unit{}, p => T.PL{p, Nil{}}, p => xs => off => T.PA{p, xs, off}, p => xs => off => T.PA{p, xs, off}, u => 0, u => Unit{}}

# the same layer with every key visible (main.bend's FullAttention on the device); Attention is untouched, so the
# causal lane's bits stay as they are
def FullAttention(+n: Nat, +w: Nat, +kvw: Nat, +b: Nat, +t: Nat, +kv: Nat, +g: Nat, +hd: Nat, +sc: F32, -e1: {n == Nat.mul(b, t) : Nat}, -e2: {w == Nat.mul(Nat.mul(kv, g), hd) : Nat}, -e3: {kvw == Nat.mul(kv, hd) : Nat}) -> T.Layer<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>, TA.Mat<n, w>, T.AttnS>:
  T.Layer{p => x => attn_f_f(n, w, kvw, b, t, kv, g, hd, sc, x), p => s => dy => g2 => attn_b_f(n, w, kvw, b, t, kv, g, hd, sc, s, dy), op => p => g2 => st => T.no_step(Unit, op, p, g2, st), u => Unit{}, p => T.PL{p, Nil{}}, p => xs => off => T.PA{p, xs, off}, p => xs => off => T.PA{p, xs, off}, u => 0, u => Unit{}}

# ---- MSE on the device. main.bend's MSE writes each gradient cell 2 (y - t) / (n·c) over y and sums the squares with
# tree_sum, whose passes add neighbouring pairs; its first p passes carry no odd cell when 2^p divides the count, so a
# leaf that sums a block of 2^p squares as a balanced tree of pairs gets exactly the number those passes leave at the
# block's place. The leaves do that on the device (y written in place), and the host finishes tree_sum over the
# count / 2^p block sums: the same bits as main.bend's MSE, with only the block sums read back. ----

type EMS is Data:
  EMS{nb: U32, p: Nat, bs: U32, kk: F32}

type MS is Type:
  MS{y: Array<F32>, t: Array<F32>, s: F32}

def ms_add(+s: F32, r: MS) -> MS:
  match r:
    case MS{y, t, +s2}: MS{y, t, (s + s2 : F32)}

def ms_then(r: MS, k: @+s: F32 -> Array<F32> -> Array<F32> -> MS) -> MS:
  match r:
    case MS{y, t, +s}: k(s, y, t)

def ms_cell(+i: U32, +kk: F32, ry: Array<F32> & F32, rt: Array<F32> & F32) -> MS:
  match ry rt:
    case Tuple{y, +a} Tuple{t, +b}: MS{Array.set(F32, y, i, ((a - b : F32) * kk : F32)), t, ((a - b : F32) * (a - b : F32) : F32)}

# the squares of the block of 2^p cells from i summed as a balanced tree of pairs (h = 2^(p-1)), gradients written
def ms_blk(p: Nat, +i: U32, +h: U32, +kk: F32, y: Array<F32>, t: Array<F32>) -> MS:
  match p:
    case 0n: ms_cell(i, kk, Array.get(F32, y, i), Array.get(F32, t, i))
    case 1n++q: ms_then(ms_blk(q, i, U32.shr(h), kk, y, t), +s => y2 => t2 => ms_add(s, ms_blk(q, (i + h : U32), U32.shr(h), kk, y2, t2)))

def ms_put(+t: U32, ps: Array<F32>, r: MS) -> TG.O2:
  match r:
    case MS{y, tt, +s}: TG.O2{y, Array.set(F32, ps, t, s)}

def ms_if(ok: Bool, +t: U32, +p: Nat, +bs: U32, +kk: F32, tg: Array<F32>, y: Array<F32>, ps: Array<F32>) -> TG.O2:
  match ok:
    case True{}: ms_put(t, ps, ms_blk(p, (t * bs : U32), U32.shr(bs), kk, y, tg))
    case False{}: TG.O2{y, ps}

# x1 = the target; y written in place with the gradient, ps[t] = leaf t's block sum (one leaf a block)
def lf_mse(+t: U32, +l: U32, +e: EMS, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match e o:
    case EMS{+nb, +p, +bs, +kk} TG.O2{y, ps}: ms_if(U32.is_lt(t, nb), t, p, bs, kk, x1, y, ps)

# the largest p <= k with 2^p dividing m (m > 0)
def ms_p(k: Nat, +m: U32) -> Nat:
  match k:
    case 0n: 0n
    # bend-lint: disable-next bend-lint-rules/performance/eager_branch -- a loop of at most 32 U32 steps on the host, once per bang launch not-expected-because: a launch costs about 1 ms, the whole walk well under a microsecond
    case 1n+q: Bool.pick(Nat, U32.is_eq(U32.mod(m, 2), 0), 1n+ms_p(q, U32.div(m, 2)), 0n)

def mse_fin(-n: Nat, -c: Nat, +nb: U32, +nc: F32, q: TG.R2) -> T.LossOut<TA.Mat<n, c>>:
  match q:
    case TG.R2{x1, x2, x3, x4, TG.O2{y, ps}}: T.LossOut{(T.tree_sum(nb, ps) / nc : F32), TA.Mat{y}}

def mse_go(+n: Nat, +c: Nat, +m: U32, +p: Nat, y: Array<F32>, t: Array<F32>) -> T.LossOut<TA.Mat<n, c>>:
  mse_fin(n, c, U32.shrn(m, p), F32.from_nat(Nat.mul(n, c)), TG.run2(~EMS, ~lf_mse, TA.cap_depth(U32.to_nat(U32.shrn(m, p))), EMS{U32.shrn(m, p), p, U32.pow(2, p), (2.0 / F32.from_nat(Nat.mul(n, c)) : F32)}, t, nn(Unit{}), nn(Unit{}), nn(Unit{}), y, T.zeros_a(U32.to_nat(U32.shrn(m, p)))))

# mean squared error over every number (main.bend's MSE, the same bits)
def MSE(+n: Nat, +c: Nat, y: TA.Mat<n, c>, t: TA.Mat<n, c>) -> T.LossOut<TA.Mat<n, c>>:
  match y t:
    case TA.Mat{ya} TA.Mat{ta}: mse_go(n, c, U32.from_nat(Nat.mul(n, c)), ms_p(6n, U32.from_nat(Nat.mul(n, c))), ya, ta)

# ---- ids and labels on the device: a list of n Nats as an array of n cells, each holding the id's U32 word as an F32's
# bits (a bit copy, not a conversion, so every U32 id is exact); the count is how many of the list's first n there are ----

def u2f(x: U32) -> F32:
  match x:
    case U32{w}: F32{w}

def f2u(x: F32) -> U32:
  match x:
    case F32{w}: U32{w}

type IA is Type:
  IA{a: Array<F32>, k: Nat}

def ia_go(left: Nat, ids: List<&2, Nat>, +i: U32, k: Nat, a: Array<F32>) -> IA:
  match left ids:
    case 1n+q Con{+id, t}: ia_go(q, t, (i + 1 : U32), 1n+k, Array.set(F32, a, i, u2f(U32.from_nat(id))))
    case _ _: IA{a, k}

def ids_arr(+n: Nat, ids: List<&2, Nat>) -> IA:
  ia_go(n, ids, 0, 0n, T.zeros_a(n))

# ---- Embedding: a leaf a column j of the table (d of them), each looping over the ids in order: the forward pass
# copies e[id_i, j] into row i, the backward adds dy[i, j] into g[id_i, j] as main.bend's emb_add does (g + dy), one id
# after the other, so every cell of the gradient gets its rows added in main.bend's order, with no two leaves writing
# one cell. Neighbouring lanes read neighbouring cells. ----

type EEM is Data:
  EEM{k: Nat, d: U32}

type ES3 is Type:
  ES3{ids: Array<F32>, a: Array<F32>, o: Array<F32>}

def ef_3(+i: U32, +j: U32, +d: U32, ids: Array<F32>, o: Array<F32>, r: Array<F32> & F32) -> ES3:
  match r:
    case Tuple{e, +x}: ES3{ids, e, Array.set(F32, o, ((i * d : U32) + j : U32), x)}

def ef_2(+i: U32, +j: U32, +d: U32, e: Array<F32>, o: Array<F32>, r: Array<F32> & F32) -> ES3:
  match r:
    case Tuple{ids, +v}: ef_3(i, j, d, ids, o, Array.get(F32, e, ((f2u(v) * d : U32) + j : U32)))

# o[i, j] = e[ids[i], j]
def ef_cell(+i: U32, +j: U32, +d: U32, st: ES3) -> ES3:
  match st:
    case ES3{ids, e, o}: ef_2(i, j, d, e, o, Array.get(F32, ids, i))

def ef_loop(k: Nat, +i: U32, +j: U32, +d: U32, st: ES3) -> ES3:
  match k:
    case 0n: st
    case 1n+q: ef_loop(q, (i + 1 : U32), j, d, ef_cell(i, j, d, st))

def es3_o(st: ES3) -> Array<F32>:
  match st:
    case ES3{ids, a, o}: o

def ef_if(ok: Bool, +t: U32, +k: Nat, +d: U32, e: Array<F32>, ids: Array<F32>, o: Array<F32>) -> Array<F32>:
  match ok:
    case True{}: es3_o(ef_loop(k, 0, t, d, ES3{ids, e, o}))
    case False{}: o

# x1 = the table, x2 = the ids; o (made on the device, zeros) gets the rows
def lf_embf(+t: U32, +l: U32, +e: EEM, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  match e:
    case EEM{+k, +d}: ef_if(U32.is_lt(t, d), t, k, d, x1, x2, o)

def eb_4(+gi: U32, ids: Array<F32>, g: Array<F32>, +a: F32, r: Array<F32> & F32) -> ES3:
  match r:
    case Tuple{dy, +b}: ES3{ids, dy, Array.set(F32, g, gi, (a + b : F32))}

def eb_3(+i: U32, +j: U32, +d: U32, +gi: U32, ids: Array<F32>, dy: Array<F32>, r: Array<F32> & F32) -> ES3:
  match r:
    case Tuple{g, +a}: eb_4(gi, ids, g, a, Array.get(F32, dy, ((i * d : U32) + j : U32)))

def eb_2(+i: U32, +j: U32, +d: U32, dy: Array<F32>, g: Array<F32>, r: Array<F32> & F32) -> ES3:
  match r:
    case Tuple{ids, +v}: eb_3(i, j, d, ((f2u(v) * d : U32) + j : U32), ids, dy, Array.get(F32, g, ((f2u(v) * d : U32) + j : U32)))

# g[ids[i], j] = g[ids[i], j] + dy[i, j]
def eb_cell(+i: U32, +j: U32, +d: U32, st: ES3) -> ES3:
  match st:
    case ES3{ids, dy, g}: eb_2(i, j, d, dy, g, Array.get(F32, ids, i))

def eb_loop(k: Nat, +i: U32, +j: U32, +d: U32, st: ES3) -> ES3:
  match k:
    case 0n: st
    case 1n+q: eb_loop(q, (i + 1 : U32), j, d, eb_cell(i, j, d, st))

def eb_if(ok: Bool, +t: U32, +k: Nat, +d: U32, dy: Array<F32>, ids: Array<F32>, g: Array<F32>) -> Array<F32>:
  match ok:
    case True{}: es3_o(eb_loop(k, 0, t, d, ES3{ids, dy, g}))
    case False{}: g

# x1 = dy, x2 = the ids; the gradient g, in place
def lf_embb(+t: U32, +l: U32, +e: EEM, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, g: Array<F32>) -> Array<F32>:
  match e:
    case EEM{+k, +d}: eb_if(U32.is_lt(t, d), t, k, d, x1, x2, g)

def emb_f3(-n: Nat, -v: Nat, -d: Nat, +ids: List<&2, Nat>, q: TG.R1) -> T.Fwd<TA.Mat<v, d>, TA.Mat<n, d>, List<&2, Nat>>:
  match q:
    case TG.R1{x1, x2, x3, x4, o}: T.Fwd{TA.Mat{x1}, TA.Mat{o}, ids}

def emb_f2(+n: Nat, +v: Nat, +d: Nat, +ids: List<&2, Nat>, ea: Array<F32>, r: IA) -> T.Fwd<TA.Mat<v, d>, TA.Mat<n, d>, List<&2, Nat>>:
  match r:
    case IA{ia, +k}: emb_f3(n, v, d, ids, TG.run1_new(~EEM, ~lf_embf, TA.cap_depth(d), EEM{k, U32.from_nat(d)}, ea, ia, nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(n, d))))

def emb_f(+n: Nat, +v: Nat, +d: Nat, +ids: List<&2, Nat>, e: TA.Mat<v, d>) -> T.Fwd<TA.Mat<v, d>, TA.Mat<n, d>, List<&2, Nat>>:
  match e:
    case TA.Mat{ea}: emb_f2(n, v, d, ids, ea, ids_arr(n, ids))

def emb_b3(-v: Nat, -d: Nat, e: TA.Mat<v, d>, q: TG.R1) -> T.Bwd<TA.Mat<v, d>, List<&2, Nat>>:
  match q:
    case TG.R1{x1, x2, x3, x4, g}: T.Bwd{e, Nil{}, TA.Mat{g}}

def emb_b2(+v: Nat, +d: Nat, e: TA.Mat<v, d>, da: Array<F32>, ga: Array<F32>, r: IA) -> T.Bwd<TA.Mat<v, d>, List<&2, Nat>>:
  match r:
    case IA{ia, +k}: emb_b3(v, d, e, TG.run1(~EEM, ~lf_embb, TA.cap_depth(d), EEM{k, U32.from_nat(d)}, da, ia, nn(Unit{}), nn(Unit{}), ga))

def emb_bwd(+n: Nat, +v: Nat, +d: Nat, e: TA.Mat<v, d>, ids: List<&2, Nat>, dy: TA.Mat<n, d>, g: TA.Mat<v, d>) -> T.Bwd<TA.Mat<v, d>, List<&2, Nat>>:
  match dy g:
    case TA.Mat{da} TA.Mat{ga}: emb_b2(v, d, e, da, ga, ids_arr(n, ids))

# a table of v rows of d numbers, looked up by n ids (main.bend's Embedding, the same bits); its step on the device
def Embedding(+n: Nat, +v: Nat, +d: Nat) -> T.Layer<TA.Mat<v, d>, List<&2, Nat>, TA.Mat<n, d>, List<&2, Nat>>:
  T.Layer{p => x => emb_f(n, v, d, x, p), p => s => dy => g => emb_bwd(n, v, d, p, s, dy, g), op => p => g => st => mat_step(v, d, op, p, g, st), u => TA.Mat.zeros(v, d), p => T.Mat.dump(v, d, p), p => xs => off => T.Mat.restore(v, d, p, xs, off), p => xs => off => T.Mat.store(v, d, p, xs, off), u => U32.from_nat(Nat.mul(v, d)), u => TA.Mat.zeros(v, d)}

# ---- cross-entropy on the device, the same numbers as main.bend's CrossEntropy (but CUDA's exp on the GPU), in four
# bangs; only 3 numbers a row come back to the host, and the gradient stays on the device:
# 1. a leaf a row: its max m by main.bend's pmax0 (the same order of comparisons) and x[y] - m;
# 2. a leaf for each block of 2^p cells of a row (2^p dividing c, p <= 9): e = exp(x - m) written over each cell, as
#    pexp writes it, and the block's sum as a balanced tree of pairs. tree_sum's first p passes over a row add exactly
#    these pairs (no odd cell is carried while 2^p divides the count), so a block's sum is the number they leave there;
# 3. a leaf a row: tree_sum's remaining passes over its c / 2^p block sums (tnode below), which is s, cesm's sum;
# 4. a leaf for 2^14 cells at a time: ((e / s) - [j == y]) / n, pdiv's and ce_g's two expressions.
# The host takes log(s) and adds the rows' terms in order from 0.0, as ce_rows does. Rows past the labels are left as
# they are, as in main.bend; labels past the n rows are not read (main.bend would write past the matrix). ----

type TS is Type:
  TS{a: Array<F32>, s: F32}

def ts_leaf(r: Array<F32> & F32) -> TS:
  match r:
    case Tuple{a, +x}: TS{a, x}

def ts_plus(+s: F32, r: TS) -> TS:
  match r:
    case TS{a, +s2}: TS{a, (s + s2 : F32)}

def ts_then(r: TS, k: @+s: F32 -> Array<F32> -> TS) -> TS:
  match r:
    case TS{a, +s}: k(s, a)

# tree_sum of the len cells from lo, read in place: a node l passes above the cells sums its left child (the first h =
# 2^(l-1) cells) and its right child (the rest) when there is a rest (big = h < len), and is its left child otherwise
# (tree_sum's odd last cell carried up a pass)
def tnode(l: Nat, big: Bool, +lo: U32, +len: U32, +h: U32, a: Array<F32>) -> TS:
  match l big:
    case 0n _: ts_leaf(Array.get(F32, a, lo))
    case 1n++q True{}: ts_then(tnode(q, U32.is_lt(U32.shr(h), h), lo, h, U32.shr(h), a), +s => a2 => ts_plus(s, tnode(q, U32.is_lt(U32.shr(h), (len - h : U32)), (lo + h : U32), (len - h : U32), U32.shr(h), a2)))
    case 1n+q False{}: tnode(q, U32.is_lt(U32.shr(h), len), lo, len, U32.shr(h), a)

# the passes tree_sum makes over m cells: the smallest l with 2^l >= m (f is fuel)
def ts_lv(f: Nat, +m: U32, +p: U32) -> Nat:
  match f:
    case 0n: 0n
    # bend-lint: disable-next bend-lint-rules/performance/eager_branch -- a loop of at most 32 U32 steps on the host, once per bang launch not-expected-because: a launch costs about 1 ms, the whole walk well under a microsecond
    case 1n+q: Bool.pick(Nat, U32.is_lt(p, m), 1n+ts_lv(q, m, (p * 2 : U32)), 0n)

# the host's part, row by row in order: loss - ((x[y] - m) - log(s)), or main.bend's clamped term for a label past the
# last class
type LS is Type:
  LS{a: Array<F32>, l: F32}

def ce_t2(ok: Bool, +loss: F32, +xm: F32, r: Array<F32> & F32) -> LS:
  match ok r:
    case True{} Tuple{a, +s}: LS{a, (loss - (xm - F32.log(s) : F32) : F32)}
    case False{} Tuple{a, s}: LS{a, (loss - F32.log(F32.max(0.0, 0.000000000001)) : F32)}

def ce_g4(+n: Nat, -c: Nat, z: Array<F32>, r: LS) -> T.LossOut<TA.Mat<n, c>>:
  match r:
    case LS{a, +l}: T.LossOut{(l / F32.from_nat(n) : F32), TA.Mat{z}}

# 1. a leaf a row: st[3t] = x[y] - m, st[3t + 1] = m (x[y] read only when y is a class)
type EC1 is Data:
  EC1{k: U32, c1: Nat, c32: U32}

def c1_3(+t: U32, +m: F32, st: Array<F32>, r: Array<F32> & F32) -> Array<F32>:
  match r:
    case Tuple{z, +xy}: Array.set(F32, Array.set(F32, st, (t * 3 : U32), (xy - m : F32)), ((t * 3 : U32) + 1 : U32), m)

def c1_2(ok: Bool, +t: U32, +off: U32, +y: U32, st: Array<F32>, r: T.AS) -> Array<F32>:
  match ok r:
    case True{} T.AS{z, +m}: c1_3(t, m, st, Array.get(F32, z, (off + y : U32)))
    case False{} T.AS{z, +m}: c1_3(t, m, st, Tuple{z, 0.0})

def c1_1(+t: U32, +off: U32, +c1: Nat, +c32: U32, z: Array<F32>, st: Array<F32>, r: Array<F32> & F32) -> Array<F32>:
  match r:
    case Tuple{la, +yv}: c1_2(U32.is_lt(f2u(yv), c32), t, off, f2u(yv), st, T.pmax0(c1, off, Array.get(F32, z, off)))

def c1_if(ok: Bool, +t: U32, +c1: Nat, +c32: U32, lab: Array<F32>, z: Array<F32>, st: Array<F32>) -> Array<F32>:
  match ok:
    case True{}: c1_1(t, (t * c32 : U32), c1, c32, z, st, Array.get(F32, lab, t))
    case False{}: st

def lf_c1(+t: U32, +l: U32, +e: EC1, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, st: Array<F32>) -> Array<F32>:
  match e:
    case EC1{+k, +c1, +c32}: c1_if(U32.is_lt(t, k), t, c1, c32, x1, x2, st)

# 2. the 2^l cells from lo: e = exp(x - m) written over each, and their sum as a balanced tree of pairs (h = 2^(l-1))
def tsx_leaf(+lo: U32, +m: F32, r: Array<F32> & F32) -> TS:
  match r:
    case Tuple{a, +x}:
      +e = F32.exp((x - m : F32))
      TS{Array.set(F32, a, lo, e), e}

def tsx(l: Nat, +lo: U32, +h: U32, +m: F32, a: Array<F32>) -> TS:
  match l:
    case 0n: tsx_leaf(lo, m, Array.get(F32, a, lo))
    case 1n++q: ts_then(tsx(q, lo, U32.shr(h), m, a), +s => a2 => ts_plus(s, tsx(q, (lo + h : U32), U32.shr(h), m, a2)))

# the same over 8 cells in straight-line code (no closure a node): e0..e7 written, then ((e0 + e1) + (e2 + e3)) +
# ((e4 + e5) + (e6 + e7)), the balanced tree's three levels
def x8_7(+lo: U32, +m: F32, +e0: F32, +e1: F32, +e2: F32, +e3: F32, +e4: F32, +e5: F32, +e6: F32, r: Array<F32> & F32) -> TS:
  match r:
    case Tuple{a, +x}:
      +e7 = F32.exp((x - m : F32))
      TS{Array.set(F32, a, (lo + 7 : U32), e7), ((((e0 + e1 : F32) + (e2 + e3 : F32) : F32) + ((e4 + e5 : F32) + (e6 + e7 : F32) : F32)) : F32)}

def x8_6(+lo: U32, +m: F32, +e0: F32, +e1: F32, +e2: F32, +e3: F32, +e4: F32, +e5: F32, r: Array<F32> & F32) -> TS:
  match r:
    case Tuple{a, +x}:
      +e = F32.exp((x - m : F32))
      x8_7(lo, m, e0, e1, e2, e3, e4, e5, e, Array.get(F32, Array.set(F32, a, (lo + 6 : U32), e), (lo + 7 : U32)))

def x8_5(+lo: U32, +m: F32, +e0: F32, +e1: F32, +e2: F32, +e3: F32, +e4: F32, r: Array<F32> & F32) -> TS:
  match r:
    case Tuple{a, +x}:
      +e = F32.exp((x - m : F32))
      x8_6(lo, m, e0, e1, e2, e3, e4, e, Array.get(F32, Array.set(F32, a, (lo + 5 : U32), e), (lo + 6 : U32)))

def x8_4(+lo: U32, +m: F32, +e0: F32, +e1: F32, +e2: F32, +e3: F32, r: Array<F32> & F32) -> TS:
  match r:
    case Tuple{a, +x}:
      +e = F32.exp((x - m : F32))
      x8_5(lo, m, e0, e1, e2, e3, e, Array.get(F32, Array.set(F32, a, (lo + 4 : U32), e), (lo + 5 : U32)))

def x8_3(+lo: U32, +m: F32, +e0: F32, +e1: F32, +e2: F32, r: Array<F32> & F32) -> TS:
  match r:
    case Tuple{a, +x}:
      +e = F32.exp((x - m : F32))
      x8_4(lo, m, e0, e1, e2, e, Array.get(F32, Array.set(F32, a, (lo + 3 : U32), e), (lo + 4 : U32)))

def x8_2(+lo: U32, +m: F32, +e0: F32, +e1: F32, r: Array<F32> & F32) -> TS:
  match r:
    case Tuple{a, +x}:
      +e = F32.exp((x - m : F32))
      x8_3(lo, m, e0, e1, e, Array.get(F32, Array.set(F32, a, (lo + 2 : U32), e), (lo + 3 : U32)))

def x8_1(+lo: U32, +m: F32, +e0: F32, r: Array<F32> & F32) -> TS:
  match r:
    case Tuple{a, +x}:
      +e = F32.exp((x - m : F32))
      x8_2(lo, m, e0, e, Array.get(F32, Array.set(F32, a, (lo + 1 : U32), e), (lo + 2 : U32)))

def x8_0(+lo: U32, +m: F32, r: Array<F32> & F32) -> TS:
  match r:
    case Tuple{a, +x}:
      +e = F32.exp((x - m : F32))
      x8_1(lo, m, e, Array.get(F32, Array.set(F32, a, lo, e), (lo + 1 : U32)))

# tsx over 2^(l+3) cells, its last three levels in blocks of 8
def tsx8(l: Nat, +lo: U32, +h: U32, +m: F32, a: Array<F32>) -> TS:
  match l:
    case 0n: x8_0(lo, m, Array.get(F32, a, lo))
    case 1n++q: ts_then(tsx8(q, lo, U32.shr(h), m, a), +s => a2 => ts_plus(s, tsx8(q, (lo + h : U32), U32.shr(h), m, a2)))

# a leaf takes the blocks b, b + l, .. of the nb = rows * per; block b is row b / per, cells (b % per) * 2^p on
type EC2 is Data:
  EC2{nb: U32, per: U32, p: Nat, bsz: U32, c32: U32}

type C3S is Type:
  C3S{a: Array<F32>, b: Array<F32>, c: Array<F32>}

def c2_put(+b: U32, st: Array<F32>, bs: Array<F32>, r: TS) -> C3S:
  match r:
    case TS{z, +s}: C3S{st, z, Array.set(F32, bs, b, s)}

def c2_m(b8: Bool, +b: U32, +lo: U32, +p: Nat, +h: U32, z: Array<F32>, bs: Array<F32>, r: Array<F32> & F32) -> C3S:
  match b8 r:
    case True{} Tuple{st, +m}: c2_put(b, st, bs, tsx8(Nat.sub(p, 3n), lo, h, m, z))
    case False{} Tuple{st, +m}: c2_put(b, st, bs, tsx(p, lo, h, m, z))

def c2_cell(+b: U32, +per: U32, +p: Nat, +bsz: U32, +c32: U32, s: C3S) -> C3S:
  match s:
    case C3S{st, z, bs}: c2_m(Nat.is_le(3n, p), b, ((U32.div(b, per) * c32 : U32) + (U32.mod(b, per) * bsz : U32) : U32), p, U32.shr(bsz), z, bs, Array.get(F32, st, ((U32.div(b, per) * 3 : U32) + 1 : U32)))

def c2_loop(k: Nat, +b: U32, +l: U32, +per: U32, +p: Nat, +bsz: U32, +c32: U32, s: C3S) -> C3S:
  match k:
    case 0n: s
    case 1n+q: c2_loop(q, (b + l : U32), l, per, p, bsz, c32, c2_cell(b, per, p, bsz, c32, s))

def c2_o(s: C3S) -> TG.O2:
  match s:
    case C3S{st, z, bs}: TG.O2{z, bs}

def lf_c2(+t: U32, +l: U32, +e: EC2, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: TG.O2) -> TG.O2:
  match e o:
    case EC2{+nb, +per, +p, +bsz, +c32} TG.O2{z, bs}: c2_o(c2_loop(TG.share(t, nb, l), t, l, per, p, bsz, c32, C3S{x1, z, bs}))

# 3. a leaf a row: st[3t + 2] = s, tree_sum's remaining passes over the row's per block sums
type EC3 is Data:
  EC3{k: U32, per: U32, tl: Nat, th: U32}

def c3_put(+t: U32, st: Array<F32>, r: TS) -> Array<F32>:
  match r:
    case TS{bs, +s}: Array.set(F32, st, ((t * 3 : U32) + 2 : U32), s)

def c3_if(ok: Bool, +t: U32, +per: U32, +tl: Nat, +th: U32, bs: Array<F32>, st: Array<F32>) -> Array<F32>:
  match ok:
    case True{}: c3_put(t, st, tnode(tl, U32.is_lt(th, per), (t * per : U32), per, th, bs))
    case False{}: st

def lf_c3(+t: U32, +l: U32, +e: EC3, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, st: Array<F32>) -> Array<F32>:
  match e:
    case EC3{+k, +per, +tl, +th}: c3_if(U32.is_lt(t, k), t, per, tl, th, x1, st)

# 4. element-wise over the first k rows: z[i] = ((e / s) - [j == y]) / nf, j = i % c, s and y of row i / c
type EC4 is Data:
  EC4{n: U32, c32: U32, nf: F32}

def c4_4(+i: U32, +j: U32, +y: U32, +s: F32, +nf: F32, lab: Array<F32>, st: Array<F32>, r: Array<F32> & F32) -> C3S:
  match r:
    case Tuple{z, +x}: C3S{lab, st, Array.set(F32, z, i, (((x / s : F32) - T.hit(U32.is_eq(j, y)) : F32) / nf : F32))}

def c4_3(+i: U32, +j: U32, +y: U32, +nf: F32, lab: Array<F32>, z: Array<F32>, r: Array<F32> & F32) -> C3S:
  match r:
    case Tuple{st, +s}: c4_4(i, j, y, s, nf, lab, st, Array.get(F32, z, i))

def c4_2(+i: U32, +row: U32, +j: U32, +nf: F32, st: Array<F32>, z: Array<F32>, r: Array<F32> & F32) -> C3S:
  match r:
    case Tuple{lab, +yv}: c4_3(i, j, f2u(yv), nf, lab, z, Array.get(F32, st, ((row * 3 : U32) + 2 : U32)))

def c4_cell(+i: U32, +c32: U32, +nf: F32, s: C3S) -> C3S:
  match s:
    case C3S{lab, st, z}: c4_2(i, U32.div(i, c32), (i - (U32.div(i, c32) * c32 : U32) : U32), nf, st, z, Array.get(F32, lab, U32.div(i, c32)))

def c4_loop(k: Nat, +i: U32, +l: U32, +c32: U32, +nf: F32, s: C3S) -> C3S:
  match k:
    case 0n: s
    case 1n+q: c4_loop(q, (i + l : U32), l, c32, nf, c4_cell(i, c32, nf, s))

def c3s_c(s: C3S) -> Array<F32>:
  match s:
    case C3S{a, b, c}: c

def lf_c4(+t: U32, +l: U32, +e: EC4, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, z: Array<F32>) -> Array<F32>:
  match e:
    case EC4{+n, +c32, +nf}: c3s_c(c4_loop(TG.share(t, n, l), t, l, c32, nf, C3S{x1, x2, z}))

# the host's part over st, row by row
def cx_t1(ok: Bool, +i: U32, +loss: F32, r: Array<F32> & F32) -> LS:
  match r:
    case Tuple{a, +xm}: ce_t2(ok, loss, xm, Array.get(F32, a, ((i * 3 : U32) + 2 : U32)))

def cx_ls(left: Nat, ls: List<&2, Nat>, +i: U32, +c: Nat, r: LS) -> LS:
  match left ls r:
    case 1n+q Con{+y, t} LS{a, +loss}: cx_ls(q, t, (i + 1 : U32), c, cx_t1(Nat.is_le(1n+y, c), i, loss, Array.get(F32, a, (i * 3 : U32))))
    case _ _ r: r

def cx_5(+n: Nat, +c: Nat, +labels: List<&2, Nat>, +k: Nat, q: TG.R1) -> T.LossOut<TA.Mat<n, c>>:
  match q:
    case TG.R1{x1, x2, x3, x4, z}: ce_g4(n, c, z, cx_ls(k, labels, 0, c, LS{x2, 0.0}))

def cx_4(+n: Nat, +c: Nat, +labels: List<&2, Nat>, +k: Nat, la: Array<F32>, z: Array<F32>, q: TG.R1) -> T.LossOut<TA.Mat<n, c>>:
  match q:
    case TG.R1{x1, x2, x3, x4, st}: cx_5(n, c, labels, k, TG.run1(~EC4, ~lf_c4, TG.depth(Nat.mul(k, c)), EC4{U32.from_nat(Nat.mul(k, c)), U32.from_nat(c), F32.from_nat(n)}, la, st, nn(Unit{}), nn(Unit{}), z))

def cx_3(+n: Nat, +c: Nat, +labels: List<&2, Nat>, +k: Nat, +per: U32, la: Array<F32>, q: TG.R2) -> T.LossOut<TA.Mat<n, c>>:
  match q:
    case TG.R2{st, x2, x3, x4, TG.O2{z, bs}}:
      +lv = ts_lv(32n, per, 1)
      cx_4(n, c, labels, k, la, z, TG.run1(~EC3, ~lf_c3, TA.cap_depth(k), EC3{U32.from_nat(k), per, lv, U32.shr(U32.pow(2, lv))}, bs, nn(Unit{}), nn(Unit{}), nn(Unit{}), st))

def cx_2(+n: Nat, +c: Nat, +labels: List<&2, Nat>, +k: Nat, +p: Nat, q: TG.R1) -> T.LossOut<TA.Mat<n, c>>:
  match q:
    case TG.R1{la, z, x3, x4, st}: cx_3(n, c, labels, k, U32.shrn(U32.from_nat(c), p), la, TG.run2(~EC2, ~lf_c2, TG.depth(Nat.mul(k, U32.to_nat(U32.shrn(U32.from_nat(c), p)))), EC2{(U32.from_nat(k) * U32.shrn(U32.from_nat(c), p) : U32), U32.shrn(U32.from_nat(c), p), p, U32.pow(2, p), U32.from_nat(c)}, st, nn(Unit{}), nn(Unit{}), nn(Unit{}), z, T.zeros_a(Nat.mul(k, U32.to_nat(U32.shrn(U32.from_nat(c), p))))))

def cx_1(+n: Nat, +c: Nat, +labels: List<&2, Nat>, z: Array<F32>, r: IA) -> T.LossOut<TA.Mat<n, c>>:
  match r:
    case IA{la, +k}: cx_2(n, c, labels, k, ms_p(9n, U32.from_nat(c)), TG.run1(~EC1, ~lf_c1, TA.cap_depth(n), EC1{U32.from_nat(k), Nat.sub(c, 1n), U32.from_nat(c)}, la, z, nn(Unit{}), nn(Unit{}), T.zeros_a(Nat.mul(3n, n))))

# cross-entropy over n rows of c classes against the labels (main.bend's CrossEntropy; its bits but CUDA's exp)
def CrossEntropy(+n: Nat, +c: Nat, z: TA.Mat<n, c>, +labels: List<&2, Nat>) -> T.LossOut<TA.Mat<n, c>>:
  match z:
    case TA.Mat{d}: cx_1(n, c, labels, d, ids_arr(n, labels))

# ---- conv on the device: im2col, col2im and Conv2d, with main.bend's index arithmetic and bits ----
#
# im2col is a cell bang: cell e of the n·oh·ow rows of c·k·k numbers is one number, read from the image cell main.bend's
# p_src names (or 0 outside the window, as p_rc gives). col2im is a cell bang over the n·h·w·c image cells: a leaf sums
# the patches that read its cell, stepping oy and then ox in increasing raster order, which is the order main.bend's
# c2_go adds them in (one pass over the patches, j = pos·c·k·k + i increasing), so its sums have main.bend's bits. The
# stride is s = 1n + s1, as in main.bend.
#
# A cell may be read by up to ceil(k / s) patches along each axis, so each axis walks k candidates (the most) and a
# candidate that is not a patch is skipped: with s = k there is exactly one candidate, the round trip the probe and
# (at k = 1) the law conv_roundtrip state.

type EIC is Data:
  EIC{n: U32, h: U32, w: U32, c: U32, k: U32, p: U32, s: U32, oh: U32, ow: U32, per: U32, ckk: U32}

# one input array and one output array, threaded through a bang's cells (arrays are linear in Bend)
type CIC is Type:
  CIC{d: Array<F32>, o: Array<F32>}

# the gathered matrix's cells, and a col2im cell's running sum
type GIS is Type:
  GIS{d: Array<F32>, o: Array<F32>, acc: F32}

def eic(+n: Nat, +h: Nat, +w: Nat, +c: Nat, +k: Nat, +p: Nat, +s: Nat) -> EIC:
  EIC{U32.from_nat(n), U32.from_nat(h), U32.from_nat(w), U32.from_nat(c), U32.from_nat(k), U32.from_nat(p), U32.from_nat(s), U32.from_nat(T.ocount(h, p, k, s)), U32.from_nat(T.ocount(w, p, k, s)), U32.from_nat(Nat.mul(T.ocount(h, p, k, s), T.ocount(w, p, k, s))), U32.from_nat(Nat.mul(c, Nat.mul(k, k)))}

def eic_n(+g: EIC) -> U32:
  match g:
    case EIC{+n, +h, +w, +c, +k, +p, +s, +oh, +ow, +per, +ckk}: ((n * per : U32) * ckk : U32)

# the cell a read hands back, written at e
def i2c_set(+e: U32, r: Array<F32> & F32, o: Array<F32>) -> CIC:
  match r:
    case Tuple{d, +x}: CIC{d, Array.set(F32, o, e, x)}

# cell e = the value at src when the window is inside, else 0.0 (as p_rc gives it)
def i2c_put(+e: U32, ok: Bool, +src: U32, s: CIC) -> CIC:
  match ok s:
    case True{} CIC{d, o}:
      i2c_set(e, Array.get(F32, d, src), o)
    case False{} CIC{d, o}:
      CIC{d, Array.set(F32, o, e, 0.0)}

def i2c_cell(+e: U32, +g: EIC, s: CIC) -> CIC:
  match g s:
    case EIC{+n, +h, +w, +c, +k, +p, +s, +oh, +ow, +per, +ckk} CIC{d, o}:
      +kk = (k * k : U32)
      +pos = U32.div(e, ckk)
      +i = U32.mod(e, ckk)
      +ch = U32.div(i, kk)
      +rem = U32.mod(i, kk)
      +ky = U32.div(rem, k)
      +kx = U32.mod(rem, k)
      +b = U32.div(pos, per)
      +r = U32.mod(pos, per)
      +oy = U32.div(r, ow)
      +ox = U32.mod(r, ow)
      +my = (oy * s : U32)
      +mx = (ox * s : U32)
      +iy = ((my + ky : U32) - p : U32)
      +ix = ((mx + kx : U32) - p : U32)
      +src = (((((b * h : U32) + iy : U32) * w : U32) + ix : U32) * c : U32)
      +ok1 = Bool.and(U32.is_lt(pos, (n * per : U32)), U32.is_le(p, (my + ky : U32)))
      +ok2 = Bool.and(U32.is_le(p, (mx + kx : U32)), U32.is_lt(iy, h))
      i2c_put(e, Bool.and(ok1, Bool.and(ok2, U32.is_lt(ix, w))), (src + ch : U32), CIC{d, o})

def i2c_loop(k: Nat, +e: U32, +l: U32, +g: EIC, s: CIC) -> CIC:
  match k:
    case 0n: s
    case 1n+q: i2c_loop(q, (e + l : U32), l, g, i2c_cell(e, g, s))

def cic_o(s: CIC) -> Array<F32>:
  match s:
    case CIC{d, o}: o

def lf_i2c(+t: U32, +l: U32, +g: EIC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  cic_o(i2c_loop(TG.share(t, eic_n(g), l), t, l, g, CIC{x1, o}))

def i2c_fin(-n: Nat, -h: Nat, -w: Nat, -c: Nat, -k: Nat, -p: Nat, -s: Nat, r: TG.R1) -> TA.Mat<Nat.mul(n, Nat.mul(T.ocount(h, p, k, s), T.ocount(w, p, k, s))), Nat.mul(c, Nat.mul(k, k))>:
  match r:
    case TG.R1{x1, x2, x3, x4, a}: TA.Mat{a}

# the gathered matrix: n·oh·ow rows of c·k·k numbers (main.bend's im2col)
def im2col(+n: Nat, +h: Nat, +w: Nat, +c: Nat, +k: Nat, +p: Nat, +s: Nat, x: TA.Mat<Nat.mul(n, Nat.mul(h, w)), c>) -> TA.Mat<Nat.mul(n, Nat.mul(T.ocount(h, p, k, s), T.ocount(w, p, k, s))), Nat.mul(c, Nat.mul(k, k))>:
  match x:
    case TA.Mat{d}:
      i2c_fin(n, h, w, c, k, p, s, TG.run1_new(~EIC, ~lf_i2c, TG.depth(Nat.mul(Nat.mul(n, Nat.mul(T.ocount(h, p, k, s), T.ocount(w, p, k, s))), Nat.mul(c, Nat.mul(k, k)))), eic(n, h, w, c, k, p, s), d, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(Nat.mul(n, Nat.mul(T.ocount(h, p, k, s), T.ocount(w, p, k, s))), Nat.mul(c, Nat.mul(k, k))))))

# dp[j] added into the running sum when the candidate is a patch that reads this cell
def gi_put(+a: F32, r: Array<F32> & F32, o: Array<F32>) -> GIS:
  match r:
    case Tuple{d, +v}: GIS{d, o, (a + v : F32)}

def gi_add(ok: Bool, +j: U32, s: GIS) -> GIS:
  match ok s:
    case True{} GIS{d, o, +a}:
      gi_put(a, Array.get(F32, d, j), o)
    case False{} r:
      r

# the candidates along x, in increasing ox: ky is the patch's row offset (from gi_qy)
def gi_qx(k: Nat, +yok: Bool, +qx: U32, +ox0: U32, +oy: U32, +ky: U32, +ix: U32, +b: U32, +ch: U32, +g: EIC, r: GIS) -> GIS:
  match k g:
    case 0n _: r
    case 1n+q EIC{+n, +h, +w, +c, +kn, +p, +s, +oh, +ow, +per, +ckk}:
      +ox = (ox0 + qx : U32)
      +mx = (ox * s : U32)
      +m = (ix + p : U32)
      +ok = Bool.and(Bool.and(U32.is_lt(ox, ow), U32.is_le(mx, m)), U32.is_lt(((m - mx : U32)), kn))
      +pos = ((b * per : U32) + (oy * ow : U32) : U32)
      +pos2 = (pos + ox : U32)
      +kk2 = (kn * kn : U32)
      +j = ((((pos2 * ckk : U32) + (ch * kk2 : U32) : U32) + (ky * kn : U32) : U32) + ((m - mx : U32)) : U32)
      gi_qx(q, yok, (qx + 1 : U32), ox0, oy, ky, ix, b, ch, g, gi_add(Bool.and(yok, ok), j, r))

# the candidates along y, in increasing oy, each running gi_qx in increasing ox
def gi_qy(k: Nat, +qy: U32, +oy0: U32, +ox0: U32, +iy: U32, +ix: U32, +b: U32, +ch: U32, +g: EIC, r: GIS) -> GIS:
  match k g:
    case 0n _: r
    case 1n+q EIC{+n, +h, +w, +c, +kn, +p, +s, +oh, +ow, +per, +ckk}:
      +oy = (oy0 + qy : U32)
      +my = (oy * s : U32)
      +m = (iy + p : U32)
      +ok = Bool.and(Bool.and(U32.is_lt(oy, oh), U32.is_le(my, m)), U32.is_lt(((m - my : U32)), kn))
      gi_qy(q, (qy + 1 : U32), oy0, ox0, iy, ix, b, ch, g, gi_qx(U32.to_nat(kn), ok, 0, ox0, oy, ((m - my : U32)), ix, b, ch, g, r))

def gis_set(+e: U32, s: GIS) -> CIC:
  match s:
    case GIS{d, o, +a}: CIC{d, Array.set(F32, o, e, a)}

# the number col2im writes at image cell e: the sum, in main.bend's order, of the gathered cells that read it
def gi_cell(+e: U32, +g: EIC, s: CIC) -> CIC:
  match g s:
    case EIC{+n, +h, +w, +c, +k, +p, +s, +oh, +ow, +per, +ckk} CIC{d, o}:
      +ch = U32.mod(e, c)
      +q = U32.div(e, c)
      +ix = U32.mod(q, w)
      +q2 = U32.div(q, w)
      +iy = U32.mod(q2, h)
      +b = U32.div(q2, h)
      +my = (iy + p : U32)
      +mx = (ix + p : U32)
      +oy0 = Bool.pick(U32, U32.is_lt(my, k), 0, U32.div(((my + s : U32) - k : U32), s))
      +ox0 = Bool.pick(U32, U32.is_lt(mx, k), 0, U32.div(((mx + s : U32) - k : U32), s))
      gis_set(e, gi_qy(U32.to_nat(k), 0, oy0, ox0, iy, ix, b, ch, g, GIS{d, o, 0.0}))

def gi_loop(k: Nat, +e: U32, +l: U32, +g: EIC, s: CIC) -> CIC:
  match k:
    case 0n: s
    case 1n+q: gi_loop(q, (e + l : U32), l, g, gi_cell(e, g, s))

# the image cells, n·h·w·c of them
def gi_n(+g: EIC) -> U32:
  match g:
    case EIC{+n, +h, +w, +c, +k, +p, +s, +oh, +ow, +per, +ckk}: (((n * h : U32) * w : U32) * c : U32)

def lf_gi(+t: U32, +l: U32, +g: EIC, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  cic_o(gi_loop(TG.share(t, gi_n(g), l), t, l, g, CIC{x1, o}))

def gi_fin(-n: Nat, -h: Nat, -w: Nat, -c: Nat, -k: Nat, -p: Nat, -s: Nat, r: TG.R1) -> TA.Mat<Nat.mul(n, Nat.mul(h, w)), c>:
  match r:
    case TG.R1{x1, x2, x3, x4, a}: TA.Mat{a}

# the gradient of the gather: n·h·w rows of c numbers (main.bend's col2im)
def col2im(+n: Nat, +h: Nat, +w: Nat, +c: Nat, +k: Nat, +p: Nat, +s: Nat, dp: TA.Mat<Nat.mul(n, Nat.mul(T.ocount(h, p, k, s), T.ocount(w, p, k, s))), Nat.mul(c, Nat.mul(k, k))>) -> TA.Mat<Nat.mul(n, Nat.mul(h, w)), c>:
  match dp:
    case TA.Mat{d}:
      gi_fin(n, h, w, c, k, p, s, TG.run1_new(~EIC, ~lf_gi, TG.depth(Nat.mul(Nat.mul(n, Nat.mul(h, w)), c)), eic(n, h, w, c, k, p, s), d, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(Nat.mul(n, Nat.mul(h, w)), c))))

def conv_b2(+n: Nat, +c: Nat, +co: Nat, +k: Nat, +hs: Nat, +ws: Nat, +p: Nat, +s1: Nat, b: T.Bwd<T.Lin<T.ckk(c, k), co>, TA.Mat<Nat.mul(n, T.cohw(k, hs, ws, p, s1)), T.ckk(c, k)>>) -> T.Bwd<T.Lin<T.ckk(c, k), co>, TA.Mat<Nat.mul(n, T.chw(k, hs, ws, p)), c>>:
  match b:
    case T.Bwd{prm, dx, gg}:
      T.Bwd{prm, col2im(n, T.cimg(k, hs, p), T.cimg(k, ws, p), c, k, p, Nat.add(1n, s1), dx), gg}

# Conv2d: device im2col, then the device Linear's products; the backward is the device Linear's, then device col2im.
# The parameters are main.bend's Lin<c·k·k, co>, so lin_step, lin_zeros, lin_dump, lin_load and lin_store serve it as
# they serve Linear. The image's size is the kernel plus a surplus (`hs`/`ws`, main.bend's `cimg`), and the erased
# guards 2p < k + hs and 2p < k + ws keep both sides positive, here as in main.bend.
def Conv2d(+n: Nat, +c: Nat, +co: Nat, +k: Nat, +hs: Nat, +ws: Nat, +p: Nat, +s1: Nat, +par: Nat,
  -eh: {True{} == Nat.is_lt(Nat.mul(2n, p), Nat.add(k, hs)) : Bool},
  -ew: {True{} == Nat.is_lt(Nat.mul(2n, p), Nat.add(k, ws)) : Bool}) -> T.Layer<T.Lin<T.ckk(c, k), co>, TA.Mat<Nat.mul(n, T.chw(k, hs, ws, p)), c>, TA.Mat<Nat.mul(n, T.cohw(k, hs, ws, p, s1)), co>, TA.Mat<Nat.mul(n, T.cohw(k, hs, ws, p, s1)), T.ckk(c, k)>>:
  T.Layer{
    prm => x => lin_fwd(Nat.mul(n, T.cohw(k, hs, ws, p, s1)), T.ckk(c, k), co, prm, im2col(n, T.cimg(k, hs, p), T.cimg(k, ws, p), c, k, p, Nat.add(1n, s1), x)),
    prm => st => dy => gg => conv_b2(n, c, co, k, hs, ws, p, s1, lin_bwd(Nat.mul(n, T.cohw(k, hs, ws, p, s1)), T.ckk(c, k), co, prm, st, dy, gg)),
    op => prm => gg => st => lin_step(T.ckk(c, k), co, op, prm, gg, st),
    u => T.lin_zeros(T.ckk(c, k), co),
    prm => T.lin_dump(T.ckk(c, k), co, prm),
    prm => xs => off => T.lin_load(T.ckk(c, k), co, prm, xs, off),
    prm => xs => off => T.lin_store(T.ckk(c, k), co, prm, xs, off),
    u => U32.from_nat(Nat.mul(co, Nat.add(1n, T.ckk(c, k)))),
    u => T.lin_zeros(T.ckk(c, k), co)}

def convnb_b2(+n: Nat, +c: Nat, +co: Nat, +k: Nat, +hs: Nat, +ws: Nat, +p: Nat, +s1: Nat, b: T.Bwd<TA.Mat<co, T.ckk(c, k)>, TA.Mat<Nat.mul(n, T.cohw(k, hs, ws, p, s1)), T.ckk(c, k)>>) -> T.Bwd<TA.Mat<co, T.ckk(c, k)>, TA.Mat<Nat.mul(n, T.chw(k, hs, ws, p)), c>>:
  match b:
    case T.Bwd{prm, dx, gg}:
      T.Bwd{prm, col2im(n, T.cimg(k, hs, p), T.cimg(k, ws, p), c, k, p, Nat.add(1n, s1), dx), gg}

# Conv2dNB (main.bend's Conv2d without the bias): device im2col, then the device LinearNB's products; the backward is
# the device LinearNB's, then device col2im. The parameters are the co x c·k·k weight alone, so mat_step and
# main.bend's Mat dump, restore and store serve it as they serve LinearNB.
def Conv2dNB(+n: Nat, +c: Nat, +co: Nat, +k: Nat, +hs: Nat, +ws: Nat, +p: Nat, +s1: Nat, +par: Nat,
  -eh: {True{} == Nat.is_lt(Nat.mul(2n, p), Nat.add(k, hs)) : Bool},
  -ew: {True{} == Nat.is_lt(Nat.mul(2n, p), Nat.add(k, ws)) : Bool}) -> T.Layer<TA.Mat<co, T.ckk(c, k)>, TA.Mat<Nat.mul(n, T.chw(k, hs, ws, p)), c>, TA.Mat<Nat.mul(n, T.cohw(k, hs, ws, p, s1)), co>, TA.Mat<Nat.mul(n, T.cohw(k, hs, ws, p, s1)), T.ckk(c, k)>>:
  T.Layer{
    prm => x => T.lnb_f2(Nat.mul(n, T.cohw(k, hs, ws, p, s1)), T.ckk(c, k), co, TG.matmul_nt(Nat.mul(n, T.cohw(k, hs, ws, p, s1)), T.ckk(c, k), co, 0n, im2col(n, T.cimg(k, hs, p), T.cimg(k, ws, p), c, k, p, Nat.add(1n, s1), x), prm)),
    prm => st => dy => gg => convnb_b2(n, c, co, k, hs, ws, p, s1, lnb_b2(Nat.mul(n, T.cohw(k, hs, ws, p, s1)), T.ckk(c, k), co, st, gg, TG.matmul_precise(Nat.mul(n, T.cohw(k, hs, ws, p, s1)), co, T.ckk(c, k), 0n, dy, prm))),
    op => prm => gg => st => mat_step(co, T.ckk(c, k), op, prm, gg, st),
    u => TA.Mat.zeros(co, T.ckk(c, k)),
    prm => T.Mat.dump(co, T.ckk(c, k), prm),
    prm => xs => off => T.Mat.restore(co, T.ckk(c, k), prm, xs, off),
    prm => xs => off => T.Mat.store(co, T.ckk(c, k), prm, xs, off),
    u => U32.from_nat(Nat.mul(co, T.ckk(c, k))),
    u => TA.Mat.zeros(co, T.ckk(c, k))}

# ---- Tile on the device (main.bend's Tile): the forward pass a cell bang over the b·t·c output cells, each copying the
# input cell main.bend's tile_src names, (r / t)·c + k for output row r and column k; the backward a cell bang over the
# b·c input cells, each summing the t rows of dy that read it, i·t .. i·t + t - 1 at its column, from 0.0 in increasing
# row, which is the order main.bend's tile_cells adds them into its zeros. Both passes give main.bend's bits.

type ETI is Data:
  ETI{n: U32, t: U32, c: U32}

def eti(+n: Nat, +t: Nat, +c: Nat) -> ETI:
  ETI{U32.from_nat(n), U32.from_nat(t), U32.from_nat(c)}

# output cell e of row r = e / c, column k = e mod c: the input cell (r / t)·c + k
def tif_cell(+e: U32, +t: U32, +c: U32, s: CIC) -> CIC:
  match s:
    case CIC{d, o}:
      i2c_set(e, Array.get(F32, d, ((U32.div(U32.div(e, c), t) * c : U32) + U32.mod(e, c) : U32)), o)

def tif_loop(k: Nat, +e: U32, +l: U32, +t: U32, +c: U32, s: CIC) -> CIC:
  match k:
    case 0n: s
    case 1n+q: tif_loop(q, (e + l : U32), l, t, c, tif_cell(e, t, c, s))

def lf_tif(+t: U32, +l: U32, +g: ETI, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  match g:
    case ETI{+n, +tt, +c}: cic_o(tif_loop(TG.share(t, n, l), t, l, tt, c, CIC{x1, o}))

# the tile's rows of dy at one column, j stepping by c, added into the running sum in increasing row
def tib_rows(k: Nat, +j: U32, +c: U32, s: GIS) -> GIS:
  match k s:
    case 0n s2: s2
    case 1n+q GIS{dy, dx, +acc}: tib_rows(q, (j + c : U32), c, gi_put(acc, Array.get(F32, dy, j), dx))

# input cell e of image i = e / c, column k = e mod c: the sum of dy's rows i·t .. i·t + t - 1 at column k
def tib_cell(+e: U32, +t: U32, +c: U32, s: CIC) -> CIC:
  match s:
    case CIC{d, o}:
      gis_set(e, tib_rows(U32.to_nat(t), (((U32.div(e, c) * t : U32) * c : U32) + U32.mod(e, c) : U32), c, GIS{d, o, 0.0}))

def tib_loop(k: Nat, +e: U32, +l: U32, +t: U32, +c: U32, s: CIC) -> CIC:
  match k:
    case 0n: s
    case 1n+q: tib_loop(q, (e + l : U32), l, t, c, tib_cell(e, t, c, s))

def lf_tib(+t: U32, +l: U32, +g: ETI, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  match g:
    case ETI{+n, +tt, +c}: cic_o(tib_loop(TG.share(t, n, l), t, l, tt, c, CIC{x1, o}))

def tile_fin(-r: Nat, -c: Nat, q: TG.R1) -> TA.Mat<r, c>:
  match q:
    case TG.R1{x1, x2, x3, x4, a}: TA.Mat{a}

def tile_fwd(+b: Nat, +t: Nat, +c: Nat, m: TA.Mat<b, c>) -> TA.Mat<Nat.mul(b, t), c>:
  match m:
    case TA.Mat{x}:
      tile_fin(Nat.mul(b, t), c, TG.run1_new(~ETI, ~lf_tif, TG.depth(Nat.mul(Nat.mul(b, t), c)), eti(Nat.mul(Nat.mul(b, t), c), t, c), x, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(Nat.mul(b, t), c))))

def tile_bwd(+b: Nat, +t: Nat, +c: Nat, m: TA.Mat<Nat.mul(b, t), c>) -> TA.Mat<b, c>:
  match m:
    case TA.Mat{dy}:
      tile_fin(b, c, TG.run1_new(~ETI, ~lf_tib, TG.depth(Nat.mul(b, c)), eti(Nat.mul(b, c), t, c), dy, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(b, c))))

# b images (rows) of c numbers, each row broadcast over t tokens: Mat<b, c> to Mat<b·t, c> (main.bend's Tile)
def Tile(+b: Nat, +t: Nat, +c: Nat) -> T.Layer<Unit, TA.Mat<b, c>, TA.Mat<Nat.mul(b, t), c>, Unit>:
  T.Layer{p => x => T.Fwd{p, tile_fwd(b, t, c, x), Unit{}}, p => s => dy => g => T.Bwd{p, tile_bwd(b, t, c, dy), g}, op => p => g => st => T.no_step(Unit, op, p, g, st), u => Unit{}, p => T.PL{p, Nil{}}, p => xs => off => T.PA{p, xs, off}, p => xs => off => T.PA{p, xs, off}, u => 0, u => Unit{}}

# ---- MaxPool2d on the device (main.bend's MaxPool2d, #42): the forward pass a cell bang over the n·oh·ow·c output
# cells, each the maximum of its window by main.bend's scan (mp_win: the window's first cell, then every later cell, in
# row-major order, that is greater); the backward a cell bang over the n·h·w·c input cells, each summing dy over the
# windows that read it and whose scan ends on it, stepping oy and then ox in increasing order, which is the order
# main.bend's mp_b_go adds them into its zeros (output cell t increasing). Both passes give main.bend's bits. The
# stride is s itself, as in main.bend, and the state is the input.
#
# A cell may be read by up to ceil(k / s) windows along each axis, so each axis walks k candidates (the most) and a
# candidate that is not a window over the cell is skipped, as col2im does.

type EMP is Data:
  EMP{n: U32, h: U32, w: U32, c: U32, k: U32, s: U32, oh: U32, ow: U32, per: U32}

# a window's scan: the input, the maximum and the plane index (row·w + col) of the first cell that reached it
type MPW is Type:
  MPW{d: Array<F32>, v: F32, i: U32}

# the input, dy and the output of a backward leaf, and one cell's running sum
type MPC is Type:
  MPC{d: Array<F32>, dy: Array<F32>, o: Array<F32>}

type MPS is Type:
  MPS{d: Array<F32>, dy: Array<F32>, o: Array<F32>, acc: F32}

def emp(+n: Nat, +h: Nat, +w: Nat, +c: Nat, +k: Nat, +s: Nat) -> EMP:
  EMP{U32.from_nat(n), U32.from_nat(h), U32.from_nat(w), U32.from_nat(c), U32.from_nat(k), U32.from_nat(s), U32.from_nat(T.mp_oh(h, k, s)), U32.from_nat(T.mp_ow(w, k, s)), U32.from_nat(T.mp_ohw(h, w, k, s))}

# the window whose first cell has plane index p0, from its cell j on (the read in hand): main.bend's mp_win, the first
# cell taken as it is and a later one only when it is greater
def mpw(left: Nat, +j: U32, +k: U32, +w: U32, +c: U32, +base: U32, +p0: U32, +first: Bool, +best: F32, +bi: U32, r: Array<F32> & F32) -> MPW:
  match left r:
    case 0n Tuple{d, +v}:
      +gt = Bool.or(first, F32.is_gt(v, best))
      MPW{d, Bool.pick(F32, gt, v, best), Bool.pick(U32, gt, ((p0 + (U32.div(j, k) * w : U32) : U32) + U32.mod(j, k) : U32), bi)}
    case 1n+q Tuple{d, +v}:
      +gt = Bool.or(first, F32.is_gt(v, best))
      +j2 = (j + 1 : U32)
      +pl = ((p0 + (U32.div(j2, k) * w : U32) : U32) + U32.mod(j2, k) : U32)
      mpw(q, j2, k, w, c, base, p0, False{}, Bool.pick(F32, gt, v, best), Bool.pick(U32, gt, ((p0 + (U32.div(j, k) * w : U32) : U32) + U32.mod(j, k) : U32), bi), Array.get(F32, d, (base + (pl * c : U32) : U32)))

def mpf_set(+e: U32, m: MPW, o: Array<F32>) -> CIC:
  match m:
    case MPW{d, +v, i}: CIC{d, Array.set(F32, o, e, v)}

# output cell e (main.bend's t): channel e mod c of output position (e / c) mod (oh·ow) of image (e / c) / (oh·ow)
def mpf_cell(+e: U32, +g: EMP, s: CIC) -> CIC:
  match g s:
    case EMP{+n, +h, +w, +c, +k, +st, +oh, +ow, +per} CIC{d, o}:
      +cell = U32.div(e, c)
      +r = U32.mod(cell, per)
      +p0 = (((U32.div(r, ow) * st : U32) * w : U32) + (U32.mod(r, ow) * st : U32) : U32)
      +base = ((((U32.div(cell, per) * h : U32) * w : U32) * c : U32) + U32.mod(e, c) : U32)
      mpf_set(e, mpw(U32.to_nat(((k * k : U32) - 1 : U32)), 0, k, w, c, base, p0, True{}, 0.0, 0, Array.get(F32, d, (base + (p0 * c : U32) : U32))), o)

def mpf_loop(k: Nat, +e: U32, +l: U32, +g: EMP, s: CIC) -> CIC:
  match k:
    case 0n: s
    case 1n+q: mpf_loop(q, (e + l : U32), l, g, mpf_cell(e, g, s))

# the output cells, n·oh·ow·c of them
def mpf_n(+g: EMP) -> U32:
  match g:
    case EMP{+n, +h, +w, +c, +k, +st, +oh, +ow, +per}: ((n * per : U32) * c : U32)

def lf_mpf(+t: U32, +l: U32, +g: EMP, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  cic_o(mpf_loop(TG.share(t, mpf_n(g), l), t, l, g, CIC{x1, o}))

def mpf_fin(-n: Nat, -c: Nat, -h: Nat, -w: Nat, -k: Nat, -s1: Nat, r: TG.R1) -> T.Fwd<Unit, TA.Mat<Nat.mul(n, T.mp_ohw(h, w, k, s1)), c>, TA.Mat<Nat.mul(n, Nat.mul(h, w)), c>>:
  match r:
    case TG.R1{x1, x2, x3, x4, a}: T.Fwd{Unit{}, TA.Mat{a}, TA.Mat{x1}}

def mp_fwd(+n: Nat, +c: Nat, +h: Nat, +w: Nat, +k: Nat, +s1: Nat, x: TA.Mat<Nat.mul(n, Nat.mul(h, w)), c>) -> T.Fwd<Unit, TA.Mat<Nat.mul(n, T.mp_ohw(h, w, k, s1)), c>, TA.Mat<Nat.mul(n, Nat.mul(h, w)), c>>:
  match x:
    case TA.Mat{d}:
      mpf_fin(n, c, h, w, k, s1, TG.run1_new(~EMP, ~lf_mpf, TG.depth(Nat.mul(Nat.mul(n, T.mp_ohw(h, w, k, s1)), c)), emp(n, h, w, c, k, s1), d, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(Nat.mul(n, T.mp_ohw(h, w, k, s1)), c))))

# dy[t] added into the running sum when the window's scan ended on this cell
def mpb_add(hit: Bool, +acc: F32, d: Array<F32>, r: Array<F32> & F32, o: Array<F32>) -> MPS:
  match hit r:
    case True{} Tuple{dy, +v}: MPS{d, dy, o, (acc + v : F32)}
    case False{} Tuple{dy, v}: MPS{d, dy, o, acc}

def mpb_hit(+cell: U32, +t: U32, +acc: F32, m: MPW, dy: Array<F32>, o: Array<F32>) -> MPS:
  match m:
    case MPW{d, v, +i}: mpb_add(U32.is_eq(i, cell), acc, d, Array.get(F32, dy, t), o)

# one candidate (oy, ox): when it is a window over the cell, its scan, and dy of its output cell if the scan ended here
def mpb_cand(ok: Bool, +oy: U32, +ox: U32, +cell: U32, +b: U32, +ch: U32, +g: EMP, s: MPS) -> MPS:
  match ok g s:
    case False{} g2 r: r
    case True{} EMP{+n, +h, +w, +c, +k, +st, +oh, +ow, +per} MPS{d, dy, o, +acc}:
      +p0 = (((oy * st : U32) * w : U32) + (ox * st : U32) : U32)
      +base = ((((b * h : U32) * w : U32) * c : U32) + ch : U32)
      +t = ((((b * per : U32) + ((oy * ow : U32) + ox : U32) : U32) * c : U32) + ch : U32)
      mpb_hit(cell, t, acc, mpw(U32.to_nat(((k * k : U32) - 1 : U32)), 0, k, w, c, base, p0, True{}, 0.0, 0, Array.get(F32, d, (base + (p0 * c : U32) : U32))), dy, o)

# the candidates along x, in increasing ox
def mpb_qx(left: Nat, +yok: Bool, +qx: U32, +ox0: U32, +oy: U32, +ix: U32, +cell: U32, +b: U32, +ch: U32, +g: EMP, s: MPS) -> MPS:
  match left g:
    case 0n g2: s
    case 1n+q EMP{+n, +h, +w, +c, +k, +st, +oh, +ow, +per}:
      +ox = (ox0 + qx : U32)
      +mx = (ox * st : U32)
      +ok = Bool.and(Bool.and(U32.is_lt(ox, ow), U32.is_le(mx, ix)), U32.is_lt((ix - mx : U32), k))
      mpb_qx(q, yok, (qx + 1 : U32), ox0, oy, ix, cell, b, ch, g, mpb_cand(Bool.and(yok, ok), oy, ox, cell, b, ch, g, s))

# the candidates along y, in increasing oy, each running mpb_qx in increasing ox
def mpb_qy(left: Nat, +qy: U32, +oy0: U32, +ox0: U32, +iy: U32, +ix: U32, +cell: U32, +b: U32, +ch: U32, +g: EMP, s: MPS) -> MPS:
  match left g:
    case 0n g2: s
    case 1n+q EMP{+n, +h, +w, +c, +k, +st, +oh, +ow, +per}:
      +oy = (oy0 + qy : U32)
      +my = (oy * st : U32)
      +ok = Bool.and(Bool.and(U32.is_lt(oy, oh), U32.is_le(my, iy)), U32.is_lt((iy - my : U32), k))
      mpb_qy(q, (qy + 1 : U32), oy0, ox0, iy, ix, cell, b, ch, g, mpb_qx(U32.to_nat(k), ok, 0, ox0, oy, ix, cell, b, ch, g, s))

def mps_set(+e: U32, s: MPS) -> MPC:
  match s:
    case MPS{d, dy, o, +a}: MPC{d, dy, Array.set(F32, o, e, a)}

# the number the backward writes at input cell e: the sum, in main.bend's order, of dy over the windows that chose it
def mpb_cell(+e: U32, +g: EMP, s: MPC) -> MPC:
  match g s:
    case EMP{+n, +h, +w, +c, +k, +st, +oh, +ow, +per} MPC{d, dy, o}:
      +q = U32.div(e, c)
      +ix = U32.mod(q, w)
      +q2 = U32.div(q, w)
      +iy = U32.mod(q2, h)
      +oy0 = Bool.pick(U32, U32.is_lt(iy, k), 0, U32.div(((iy + st : U32) - k : U32), st))
      +ox0 = Bool.pick(U32, U32.is_lt(ix, k), 0, U32.div(((ix + st : U32) - k : U32), st))
      mps_set(e, mpb_qy(U32.to_nat(k), 0, oy0, ox0, iy, ix, ((iy * w : U32) + ix : U32), U32.div(q2, h), U32.mod(e, c), g, MPS{d, dy, o, 0.0}))

def mpb_loop(k: Nat, +e: U32, +l: U32, +g: EMP, s: MPC) -> MPC:
  match k:
    case 0n: s
    case 1n+q: mpb_loop(q, (e + l : U32), l, g, mpb_cell(e, g, s))

def mpc_o(s: MPC) -> Array<F32>:
  match s:
    case MPC{d, dy, o}: o

# the input cells, n·h·w·c of them
def mpb_n(+g: EMP) -> U32:
  match g:
    case EMP{+n, +h, +w, +c, +k, +st, +oh, +ow, +per}: (((n * h : U32) * w : U32) * c : U32)

# x1 = the input, x2 = dy
def lf_mpb(+t: U32, +l: U32, +g: EMP, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  mpc_o(mpb_loop(TG.share(t, mpb_n(g), l), t, l, g, MPC{x1, x2, o}))

def mpb_fin(-n: Nat, -c: Nat, -h: Nat, -w: Nat, r: TG.R1) -> T.Bwd<Unit, TA.Mat<Nat.mul(n, Nat.mul(h, w)), c>>:
  match r:
    case TG.R1{x1, x2, x3, x4, a}: T.Bwd{Unit{}, TA.Mat{a}, Unit{}}

def mp_bwd(+n: Nat, +c: Nat, +h: Nat, +w: Nat, +k: Nat, +s1: Nat, s: TA.Mat<Nat.mul(n, Nat.mul(h, w)), c>, dy: TA.Mat<Nat.mul(n, T.mp_ohw(h, w, k, s1)), c>) -> T.Bwd<Unit, TA.Mat<Nat.mul(n, Nat.mul(h, w)), c>>:
  match s dy:
    case TA.Mat{sx} TA.Mat{dyd}:
      mpb_fin(n, c, h, w, TG.run1_new(~EMP, ~lf_mpb, TG.depth(Nat.mul(Nat.mul(n, Nat.mul(h, w)), c)), emp(n, h, w, c, k, s1), sx, dyd, nn(Unit{}), nn(Unit{}), TA.cap_depth(Nat.mul(Nat.mul(n, Nat.mul(h, w)), c))))

# n images of h x w pixels and c channels, each channel's k x k windows at stride s1 to their maximum (main.bend's
# MaxPool2d): no parameters, and the input as the state
def MaxPool2d(+n: Nat, +c: Nat, +hs: Nat, +ws: Nat, +k: Nat, +s1: Nat) -> T.Layer<Unit, TA.Mat<Nat.mul(n, Nat.mul(Nat.add(k, hs), Nat.add(k, ws))), c>, TA.Mat<Nat.mul(n, T.mp_ohw(Nat.add(k, hs), Nat.add(k, ws), k, Nat.add(1n, s1))), c>, TA.Mat<Nat.mul(n, Nat.mul(Nat.add(k, hs), Nat.add(k, ws))), c>>:
  T.Layer{u => x => mp_fwd(n, c, Nat.add(k, hs), Nat.add(k, ws), k, Nat.add(1n, s1), x), u => s => dy => g => mp_bwd(n, c, Nat.add(k, hs), Nat.add(k, ws), k, Nat.add(1n, s1), s, dy), op => p => g => st => T.no_step(Unit, op, p, g, st), u => Unit{}, p => T.PL{Unit{}, Nil{}}, p => xs => off => T.PA{Unit{}, xs, off}, p => xs => off => T.PA{Unit{}, xs, off}, u => 0, u => Unit{}}

# ---- Conv1d on the device (main.bend's Conv1d) ----
#
# Device im2col1d, grouped forward/backward (exact main.bend dot/sum order, 0 ULPs on CPU and CUDA GPU) and device
# col2im1d (per-input-cell gather in strictly increasing ox order). Parameters are Lin<cg·k, g·cog>, so lin_step and
# main.bend's Lin helpers serve Conv1d unchanged for every group count g >= 1.

type EIC1 is Data:
  EIC1{n: U32, t: U32, g: U32, cg: U32, k: U32, p: U32, s: U32, d: U32, ek: U32, ot: U32, m: U32, cgk: U32}

def eic1(+ot: Nat, +n: Nat, +t: Nat, +g: Nat, +cg: Nat, +k1: Nat, +p: Nat, +s: Nat, +d1: Nat) -> EIC1:
  +k = Nat.add(1n, k1)
  +d = Nat.add(1n, d1)
  +ek = T.c1eff(k1, d1)
  EIC1{U32.from_nat(n), U32.from_nat(t), U32.from_nat(g), U32.from_nat(cg), U32.from_nat(k), U32.from_nat(p), U32.from_nat(s), U32.from_nat(d), U32.from_nat(ek), U32.from_nat(ot), U32.from_nat(Nat.mul(n, ot)), U32.from_nat(Nat.mul(cg, k))}

def eic1_n(+cfg: EIC1) -> U32:
  match cfg:
    case EIC1{+n, +t, +g, +cg, +k, +p, +s, +d, +ek, +ot, +m, +cgk}: ((g * m : U32) * cgk : U32)

def i2c1_cell(+e: U32, +cfg: EIC1, st: CIC) -> CIC:
  match cfg st:
    case EIC1{+n, +t, +g, +cg, +k, +p, +s, +d, +ek, +ot, +m, +cgk} CIC{arr, o}:
      +row = U32.div(e, cgk)
      +i = U32.mod(e, cgk)
      +gr = U32.div(row, m)
      +pos = U32.mod(row, m)
      +b = U32.div(pos, ot)
      +ox = U32.mod(pos, ot)
      +lc = U32.div(i, k)
      +kt = U32.mod(i, k)
      +raw = ((ox * s : U32) + (kt * d : U32) : U32)
      +ix = (raw - p : U32)
      +ci = (g * cg : U32)
      +src = ((((b * t : U32) + ix : U32) * ci : U32) + ((gr * cg : U32) + lc : U32) : U32)
      +ok = Bool.and(U32.is_lt(gr, g), Bool.and(U32.is_le(p, raw), U32.is_lt(ix, t)))
      i2c_put(e, ok, src, CIC{arr, o})

def i2c1_loop(k: Nat, +e: U32, +l: U32, +cfg: EIC1, st: CIC) -> CIC:
  match k:
    case 0n: st
    case 1n+q: i2c1_loop(q, (e + l : U32), l, cfg, i2c1_cell(e, cfg, st))

def lf_i2c1(+t: U32, +l: U32, +cfg: EIC1, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  cic_o(i2c1_loop(TG.share(t, eic1_n(cfg), l), t, l, cfg, CIC{x1, o}))

def i2c1_fin(-n: Nat, -ot: Nat, -g: Nat, -cg: Nat, -k1: Nat, r: TG.R1) -> TA.Mat<Nat.mul(g, Nat.mul(n, ot)), Nat.mul(cg, Nat.add(1n, k1))>:
  match r:
    case TG.R1{x1, x2, x3, x4, a}: TA.Mat{a}

def im2col1d_windows(+ot: Nat, +n: Nat, +t: Nat, +g: Nat, +cg: Nat, +k1: Nat, +p: Nat, +s: Nat, +d1: Nat, x: TA.Mat<Nat.mul(n, t), Nat.mul(g, cg)>) -> TA.Mat<Nat.mul(g, Nat.mul(n, ot)), Nat.mul(cg, Nat.add(1n, k1))>:
  match x:
    case TA.Mat{arr}:
      +tot = Nat.mul(Nat.mul(g, Nat.mul(n, ot)), Nat.mul(cg, Nat.add(1n, k1)))
      i2c1_fin(n, ot, g, cg, k1, TG.run1_new(~EIC1, ~lf_i2c1, TG.depth(tot), eic1(ot, n, t, g, cg, k1, p, s, d1), arr, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(tot)))

def im2col1d(+n: Nat, +t: Nat, +g: Nat, +cg: Nat, +k1: Nat, +p: Nat, +s: Nat, +d1: Nat, x: TA.Mat<Nat.mul(n, t), Nat.mul(g, cg)>) -> TA.Mat<Nat.mul(g, Nat.mul(n, T.ocount(t, p, T.c1eff(k1, d1), s))), Nat.mul(cg, Nat.add(1n, k1))>:
  im2col1d_windows(T.ocount(t, p, T.c1eff(k1, d1), s), n, t, g, cg, k1, p, s, d1, x)

# col2im1d on device: for input cell (b, ix, gr, lc), scan ox in [ox0 .. ox0 + ek - 1] in strictly increasing order
def gi1_scan(k: Nat, +q: U32, +ox0: U32, +ix: U32, +b: U32, +gr: U32, +lc: U32, +cfg: EIC1, r: GIS) -> GIS:
  match k cfg:
    case 0n _: r
    case 1n+rest EIC1{+n, +t, +g, +cg, +kn, +p, +s, +d, +ek, +ot, +m, +cgk}:
      +ox = (ox0 + q : U32)
      +mx = (ox * s : U32)
      +mt = (ix + p : U32)
      +rem = (mt - mx : U32)
      +ok = Bool.and(Bool.and(U32.is_lt(ox, ot), U32.is_le(mx, mt)), Bool.and(U32.is_lt(rem, ek), U32.is_eq(U32.mod(rem, d), 0)))
      +kt = U32.div(rem, d)
      +row = ((gr * m : U32) + ((b * ot : U32) + ox : U32) : U32)
      +j = ((row * cgk : U32) + ((lc * kn : U32) + kt : U32) : U32)
      gi1_scan(rest, (q + 1 : U32), ox0, ix, b, gr, lc, cfg, gi_add(ok, j, r))

def gi1_cell(+e: U32, +cfg: EIC1, st: CIC) -> CIC:
  match cfg st:
    case EIC1{+n, +t, +g, +cg, +k, +p, +s, +d, +ek, +ot, +m, +cgk} CIC{arr, o}:
      +ci = (g * cg : U32)
      +ch = U32.mod(e, ci)
      +q = U32.div(e, ci)
      +ix = U32.mod(q, t)
      +b = U32.div(q, t)
      +gr = U32.div(ch, cg)
      +lc = U32.mod(ch, cg)
      +mt = (ix + p : U32)
      +ox0 = Bool.pick(U32, U32.is_lt(mt, ek), 0, U32.div(((mt + s : U32) - ek : U32), s))
      gis_set(e, gi1_scan(U32.to_nat(ek), 0, ox0, ix, b, gr, lc, cfg, GIS{arr, o, 0.0}))

def gi1_loop(k: Nat, +e: U32, +l: U32, +cfg: EIC1, st: CIC) -> CIC:
  match k:
    case 0n: st
    case 1n+q: gi1_loop(q, (e + l : U32), l, cfg, gi1_cell(e, cfg, st))

def gi1_n(+cfg: EIC1) -> U32:
  match cfg:
    case EIC1{+n, +t, +g, +cg, +k, +p, +s, +d, +ek, +ot, +m, +cgk}: (((n * t : U32) * g : U32) * cg : U32)

def lf_gi1(+t: U32, +l: U32, +cfg: EIC1, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  cic_o(gi1_loop(TG.share(t, gi1_n(cfg), l), t, l, cfg, CIC{x1, o}))

def gi1_fin(-n: Nat, -t: Nat, -g: Nat, -cg: Nat, r: TG.R1) -> TA.Mat<Nat.mul(n, t), Nat.mul(g, cg)>:
  match r:
    case TG.R1{x1, x2, x3, x4, a}: TA.Mat{a}

def col2im1d_windows(+ot: Nat, +n: Nat, +t: Nat, +g: Nat, +cg: Nat, +k1: Nat, +p: Nat, +s: Nat, +d1: Nat, dp: TA.Mat<Nat.mul(g, Nat.mul(n, ot)), Nat.mul(cg, Nat.add(1n, k1))>) -> TA.Mat<Nat.mul(n, t), Nat.mul(g, cg)>:
  match dp:
    case TA.Mat{arr}:
      +sz = Nat.mul(Nat.mul(n, t), Nat.mul(g, cg))
      gi1_fin(n, t, g, cg, TG.run1_new(~EIC1, ~lf_gi1, TG.depth(sz), eic1(ot, n, t, g, cg, k1, p, s, d1), arr, nn(Unit{}), nn(Unit{}), nn(Unit{}), TA.cap_depth(sz)))

def col2im1d(+n: Nat, +t: Nat, +g: Nat, +cg: Nat, +k1: Nat, +p: Nat, +s: Nat, +d1: Nat, dp: TA.Mat<Nat.mul(g, Nat.mul(n, T.ocount(t, p, T.c1eff(k1, d1), s))), Nat.mul(cg, Nat.add(1n, k1))>) -> TA.Mat<Nat.mul(n, t), Nat.mul(g, cg)>:
  col2im1d_windows(T.ocount(t, p, T.c1eff(k1, d1), s), n, t, g, cg, k1, p, s, d1, dp)

# Grouped forward and backward kernels on device
type EC1G is Data:
  EC1G{m: U32, g: U32, cgk: U32, cog: U32, co: U32}

def ec1g(+m: Nat, +g: Nat, +cgk: Nat, +cog: Nat) -> EC1G:
  EC1G{U32.from_nat(m), U32.from_nat(g), U32.from_nat(cgk), U32.from_nat(cog), U32.from_nat(Nat.mul(g, cog))}

def gc1f_cell(+e: U32, +cfg: EC1G, st: T.C1F) -> T.C1F:
  match cfg st:
    case EC1G{+m, +g, +cgk, +cog, +co} T.C1F{p, w, b, o}:
      +pos = U32.div(e, co)
      +oc = U32.mod(e, co)
      +gr = U32.div(oc, cog)
      +p0 = (((gr * m : U32) + pos : U32) * cgk : U32)
      +w0 = (oc * cgk : U32)
      T.c1_f_put(e, Array.get(F32, b, oc), T.c1_dot(U32.to_nat(cgk), p0, 1, w0, 1, T.C1Dot{p, w, 0.0}), o)

def gc1f_loop(k: Nat, +e: U32, +l: U32, +cfg: EC1G, st: T.C1F) -> T.C1F:
  match k:
    case 0n: st
    case 1n+q: gc1f_loop(q, (e + l : U32), l, cfg, gc1f_cell(e, cfg, st))

def gc1f_o(st: T.C1F) -> Array<F32>:
  match st:
    case T.C1F{p, w, b, o}: o

def ec1g_fn(+cfg: EC1G) -> U32:
  match cfg:
    case EC1G{+m, +g, +cgk, +cog, +co}: (m * co : U32)

def lf_c1f(+t: U32, +l: U32, +cfg: EC1G, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  gc1f_o(gc1f_loop(TG.share(t, ec1g_fn(cfg), l), t, l, cfg, T.C1F{x1, x2, x3, o}))

def gc1f_fin(-m: Nat, -g: Nat, -cgk: Nat, -cog: Nat, r: TG.R1) -> T.Fwd<T.Lin<cgk, Nat.mul(g, cog)>, TA.Mat<m, Nat.mul(g, cog)>, TA.Mat<Nat.mul(g, m), cgk>>:
  match r:
    case TG.R1{p, w, b, x4, y}: T.Fwd{T.Lin{TA.Mat{w}, TA.Mat{b}}, TA.Mat{y}, TA.Mat{p}}

def c1_fwd(+m: Nat, +g: Nat, +cgk: Nat, +cog: Nat, prm: T.Lin<cgk, Nat.mul(g, cog)>, patches: TA.Mat<Nat.mul(g, m), cgk>) -> T.Fwd<T.Lin<cgk, Nat.mul(g, cog)>, TA.Mat<m, Nat.mul(g, cog)>, TA.Mat<Nat.mul(g, m), cgk>>:
  match prm patches:
    case T.Lin{TA.Mat{w}, TA.Mat{b}} TA.Mat{p}:
      +out_n = Nat.mul(m, Nat.mul(g, cog))
      gc1f_fin(m, g, cgk, cog, TG.run1_new(~EC1G, ~lf_c1f, TG.depth(out_n), ec1g(m, g, cgk, cog), p, w, b, nn(Unit{}), TA.cap_depth(out_n)))

# dP kernel
def gc1dp_cell(+e: U32, +cfg: EC1G, st: T.C1S3) -> T.C1S3:
  match cfg st:
    case EC1G{+m, +g, +cgk, +cog, +co} T.C1S3{dy, w, o}:
      +row = U32.div(e, cgk)
      +i = U32.mod(e, cgk)
      +gr = U32.div(row, m)
      +pos = U32.mod(row, m)
      +dy0 = ((pos * co : U32) + (gr * cog : U32) : U32)
      +w0 = (((gr * cog : U32) * cgk : U32) + i : U32)
      T.c1_dp_put(e, T.c1_dot(U32.to_nat(cog), dy0, 1, w0, cgk, T.C1Dot{dy, w, 0.0}), o)

def gc1dp_loop(k: Nat, +e: U32, +l: U32, +cfg: EC1G, st: T.C1S3) -> T.C1S3:
  match k:
    case 0n: st
    case 1n+q: gc1dp_loop(q, (e + l : U32), l, cfg, gc1dp_cell(e, cfg, st))

def gc1s3_o(st: T.C1S3) -> Array<F32>:
  match st:
    case T.C1S3{a, b, o}: o

def ec1g_dpn(+cfg: EC1G) -> U32:
  match cfg:
    case EC1G{+m, +g, +cgk, +cog, +co}: ((g * m : U32) * cgk : U32)

def lf_c1dp(+t: U32, +l: U32, +cfg: EC1G, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  gc1s3_o(gc1dp_loop(TG.share(t, ec1g_dpn(cfg), l), t, l, cfg, T.C1S3{x1, x2, o}))

# dW kernel (reads old gw from x3, writes gw + dW into o)
type GC1DW is Type:
  GC1DW{dy: Array<F32>, p: Array<F32>, gw: Array<F32>, o: Array<F32>}

def gc1dw_put(+e: U32, rg: Array<F32> & F32, d: T.C1Dot, o: Array<F32>) -> GC1DW:
  match rg d:
    case Tuple{gw, +old} T.C1Dot{dy, p, +acc}:
      GC1DW{dy, p, gw, Array.set(F32, o, e, (old + acc : F32))}

def gc1dw_cell(+e: U32, +cfg: EC1G, st: GC1DW) -> GC1DW:
  match cfg st:
    case EC1G{+m, +g, +cgk, +cog, +co} GC1DW{dy, p, gw, o}:
      +oc = U32.div(e, cgk)
      +i = U32.mod(e, cgk)
      +gr = U32.div(oc, cog)
      +p0 = (((gr * m : U32) * cgk : U32) + i : U32)
      gc1dw_put(e, Array.get(F32, gw, e), T.c1_dot(U32.to_nat(m), oc, co, p0, cgk, T.C1Dot{dy, p, 0.0}), o)

def gc1dw_loop(k: Nat, +e: U32, +l: U32, +cfg: EC1G, st: GC1DW) -> GC1DW:
  match k:
    case 0n: st
    case 1n+q: gc1dw_loop(q, (e + l : U32), l, cfg, gc1dw_cell(e, cfg, st))

def gc1dw_o(st: GC1DW) -> Array<F32>:
  match st:
    case GC1DW{dy, p, gw, o}: o

def ec1g_dwn(+cfg: EC1G) -> U32:
  match cfg:
    case EC1G{+m, +g, +cgk, +cog, +co}: (co * cgk : U32)

def lf_c1dw(+t: U32, +l: U32, +cfg: EC1G, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  gc1dw_o(gc1dw_loop(TG.share(t, ec1g_dwn(cfg), l), t, l, cfg, GC1DW{x1, x2, x3, o}))

# db kernel (reads old gb from x2, writes gb + db into o)
type GC1DB is Type:
  GC1DB{dy: Array<F32>, gb: Array<F32>, o: Array<F32>}

def gc1db_put(+oc: U32, rg: Array<F32> & F32, c: T.C1Col, o: Array<F32>) -> GC1DB:
  match rg c:
    case Tuple{gb, +old} T.C1Col{dy, +acc}:
      GC1DB{dy, gb, Array.set(F32, o, oc, (old + acc : F32))}

def gc1db_cell(+oc: U32, +cfg: EC1G, st: GC1DB) -> GC1DB:
  match cfg st:
    case EC1G{+m, +g, +cgk, +cog, +co} GC1DB{dy, gb, o}:
      gc1db_put(oc, Array.get(F32, gb, oc), T.c1_col_sum(U32.to_nat(m), oc, co, T.C1Col{dy, 0.0}), o)

def gc1db_loop(k: Nat, +e: U32, +l: U32, +cfg: EC1G, st: GC1DB) -> GC1DB:
  match k:
    case 0n: st
    case 1n+q: gc1db_loop(q, (e + l : U32), l, cfg, gc1db_cell(e, cfg, st))

def gc1db_o(st: GC1DB) -> Array<F32>:
  match st:
    case GC1DB{dy, gb, o}: o

def ec1g_dbn(+cfg: EC1G) -> U32:
  match cfg:
    case EC1G{+m, +g, +cgk, +cog, +co}: co

def lf_c1db(+t: U32, +l: U32, +cfg: EC1G, x1: Array<F32>, x2: Array<F32>, x3: Array<F32>, x4: Array<F32>, o: Array<F32>) -> Array<F32>:
  gc1db_o(gc1db_loop(TG.share(t, ec1g_dbn(cfg), l), t, l, cfg, GC1DB{x1, x2, o}))

def gc1_b4(-m: Nat, -g: Nat, -cgk: Nat, -cog: Nat, w: Array<F32>, b: Array<F32>, dp: Array<F32>, gw: Array<F32>, r: TG.R1) -> T.Bwd<T.Lin<cgk, Nat.mul(g, cog)>, TA.Mat<Nat.mul(g, m), cgk>>:
  match r:
    case TG.R1{dy, old_gb, x3, x4, gb}:
      T.Bwd{T.Lin{TA.Mat{w}, TA.Mat{b}}, TA.Mat{dp}, T.Lin{TA.Mat{gw}, TA.Mat{gb}}}

def gc1_b3(+m: Nat, +g: Nat, +cgk: Nat, +cog: Nat, w: Array<F32>, b: Array<F32>, dp: Array<F32>, gb: Array<F32>, r: TG.R1) -> T.Bwd<T.Lin<cgk, Nat.mul(g, cog)>, TA.Mat<Nat.mul(g, m), cgk>>:
  match r:
    case TG.R1{dy, p, old_gw, x4, gw}:
      +co = Nat.mul(g, cog)
      gc1_b4(m, g, cgk, cog, w, b, dp, gw,
        TG.run1_new(~EC1G, ~lf_c1db, TG.depth(co), ec1g(m, g, cgk, cog), dy, gb, nn(Unit{}), nn(Unit{}), TA.cap_depth(co)))

def gc1_b2(+m: Nat, +g: Nat, +cgk: Nat, +cog: Nat, b: Array<F32>, p: Array<F32>, gw: Array<F32>, gb: Array<F32>, r: TG.R1) -> T.Bwd<T.Lin<cgk, Nat.mul(g, cog)>, TA.Mat<Nat.mul(g, m), cgk>>:
  match r:
    case TG.R1{dy, w, x3, x4, dp}:
      +dw_n = Nat.mul(Nat.mul(g, cog), cgk)
      gc1_b3(m, g, cgk, cog, w, b, dp, gb,
        TG.run1_new(~EC1G, ~lf_c1dw, TG.depth(dw_n), ec1g(m, g, cgk, cog), dy, p, gw, nn(Unit{}), TA.cap_depth(dw_n)))

def c1_bwd(+m: Nat, +g: Nat, +cgk: Nat, +cog: Nat, prm: T.Lin<cgk, Nat.mul(g, cog)>, patches: TA.Mat<Nat.mul(g, m), cgk>, dy: TA.Mat<m, Nat.mul(g, cog)>, gg: T.Lin<cgk, Nat.mul(g, cog)>) -> T.Bwd<T.Lin<cgk, Nat.mul(g, cog)>, TA.Mat<Nat.mul(g, m), cgk>>:
  match prm patches dy gg:
    case T.Lin{TA.Mat{w}, TA.Mat{b}} TA.Mat{p} TA.Mat{dya} T.Lin{TA.Mat{gw}, TA.Mat{gb}}:
      +dp_n = Nat.mul(Nat.mul(g, m), cgk)
      gc1_b2(m, g, cgk, cog, b, p, gw, gb,
        TG.run1_new(~EC1G, ~lf_c1dp, TG.depth(dp_n), ec1g(m, g, cgk, cog), dya, w, nn(Unit{}), nn(Unit{}), TA.cap_depth(dp_n)))

def conv1d_b2(+n: Nat, +g1: Nat, +cg: Nat, +cog: Nat, +k1: Nat, +ts: Nat, +p: Nat, +s1: Nat, +d1: Nat, b: T.Bwd<T.Lin<T.c1k(cg, k1), T.c1ch(g1, cog)>, TA.Mat<Nat.mul(Nat.add(1n, g1), Nat.mul(n, T.c1out(k1, d1, ts, p, s1))), T.c1k(cg, k1)>>) -> T.Bwd<T.Lin<T.c1k(cg, k1), T.c1ch(g1, cog)>, TA.Mat<Nat.mul(n, T.c1len(k1, d1, ts, p)), T.c1ch(g1, cg)>>:
  match b:
    case T.Bwd{prm, dx, gg}:
      T.Bwd{prm, col2im1d(n, T.c1len(k1, d1, ts, p), Nat.add(1n, g1), cg, k1, p, Nat.add(1n, s1), d1, dx), gg}

def Conv1d(+n: Nat, +g1: Nat, +cg: Nat, +cog: Nat, +k1: Nat, +ts: Nat, +p: Nat, +s1: Nat, +d1: Nat, +par: Nat,
  -e: {True{} == Nat.is_lt(Nat.mul(2n, p), Nat.add(T.c1eff(k1, d1), ts)) : Bool}) -> T.Layer<T.Lin<T.c1k(cg, k1), T.c1ch(g1, cog)>, TA.Mat<Nat.mul(n, T.c1len(k1, d1, ts, p)), T.c1ch(g1, cg)>, TA.Mat<Nat.mul(n, T.c1out(k1, d1, ts, p, s1)), T.c1ch(g1, cog)>, TA.Mat<Nat.mul(Nat.add(1n, g1), Nat.mul(n, T.c1out(k1, d1, ts, p, s1))), T.c1k(cg, k1)>>:
  T.Layer{
    prm => x => c1_fwd(Nat.mul(n, T.c1out(k1, d1, ts, p, s1)), Nat.add(1n, g1), T.c1k(cg, k1), cog, prm,
      im2col1d(n, T.c1len(k1, d1, ts, p), Nat.add(1n, g1), cg, k1, p, Nat.add(1n, s1), d1, x)),
    prm => st => dy => gg => conv1d_b2(n, g1, cg, cog, k1, ts, p, s1, d1,
      c1_bwd(Nat.mul(n, T.c1out(k1, d1, ts, p, s1)), Nat.add(1n, g1), T.c1k(cg, k1), cog, prm, st, dy, gg)),
    op => prm => gg => st => lin_step(T.c1k(cg, k1), T.c1ch(g1, cog), op, prm, gg, st),
    u => T.lin_zeros(T.c1k(cg, k1), T.c1ch(g1, cog)),
    prm => T.lin_dump(T.c1k(cg, k1), T.c1ch(g1, cog), prm),
    prm => xs => off => T.lin_load(T.c1k(cg, k1), T.c1ch(g1, cog), prm, xs, off),
    prm => xs => off => T.lin_store(T.c1k(cg, k1), T.c1ch(g1, cog), prm, xs, off),
    u => U32.from_nat(Nat.mul(T.c1ch(g1, cog), Nat.add(1n, T.c1k(cg, k1)))),
    u => T.lin_zeros(T.c1k(cg, k1), T.c1ch(g1, cog))}

# ConvTranspose1d uses the same grouped-product bangs as Conv1d, with its windows counted by the input length.
def ct1_s3(z: TG.R1) -> T.C1S3:
  match z:
    case TG.R1{x, w, x3, x4, out}: T.C1S3{x, w, out}

def ct1_expand(+m: Nat, +g: Nat, +cig: Nat, +cok: Nat, x: TA.Mat<m, Nat.mul(g, cig)>, w: TA.Mat<Nat.mul(g, cig), cok>) -> T.C1S3:
  match x w:
    case TA.Mat{xa} TA.Mat{wa}:
      +total = Nat.mul(Nat.mul(g, m), cok)
      ct1_s3(TG.run1_new(~EC1G, ~lf_c1dp, TG.depth(total), ec1g(m, g, cok, cig), xa, wa, nn(Unit{}), nn(Unit{}), TA.cap_depth(total)))

def ct1_dw(+m: Nat, +g: Nat, +cig: Nat, +cok: Nat, x: TA.Mat<m, Nat.mul(g, cig)>, dw: TA.Mat<Nat.mul(g, cig), cok>,
  z: T.Fwd<T.Lin<cok, Nat.mul(g, cig)>, TA.Mat<m, Nat.mul(g, cig)>, TA.Mat<Nat.mul(g, m), cok>>) -> T.Bwd<TA.Mat<Nat.mul(g, cig), cok>, TA.Mat<m, Nat.mul(g, cig)>>:
  match x dw z:
    case TA.Mat{xa} TA.Mat{gw} T.Fwd{T.Lin{w, zero}, dx, TA.Mat{patches}}:
      +ci = Nat.mul(g, cig)
      +size = Nat.mul(ci, cok)
      T.ct1_dw_fin(m, ci, cok, w, dx, ct1_s3(TG.run1_new(~EC1G, ~lf_c1dw, TG.depth(size), ec1g(m, g, cok, cig),
        xa, patches, gw, nn(Unit{}), TA.cap_depth(size))))

def ConvTranspose1dNB(+n: Nat, +g1: Nat, +cig: Nat, +cog: Nat, +k1: Nat, +t1: Nat, +p: Nat, +s1: Nat, +d1: Nat, +op: Nat,
  -e: {True{} == T.ct1valid(n, cig, cog, t1, k1, p, s1, d1, op) : Bool}) -> T.CT1NB(
    Nat.mul(n, Nat.add(1n, t1)), Nat.mul(n, T.ct1out(t1, k1, p, s1, d1, op)), T.c1ch(g1, cig), T.c1ch(g1, cog), T.c1k(cog, k1)):
  +g = Nat.add(1n, g1)
  +t = Nat.add(1n, t1)
  +m = Nat.mul(n, t)
  +ot = T.ct1out(t1, k1, p, s1, d1, op)
  +rows = Nat.mul(n, ot)
  +ci = T.c1ch(g1, cig)
  +co = T.c1ch(g1, cog)
  +cok = T.c1k(cog, k1)
  +s = Nat.add(1n, s1)
  T.ct1_matrix(ci, cok, TA.Mat<m, ci>, TA.Mat<rows, co>, TA.Mat<m, ci>,
    w => x => T.ct1_fold(m, ci, cok, Nat.mul(g, m), rows, co,
      patches => col2im1d_windows(t, n, ot, g, cog, k1, p, s, d1, patches), ct1_expand(m, g, cig, cok, x, w)),
    w => x => dy => dw => ct1_dw(m, g, cig, cok, x, dw, c1_fwd(m, g, cok, cig, T.Lin{w, TA.Mat.zeros(1n, ci)},
      im2col1d_windows(t, n, ot, g, cog, k1, p, s, d1, dy))),
    opt => w => dw => st => mat_step(ci, cok, opt, w, dw, st))

def ConvTranspose1d(+n: Nat, +g1: Nat, +cig: Nat, +cog: Nat, +k1: Nat, +t1: Nat, +p: Nat, +s1: Nat, +d1: Nat, +op: Nat,
  -e: {True{} == T.ct1valid(n, cig, cog, t1, k1, p, s1, d1, op) : Bool}) -> T.CT1(
    Nat.mul(n, Nat.add(1n, t1)), Nat.mul(n, T.ct1out(t1, k1, p, s1, d1, op)), T.c1ch(g1, cig), T.c1ch(g1, cog), T.c1k(cog, k1)):
  +co = T.c1ch(g1, cog)
  T.ct1_with_bias(Nat.mul(n, Nat.add(1n, t1)), Nat.mul(n, T.ct1out(t1, k1, p, s1, d1, op)), T.c1ch(g1, cig), co, T.c1k(cog, k1),
    ConvTranspose1dNB(n, g1, cig, cog, k1, t1, p, s1, d1, op, e), opt => b => db => st => mat_step(1n, co, opt, b, db, st))

# ---- main.bend's names for the same layers (#13) ----
#
# A program written against torch/main.bend switches to this lane by its import line alone:
# `import ../torch/gpu.bend as F` and F.Linear / F.LinearFirst / F.LinearNB, no renames.

def Linear(+n: Nat, +i: Nat, +o: Nat, +par: Nat) -> T.Layer<T.Lin<i, o>, TA.Mat<n, i>, TA.Mat<n, o>, TA.Mat<n, i>>:
  LinearF(n, i, o, par)

def LinearFirst(+n: Nat, +i: Nat, +o: Nat, +par: Nat) -> T.Layer<T.Lin<i, o>, TA.Mat<n, i>, TA.Mat<n, o>, TA.Mat<n, i>>:
  LinearFirstF(n, i, o, par)

def LinearNB(+n: Nat, +i: Nat, +o: Nat, +par: Nat) -> T.Layer<TA.Mat<o, i>, TA.Mat<n, i>, TA.Mat<n, o>, TA.Mat<n, i>>:
  LinearNBF(n, i, o, par)
