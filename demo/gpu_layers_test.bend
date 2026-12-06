# torch/gpu.bend's element-wise layers, RMSNorm, RoPE, attention, optimizer step, losses and embedding against
# torch/main.bend's, on the same inputs at SmolLM2-135M's sizes (8 sequences of 64 positions: 512 rows; width 576, 9
# query heads and 3 key/value heads of 64; MLP width 1536). Prints, for each case, the largest distance in ulps between the two results over every
# output (forward y, backward dX and the gradient; for the optimizer, the weights, the zeroed gradient and the moments):
#   SiLU, Mul2, Mat.sum2 and Mat.dup, RMSNorm, RoPE, Attention, SGD, momentum, AdamW, MSE (loss and gradient),
#   Embedding (rows and gradient), CrossEntropy (loss and gradient), attention at small and odd sizes, GroupNorm,
#   FullAttention at SmolLM2's sizes and at small sizes, Conv2d at a small odd shape and at a realistic one, GELUErf's y
#   and its dx (inputs in [-6, 6), every piece of erf), Tile's y and its dx, RoPE2d's y and its dx, Conv2dNB,
#   MaxPool2d, Conv1d (grouped+strided+dilated and depthwise k=7), ConvTranspose1d (with its bias, and grouped without)
# With `+RTS --gpu off -RTS` or without CUDA every case is 0 (the same bits). On the GPU, SiLU, attention, full attention,
# cross-entropy and GELUErf's gradient take CUDA's float exp, whose last bit can differ from the host's: 1 ulp is accepted
# for an exponential (my decision, 2026-10-18), and the differences that follow from it downstream are what this test
# shows; every other case is 0.
#   gpu_layers_test        every case, one line          gpu_layers_test <k>   case k alone (0..26, in the order above)
import Base
import ../torch/main.bend as T
import ../torch/gpu.bend as G
import bend-ml-tensor-array@0.1.20.0/main.bend as TA

# deterministic values in [-1, 1), no specials (softmax and the norms would carry a NaN through a whole row)
def val(+i: U32, +seed: U32) -> F32:
  +h = U32.mod(((i * 2654435761 : U32) + (seed * 40503 : U32) : U32), 1000)
  ((U32.to_f32(h) / 500.0 : F32) - 1.0 : F32)

def fill(k: Nat, +i: U32, +seed: U32, a: Array<F32>) -> Array<F32>:
  match k:
    case 0n: a
    case 1n+p: fill(p, (i + 1 : U32), seed, Array.set(F32, a, i, val(i, seed)))

def arr(+cnt: Nat, +seed: U32) -> Array<F32>:
  fill(cnt, 0, seed, Array.new(F32, TA.cap_depth(cnt), 0.0))

def mat(+r: Nat, +c: Nat, +seed: U32) -> TA.Mat<r, c>:
  TA.Mat{arr(Nat.mul(r, c), seed)}

# the same values times 6, in [-6, 6): GELUErf's erf(x / sqrt 2) then reaches all of its pieces, 1 included
def fillw(k: Nat, +i: U32, +seed: U32, a: Array<F32>) -> Array<F32>:
  match k:
    case 0n: a
    case 1n+p: fillw(p, (i + 1 : U32), seed, Array.set(F32, a, i, (val(i, seed) * 6.0 : F32)))

def matw(+r: Nat, +c: Nat, +seed: U32) -> TA.Mat<r, c>:
  TA.Mat{fillw(Nat.mul(r, c), 0, seed, Array.new(F32, TA.cap_depth(Nat.mul(r, c)), 0.0))}

# values on five levels, -2.0 to 2.0, so that most windows of a pooling hold their maximum more than once
def fillq(k: Nat, +i: U32, +seed: U32, a: Array<F32>) -> Array<F32>:
  match k:
    case 0n: a
    case 1n+p: fillq(p, (i + 1 : U32), seed, Array.set(F32, a, i, (U32.to_f32(U32.mod(U32.mod(((i * 2654435761 : U32) + (seed * 40503 : U32) : U32), 1000), 5)) - 2.0 : F32)))

def matq(+r: Nat, +c: Nat, +seed: U32) -> TA.Mat<r, c>:
  TA.Mat{fillq(Nat.mul(r, c), 0, seed, Array.new(F32, TA.cap_depth(Nat.mul(r, c)), 0.0))}

def bits(x: F32) -> U32:
  match x:
    case F32{w}: U32{w}

def u32_max(+a: U32, +b: U32) -> U32:
  Bool.pick(U32, U32.is_lt(a, b), b, a)

# the distance in ulps between two floats: 0 for equal bits or two NaNs, across zero when the signs differ
def ulps(+x: F32, +y: F32) -> U32:
  +a = bits(x)
  +b = bits(y)
  +ma = U32.and(a, 2147483647)
  +mb = U32.and(b, 2147483647)
  Bool.pick(U32, Bool.or(U32.is_eq(a, b), Bool.and(F32.is_ne(x, x), F32.is_ne(y, y))), 0, Bool.pick(U32, U32.is_eq(U32.shrn(a, 31n), U32.shrn(b, 31n)), Bool.pick(U32, U32.is_lt(ma, mb), (mb - ma : U32), (ma - mb : U32)), (ma + mb : U32)))

def cmp(k: Nat, +i: U32, acc: U32, ra: Array<F32> & F32, rb: Array<F32> & F32) -> U32:
  match k ra rb:
    case 0n Tuple{a, x} Tuple{b, y}: acc
    case 1n+p Tuple{a, +x} Tuple{b, +y}:
      cmp(p, (i + 1 : U32), u32_max(acc, ulps(x, y)), Array.get(F32, a, (i + 1 : U32)), Array.get(F32, b, (i + 1 : U32)))

def du(+cnt: Nat, x: Array<F32>, y: Array<F32>) -> U32:
  cmp(cnt, 0, 0, Array.get(F32, x, 0), Array.get(F32, y, 0))

def dm(+r: Nat, +c: Nat, x: TA.Mat<r, c>, y: TA.Mat<r, c>) -> U32:
  match x y:
    case TA.Mat{a} TA.Mat{b}: du(Nat.mul(r, c), a, b)

def max3(+a: U32, +b: U32, +c: U32) -> U32:
  u32_max(u32_max(a, b), c)

def max4(+a: U32, +b: U32, +c: U32, +d: U32) -> U32:
  u32_max(u32_max(a, b), u32_max(c, d))

# one forward and one backward of a layer: its output, its dX and its gradient
type RR<-P: Type, -X: Type, -Y: Type> is Type:
  RR{y: Y, dx: X, g: P}

def run_b(-P: Type, -X: Type, -Y: Type, y: Y, r: T.Bwd<P, X>) -> RR<P, X, Y>:
  match r:
    case T.Bwd{p, dx, g}: RR{y, dx, g}

def run_f(~P: Type, ~X: Type, ~Y: Type, ~S: Type, ~l: T.Layer<P, X, Y, S>, dy: Y, g: P, r: T.Fwd<P, Y, S>) -> RR<P, X, Y>:
  match r:
    case T.Fwd{p, y, s}: run_b(P, X, Y, y, T.Layer.bwd(P, X, Y, S, l, p, s, dy, g))

def run(~P: Type, ~X: Type, ~Y: Type, ~S: Type, ~l: T.Layer<P, X, Y, S>, p: P, x: X, dy: Y, g: P) -> RR<P, X, Y>:
  run_f(~P, ~X, ~Y, ~S, ~l, dy, g, T.Layer.fwd(P, X, Y, S, l, p, x))

# ---- the element-wise layers ----

def c_m(+n: Nat, +c: Nat, a: RR<Unit, TA.Mat<n, c>, TA.Mat<n, c>>, b: RR<Unit, TA.Mat<n, c>, TA.Mat<n, c>>) -> U32:
  match a b:
    case RR{y1, d1, g1} RR{y2, d2, g2}: u32_max(dm(n, c, y1, y2), dm(n, c, d1, d2))

def silu() -> U32:
  c_m(512n, 1536n, run(~Unit, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~T.SiLU(512n, 1536n), Unit{}, mat(512n, 1536n, 1), mat(512n, 1536n, 2), Unit{}), run(~Unit, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~G.SiLU(512n, 1536n), Unit{}, mat(512n, 1536n, 1), mat(512n, 1536n, 2), Unit{}))

# GELUErf at SiLU's size: y alone (erf is F32 additions, multiplications and comparisons, no exp, so on the device too
# it must be 0) and dx alone (its pdf takes F32.exp)
def c_y(+n: Nat, +c: Nat, a: RR<Unit, TA.Mat<n, c>, TA.Mat<n, c>>, b: RR<Unit, TA.Mat<n, c>, TA.Mat<n, c>>) -> U32:
  match a b:
    case RR{y1, d1, g1} RR{y2, d2, g2}: dm(n, c, y1, y2)

def c_dx(+n: Nat, +c: Nat, a: RR<Unit, TA.Mat<n, c>, TA.Mat<n, c>>, b: RR<Unit, TA.Mat<n, c>, TA.Mat<n, c>>) -> U32:
  match a b:
    case RR{y1, d1, g1} RR{y2, d2, g2}: dm(n, c, d1, d2)

def gelue_y() -> U32:
  c_y(512n, 1536n, run(~Unit, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~T.GELUErf(512n, 1536n), Unit{}, matw(512n, 1536n, 121), mat(512n, 1536n, 122), Unit{}), run(~Unit, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~G.GELUErf(512n, 1536n), Unit{}, matw(512n, 1536n, 121), mat(512n, 1536n, 122), Unit{}))

def gelue_dx() -> U32:
  c_dx(512n, 1536n, run(~Unit, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~T.GELUErf(512n, 1536n), Unit{}, matw(512n, 1536n, 121), mat(512n, 1536n, 122), Unit{}), run(~Unit, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~TA.Mat<512n, 1536n>, ~G.GELUErf(512n, 1536n), Unit{}, matw(512n, 1536n, 121), mat(512n, 1536n, 122), Unit{}))

# Tile, y and dx apart: 8 images of 64 tokens at SmolLM2's width (512 x 576 out), and 3 images of 5 tokens of 7 numbers
# (105 cells, so the leaves' last shares of cells are short)
def c_ty(+b: Nat, +m: Nat, +c: Nat, a: RR<Unit, TA.Mat<b, c>, TA.Mat<m, c>>, z: RR<Unit, TA.Mat<b, c>, TA.Mat<m, c>>) -> U32:
  match a z:
    case RR{y1, d1, g1} RR{y2, d2, g2}: dm(m, c, y1, y2)

def c_tdx(+b: Nat, +m: Nat, +c: Nat, a: RR<Unit, TA.Mat<b, c>, TA.Mat<m, c>>, z: RR<Unit, TA.Mat<b, c>, TA.Mat<m, c>>) -> U32:
  match a z:
    case RR{y1, d1, g1} RR{y2, d2, g2}: dm(b, c, d1, d2)

def tile_y() -> U32:
  u32_max(
    c_ty(8n, 512n, 576n, run(~Unit, ~TA.Mat<8n, 576n>, ~TA.Mat<512n, 576n>, ~Unit, ~T.Tile(8n, 64n, 576n), Unit{}, mat(8n, 576n, 211), mat(512n, 576n, 212), Unit{}), run(~Unit, ~TA.Mat<8n, 576n>, ~TA.Mat<512n, 576n>, ~Unit, ~G.Tile(8n, 64n, 576n), Unit{}, mat(8n, 576n, 211), mat(512n, 576n, 212), Unit{})),
    c_ty(3n, 15n, 7n, run(~Unit, ~TA.Mat<3n, 7n>, ~TA.Mat<15n, 7n>, ~Unit, ~T.Tile(3n, 5n, 7n), Unit{}, mat(3n, 7n, 213), mat(15n, 7n, 214), Unit{}), run(~Unit, ~TA.Mat<3n, 7n>, ~TA.Mat<15n, 7n>, ~Unit, ~G.Tile(3n, 5n, 7n), Unit{}, mat(3n, 7n, 213), mat(15n, 7n, 214), Unit{})))

def tile_dx() -> U32:
  u32_max(
    c_tdx(8n, 512n, 576n, run(~Unit, ~TA.Mat<8n, 576n>, ~TA.Mat<512n, 576n>, ~Unit, ~T.Tile(8n, 64n, 576n), Unit{}, mat(8n, 576n, 211), mat(512n, 576n, 212), Unit{}), run(~Unit, ~TA.Mat<8n, 576n>, ~TA.Mat<512n, 576n>, ~Unit, ~G.Tile(8n, 64n, 576n), Unit{}, mat(8n, 576n, 211), mat(512n, 576n, 212), Unit{})),
    c_tdx(3n, 15n, 7n, run(~Unit, ~TA.Mat<3n, 7n>, ~TA.Mat<15n, 7n>, ~Unit, ~T.Tile(3n, 5n, 7n), Unit{}, mat(3n, 7n, 213), mat(15n, 7n, 214), Unit{}), run(~Unit, ~TA.Mat<3n, 7n>, ~TA.Mat<15n, 7n>, ~Unit, ~G.Tile(3n, 5n, 7n), Unit{}, mat(3n, 7n, 213), mat(15n, 7n, 214), Unit{})))

def c_mul(+n: Nat, +c: Nat, a: RR<Unit, T.Two<TA.Mat<n, c>, TA.Mat<n, c>>, TA.Mat<n, c>>, b: RR<Unit, T.Two<TA.Mat<n, c>, TA.Mat<n, c>>, TA.Mat<n, c>>) -> U32:
  match a b:
    case RR{y1, T.Two{a1, b1}, g1} RR{y2, T.Two{a2, b2}, g2}: max3(dm(n, c, y1, y2), dm(n, c, a1, a2), dm(n, c, b1, b2))

def two(+r: Nat, +c: Nat, +s: U32) -> T.Two<TA.Mat<r, c>, TA.Mat<r, c>>:
  T.Two{mat(r, c, s), mat(r, c, (s + 1 : U32))}

def mul2() -> U32:
  c_mul(512n, 1536n, run(~Unit, ~T.Two<TA.Mat<512n, 1536n>, TA.Mat<512n, 1536n>>, ~TA.Mat<512n, 1536n>, ~T.Two<TA.Mat<512n, 1536n>, TA.Mat<512n, 1536n>>, ~T.Mul2(512n, 1536n), Unit{}, two(512n, 1536n, 11), mat(512n, 1536n, 13), Unit{}), run(~Unit, ~T.Two<TA.Mat<512n, 1536n>, TA.Mat<512n, 1536n>>, ~TA.Mat<512n, 1536n>, ~T.Two<TA.Mat<512n, 1536n>, TA.Mat<512n, 1536n>>, ~G.Mul2(512n, 1536n), Unit{}, two(512n, 1536n, 11), mat(512n, 1536n, 13), Unit{}))

def c_two(+r: Nat, +c: Nat, a: T.Two<TA.Mat<r, c>, TA.Mat<r, c>>, b: T.Two<TA.Mat<r, c>, TA.Mat<r, c>>) -> U32:
  match a b:
    case T.Two{a1, b1} T.Two{a2, b2}: u32_max(dm(r, c, a1, a2), dm(r, c, b1, b2))

def sumdup() -> U32:
  u32_max(dm(512n, 576n, T.Mat.sum2(512n, 576n, mat(512n, 576n, 21), mat(512n, 576n, 22)), G.Mat.sum2(512n, 576n, mat(512n, 576n, 21), mat(512n, 576n, 22))), c_two(512n, 576n, T.Mat.dup(512n, 576n, mat(512n, 576n, 23)), G.Mat.dup(512n, 576n, mat(512n, 576n, 23))))

# ---- RMSNorm: y, dx and the gain's gradient (added into a gradient that is not zero); and 7 rows of 5 ----

def c_rms(+n: Nat, +d: Nat, a: RR<TA.Mat<1n, d>, TA.Mat<n, d>, TA.Mat<n, d>>, b: RR<TA.Mat<1n, d>, TA.Mat<n, d>, TA.Mat<n, d>>) -> U32:
  match a b:
    case RR{y1, d1, g1} RR{y2, d2, g2}: max3(dm(n, d, y1, y2), dm(n, d, d1, d2), dm(1n, d, g1, g2))

def rms1(+s: U32) -> U32:
  c_rms(7n, 5n, run(~TA.Mat<1n, 5n>, ~TA.Mat<7n, 5n>, ~TA.Mat<7n, 5n>, ~TA.Mat<7n, 5n>, ~T.RMSNorm(7n, 5n, 0.00001), mat(1n, 5n, s), mat(7n, 5n, (s + 1 : U32)), mat(7n, 5n, (s + 2 : U32)), mat(1n, 5n, (s + 3 : U32))), run(~TA.Mat<1n, 5n>, ~TA.Mat<7n, 5n>, ~TA.Mat<7n, 5n>, ~TA.Mat<7n, 5n>, ~G.RMSNorm(7n, 5n, 0.00001), mat(1n, 5n, s), mat(7n, 5n, (s + 1 : U32)), mat(7n, 5n, (s + 2 : U32)), mat(1n, 5n, (s + 3 : U32))))

def rms() -> U32:
  u32_max(c_rms(512n, 576n, run(~TA.Mat<1n, 576n>, ~TA.Mat<512n, 576n>, ~TA.Mat<512n, 576n>, ~TA.Mat<512n, 576n>, ~T.RMSNorm(512n, 576n, 0.00001), mat(1n, 576n, 31), mat(512n, 576n, 32), mat(512n, 576n, 33), mat(1n, 576n, 34)), run(~TA.Mat<1n, 576n>, ~TA.Mat<512n, 576n>, ~TA.Mat<512n, 576n>, ~TA.Mat<512n, 576n>, ~G.RMSNorm(512n, 576n, 0.00001), mat(1n, 576n, 31), mat(512n, 576n, 32), mat(512n, 576n, 33), mat(1n, 576n, 34))), rms1(35))

# ---- RoPE on the 9 query heads ----

def c_rope(+n: Nat, +w: Nat, a: RR<Unit, TA.Mat<n, w>, TA.Mat<n, w>>, b: RR<Unit, TA.Mat<n, w>, TA.Mat<n, w>>) -> U32:
  match a b:
    case RR{y1, d1, g1} RR{y2, d2, g2}: u32_max(dm(n, w, y1, y2), dm(n, w, d1, d2))

def rope() -> U32:
  c_rope(512n, 576n, run(~Unit, ~TA.Mat<512n, 576n>, ~TA.Mat<512n, 576n>, ~Unit, ~T.RoPE(512n, 576n, 64n, 9n, 32n, 100000.0, {==}), Unit{}, mat(512n, 576n, 41), mat(512n, 576n, 42), Unit{}), run(~Unit, ~TA.Mat<512n, 576n>, ~TA.Mat<512n, 576n>, ~Unit, ~G.RoPE(512n, 576n, 64n, 9n, 32n, 100000.0, {==}), Unit{}, mat(512n, 576n, 41), mat(512n, 576n, 42), Unit{}))

# ---- RoPE2d, y and dx apart: 8 images of 8 x 8 tokens at SmolLM2's width (9 heads of 64: 16 y pairs and 16 x pairs),
# and 3 images of 3 x 5 tokens, 2 heads of 3 y pairs and 2 x pairs (90 pairs, so the leaves' last shares are short) ----

def rope2_y() -> U32:
  u32_max(
    c_y(512n, 576n, run(~Unit, ~TA.Mat<512n, 576n>, ~TA.Mat<512n, 576n>, ~Unit, ~T.RoPE2d(512n, 576n, 8n, 8n, 9n, 16n, 16n, 10000.0, {==}), Unit{}, mat(512n, 576n, 221), mat(512n, 576n, 222), Unit{}), run(~Unit, ~TA.Mat<512n, 576n>, ~TA.Mat<512n, 576n>, ~Unit, ~G.RoPE2d(512n, 576n, 8n, 8n, 9n, 16n, 16n, 10000.0, {==}), Unit{}, mat(512n, 576n, 221), mat(512n, 576n, 222), Unit{})),
    c_y(45n, 20n, run(~Unit, ~TA.Mat<45n, 20n>, ~TA.Mat<45n, 20n>, ~Unit, ~T.RoPE2d(45n, 20n, 3n, 5n, 2n, 3n, 2n, 10000.0, {==}), Unit{}, mat(45n, 20n, 223), mat(45n, 20n, 224), Unit{}), run(~Unit, ~TA.Mat<45n, 20n>, ~TA.Mat<45n, 20n>, ~Unit, ~G.RoPE2d(45n, 20n, 3n, 5n, 2n, 3n, 2n, 10000.0, {==}), Unit{}, mat(45n, 20n, 223), mat(45n, 20n, 224), Unit{})))

def rope2_dx() -> U32:
  u32_max(
    c_dx(512n, 576n, run(~Unit, ~TA.Mat<512n, 576n>, ~TA.Mat<512n, 576n>, ~Unit, ~T.RoPE2d(512n, 576n, 8n, 8n, 9n, 16n, 16n, 10000.0, {==}), Unit{}, mat(512n, 576n, 221), mat(512n, 576n, 222), Unit{}), run(~Unit, ~TA.Mat<512n, 576n>, ~TA.Mat<512n, 576n>, ~Unit, ~G.RoPE2d(512n, 576n, 8n, 8n, 9n, 16n, 16n, 10000.0, {==}), Unit{}, mat(512n, 576n, 221), mat(512n, 576n, 222), Unit{})),
    c_dx(45n, 20n, run(~Unit, ~TA.Mat<45n, 20n>, ~TA.Mat<45n, 20n>, ~Unit, ~T.RoPE2d(45n, 20n, 3n, 5n, 2n, 3n, 2n, 10000.0, {==}), Unit{}, mat(45n, 20n, 223), mat(45n, 20n, 224), Unit{}), run(~Unit, ~TA.Mat<45n, 20n>, ~TA.Mat<45n, 20n>, ~Unit, ~G.RoPE2d(45n, 20n, 3n, 5n, 2n, 3n, 2n, 10000.0, {==}), Unit{}, mat(45n, 20n, 223), mat(45n, 20n, 224), Unit{})))

# ---- attention: y, dQ, dK and dV; and, apart, smaller sizes: odd t (P's lower triangle is dealt in pairs of rows, the
# middle row of an odd t alone), t = 1 and 2, one group, one head a group ----

def qkv(+n: Nat, +w: Nat, +kvw: Nat, +s: U32) -> T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>:
  T.Two{mat(n, w, s), T.Two{mat(n, kvw, (s + 1 : U32)), mat(n, kvw, (s + 2 : U32))}}

def c_att(+n: Nat, +w: Nat, +kvw: Nat, a: RR<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>, TA.Mat<n, w>>, b: RR<Unit, T.Two<TA.Mat<n, w>, T.Two<TA.Mat<n, kvw>, TA.Mat<n, kvw>>>, TA.Mat<n, w>>) -> U32:
  match a b:
    case RR{y1, T.Two{q1, T.Two{k1, v1}}, g1} RR{y2, T.Two{q2, T.Two{k2, v2}}, g2}: max4(dm(n, w, y1, y2), dm(n, w, q1, q2), dm(n, kvw, k1, k2), dm(n, kvw, v1, v2))

def attn_o0() -> U32:
  c_att(14n, 16n, 8n, run(~Unit, ~T.Two<TA.Mat<14n, 16n>, T.Two<TA.Mat<14n, 8n>, TA.Mat<14n, 8n>>>, ~TA.Mat<14n, 16n>, ~T.AttnS, ~G.Attention(14n, 16n, 8n, 2n, 7n, 2n, 2n, 4n, 0.5, {==}, {==}, {==}), Unit{}, qkv(14n, 16n, 8n, 101), mat(14n, 16n, 104), Unit{}), run(~Unit, ~T.Two<TA.Mat<14n, 16n>, T.Two<TA.Mat<14n, 8n>, TA.Mat<14n, 8n>>>, ~TA.Mat<14n, 16n>, ~T.AttnS, ~T.Attention(14n, 16n, 8n, 2n, 7n, 2n, 2n, 4n, 0.5, {==}, {==}, {==}), Unit{}, qkv(14n, 16n, 8n, 101), mat(14n, 16n, 104), Unit{}))

def attn_o1() -> U32:
  c_att(3n, 6n, 2n, run(~Unit, ~T.Two<TA.Mat<3n, 6n>, T.Two<TA.Mat<3n, 2n>, TA.Mat<3n, 2n>>>, ~TA.Mat<3n, 6n>, ~T.AttnS, ~G.Attention(3n, 6n, 2n, 3n, 1n, 1n, 3n, 2n, 0.5, {==}, {==}, {==}), Unit{}, qkv(3n, 6n, 2n, 105), mat(3n, 6n, 108), Unit{}), run(~Unit, ~T.Two<TA.Mat<3n, 6n>, T.Two<TA.Mat<3n, 2n>, TA.Mat<3n, 2n>>>, ~TA.Mat<3n, 6n>, ~T.AttnS, ~T.Attention(3n, 6n, 2n, 3n, 1n, 1n, 3n, 2n, 0.5, {==}, {==}, {==}), Unit{}, qkv(3n, 6n, 2n, 105), mat(3n, 6n, 108), Unit{}))

def attn_o2() -> U32:
  c_att(2n, 15n, 15n, run(~Unit, ~T.Two<TA.Mat<2n, 15n>, T.Two<TA.Mat<2n, 15n>, TA.Mat<2n, 15n>>>, ~TA.Mat<2n, 15n>, ~T.AttnS, ~G.Attention(2n, 15n, 15n, 1n, 2n, 3n, 1n, 5n, 0.5, {==}, {==}, {==}), Unit{}, qkv(2n, 15n, 15n, 109), mat(2n, 15n, 112), Unit{}), run(~Unit, ~T.Two<TA.Mat<2n, 15n>, T.Two<TA.Mat<2n, 15n>, TA.Mat<2n, 15n>>>, ~TA.Mat<2n, 15n>, ~T.AttnS, ~T.Attention(2n, 15n, 15n, 1n, 2n, 3n, 1n, 5n, 0.5, {==}, {==}, {==}), Unit{}, qkv(2n, 15n, 15n, 109), mat(2n, 15n, 112), Unit{}))

def attn_o3() -> U32:
  c_att(66n, 6n, 3n, run(~Unit, ~T.Two<TA.Mat<66n, 6n>, T.Two<TA.Mat<66n, 3n>, TA.Mat<66n, 3n>>>, ~TA.Mat<66n, 6n>, ~T.AttnS, ~G.Attention(66n, 6n, 3n, 2n, 33n, 1n, 2n, 3n, 0.5, {==}, {==}, {==}), Unit{}, qkv(66n, 6n, 3n, 113), mat(66n, 6n, 116), Unit{}), run(~Unit, ~T.Two<TA.Mat<66n, 6n>, T.Two<TA.Mat<66n, 3n>, TA.Mat<66n, 3n>>>, ~TA.Mat<66n, 6n>, ~T.AttnS, ~T.Attention(66n, 6n, 3n, 2n, 33n, 1n, 2n, 3n, 0.5, {==}, {==}, {==}), Unit{}, qkv(66n, 6n, 3n, 113), mat(66n, 6n, 116), Unit{}))

def attn() -> U32:
  # gpu.bend's run first: main.bend's attention runs its sequences in parallel lets on the host, and a bang that follows
  # them in one evaluation runs on the CPU threads, so with main.bend's first the device was never used here
  c_att(512n, 576n, 192n, run(~Unit, ~T.Two<TA.Mat<512n, 576n>, T.Two<TA.Mat<512n, 192n>, TA.Mat<512n, 192n>>>, ~TA.Mat<512n, 576n>, ~T.AttnS, ~G.Attention(512n, 576n, 192n, 8n, 64n, 3n, 3n, 64n, 0.125, {==}, {==}, {==}), Unit{}, qkv(512n, 576n, 192n, 51), mat(512n, 576n, 54), Unit{}), run(~Unit, ~T.Two<TA.Mat<512n, 576n>, T.Two<TA.Mat<512n, 192n>, TA.Mat<512n, 192n>>>, ~TA.Mat<512n, 576n>, ~T.AttnS, ~T.Attention(512n, 576n, 192n, 8n, 64n, 3n, 3n, 64n, 0.125, {==}, {==}, {==}), Unit{}, qkv(512n, 576n, 192n, 51), mat(512n, 576n, 54), Unit{}))

# the smaller sizes, a 13th number (gpu.bend's run first, as above): 0 on the CPU threads; on the GPU CUDA's exp moves their small numbers (dK, dV)
# by more ulps than at the sizes above, as in the old attention (night/gpu-rows' notes), so make gpu prints it
def attn_small() -> U32:
  max4(attn_o0(), attn_o1(), attn_o2(), attn_o3())

def attnf() -> U32:
  # gpu.bend's run first, for the reason attn() gives
  c_att(512n, 576n, 192n, run(~Unit, ~T.Two<TA.Mat<512n, 576n>, T.Two<TA.Mat<512n, 192n>, TA.Mat<512n, 192n>>>, ~TA.Mat<512n, 576n>, ~T.AttnS, ~G.FullAttention(512n, 576n, 192n, 8n, 64n, 3n, 3n, 64n, 0.125, {==}, {==}, {==}), Unit{}, qkv(512n, 576n, 192n, 151), mat(512n, 576n, 154), Unit{}), run(~Unit, ~T.Two<TA.Mat<512n, 576n>, T.Two<TA.Mat<512n, 192n>, TA.Mat<512n, 192n>>>, ~TA.Mat<512n, 576n>, ~T.AttnS, ~T.FullAttention(512n, 576n, 192n, 8n, 64n, 3n, 3n, 64n, 0.125, {==}, {==}, {==}), Unit{}, qkv(512n, 576n, 192n, 151), mat(512n, 576n, 154), Unit{}))


# ---- full attention (every key visible): the same sizes, the fourth and the last two cases in the same order ----

def attnf_o0() -> U32:
  c_att(14n, 16n, 8n, run(~Unit, ~T.Two<TA.Mat<14n, 16n>, T.Two<TA.Mat<14n, 8n>, TA.Mat<14n, 8n>>>, ~TA.Mat<14n, 16n>, ~T.AttnS, ~G.FullAttention(14n, 16n, 8n, 2n, 7n, 2n, 2n, 4n, 0.5, {==}, {==}, {==}), Unit{}, qkv(14n, 16n, 8n, 121), mat(14n, 16n, 124), Unit{}), run(~Unit, ~T.Two<TA.Mat<14n, 16n>, T.Two<TA.Mat<14n, 8n>, TA.Mat<14n, 8n>>>, ~TA.Mat<14n, 16n>, ~T.AttnS, ~T.FullAttention(14n, 16n, 8n, 2n, 7n, 2n, 2n, 4n, 0.5, {==}, {==}, {==}), Unit{}, qkv(14n, 16n, 8n, 121), mat(14n, 16n, 124), Unit{}))

def attnf_o1() -> U32:
  c_att(3n, 6n, 2n, run(~Unit, ~T.Two<TA.Mat<3n, 6n>, T.Two<TA.Mat<3n, 2n>, TA.Mat<3n, 2n>>>, ~TA.Mat<3n, 6n>, ~T.AttnS, ~G.FullAttention(3n, 6n, 2n, 3n, 1n, 1n, 3n, 2n, 0.5, {==}, {==}, {==}), Unit{}, qkv(3n, 6n, 2n, 125), mat(3n, 6n, 128), Unit{}), run(~Unit, ~T.Two<TA.Mat<3n, 6n>, T.Two<TA.Mat<3n, 2n>, TA.Mat<3n, 2n>>>, ~TA.Mat<3n, 6n>, ~T.AttnS, ~T.FullAttention(3n, 6n, 2n, 3n, 1n, 1n, 3n, 2n, 0.5, {==}, {==}, {==}), Unit{}, qkv(3n, 6n, 2n, 125), mat(3n, 6n, 128), Unit{}))

def attnf_o2() -> U32:
  c_att(2n, 15n, 15n, run(~Unit, ~T.Two<TA.Mat<2n, 15n>, T.Two<TA.Mat<2n, 15n>, TA.Mat<2n, 15n>>>, ~TA.Mat<2n, 15n>, ~T.AttnS, ~G.FullAttention(2n, 15n, 15n, 1n, 2n, 3n, 1n, 5n, 0.5, {==}, {==}, {==}), Unit{}, qkv(2n, 15n, 15n, 129), mat(2n, 15n, 132), Unit{}), run(~Unit, ~T.Two<TA.Mat<2n, 15n>, T.Two<TA.Mat<2n, 15n>, TA.Mat<2n, 15n>>>, ~TA.Mat<2n, 15n>, ~T.AttnS, ~T.FullAttention(2n, 15n, 15n, 1n, 2n, 3n, 1n, 5n, 0.5, {==}, {==}, {==}), Unit{}, qkv(2n, 15n, 15n, 129), mat(2n, 15n, 132), Unit{}))

def attnf_o3() -> U32:
  c_att(66n, 6n, 3n, run(~Unit, ~T.Two<TA.Mat<66n, 6n>, T.Two<TA.Mat<66n, 3n>, TA.Mat<66n, 3n>>>, ~TA.Mat<66n, 6n>, ~T.AttnS, ~G.FullAttention(66n, 6n, 3n, 2n, 33n, 1n, 2n, 3n, 0.5, {==}, {==}, {==}), Unit{}, qkv(66n, 6n, 3n, 133), mat(66n, 6n, 136), Unit{}), run(~Unit, ~T.Two<TA.Mat<66n, 6n>, T.Two<TA.Mat<66n, 3n>, TA.Mat<66n, 3n>>>, ~TA.Mat<66n, 6n>, ~T.AttnS, ~T.FullAttention(66n, 6n, 3n, 2n, 33n, 1n, 2n, 3n, 0.5, {==}, {==}, {==}), Unit{}, qkv(66n, 6n, 3n, 133), mat(66n, 6n, 136), Unit{}))

def attnf_small() -> U32:
  max4(attnf_o0(), attnf_o1(), attnf_o2(), attnf_o3())


# ---- the optimizer step on a 1536 x 576 matrix: weights, gradient (zeroed) and moments ----

def c_st(+r: Nat, +c: Nat, a: T.OptState<TA.Mat<r, c>>, b: T.OptState<TA.Mat<r, c>>) -> U32:
  match a b:
    case T.OneMom{m1} T.OneMom{m2}: dm(r, c, m1, m2)
    case T.TwoMom{m1, v1} T.TwoMom{m2, v2}: u32_max(dm(r, c, m1, m2), dm(r, c, v1, v2))
    case _ _: 0

def c_step(+r: Nat, +c: Nat, a: T.Step<TA.Mat<r, c>>, b: T.Step<TA.Mat<r, c>>) -> U32:
  match a b:
    case T.Step{p1, g1, s1} T.Step{p2, g2, s2}: max3(dm(r, c, p1, p2), dm(r, c, g1, g2), c_st(r, c, s1, s2))

# second moments are not negative
def sq(k: Nat, +i: U32, r: Array<F32> & F32) -> Array<F32>:
  match k r:
    case 0n Tuple{a, x}: a
    case 1n+p Tuple{a, +x}: sq(p, (i + 1 : U32), Array.get(F32, Array.set(F32, a, i, (x * x : F32)), (i + 1 : U32)))

def arr2(+cnt: Nat, +seed: U32) -> Array<F32>:
  sq(cnt, 0, Array.get(F32, arr(cnt, seed), 0))

def st_of(+r: Nat, +c: Nat, +k: Nat, +s: U32) -> T.OptState<TA.Mat<r, c>>:
  match k:
    case 0n: T.NoMom{}
    case 1n: T.OneMom{mat(r, c, s)}
    case _: T.TwoMom{mat(r, c, s), TA.Mat{arr2(Nat.mul(r, c), (s + 1 : U32))}}

def step(+op: T.Opt, +k: Nat) -> U32:
  c_step(1536n, 576n, T.mat_step(1536n, 576n, op, mat(1536n, 576n, 61), mat(1536n, 576n, 62), st_of(1536n, 576n, k, 63)), G.mat_step(1536n, 576n, op, mat(1536n, 576n, 61), mat(1536n, 576n, 62), st_of(1536n, 576n, k, 63)))

# ---- MSE: the loss and the gradient, at the block's size and at counts with fewer powers of two ----

def c_loss(+n: Nat, +c: Nat, a: T.LossOut<TA.Mat<n, c>>, b: T.LossOut<TA.Mat<n, c>>) -> U32:
  match a b:
    case T.LossOut{+l1, d1} T.LossOut{+l2, d2}: u32_max(ulps(l1, l2), dm(n, c, d1, d2))

def mse1(+n: Nat, +c: Nat, +s: U32) -> U32:
  c_loss(n, c, T.MSE(n, c, mat(n, c, s), mat(n, c, (s + 1 : U32))), G.MSE(n, c, mat(n, c, s), mat(n, c, (s + 1 : U32))))

def mse() -> U32:
  max3(mse1(512n, 576n, 71), mse1(7n, 5n, 73), mse1(100n, 10n, 75))

# ---- Embedding: the rows looked up and the gradient (added into one that is not zero), ids repeated so that rows are
# added into the same gradient row in order; and fewer ids than rows ----

# k ids below m, some repeated
def idl(k: Nat, +i: U32, +m: U32, +seed: U32) -> List<&2, Nat>:
  match k:
    case 0n: Nil{}
    case 1n+p: U32.to_nat(U32.mod(((i * 2654435761 : U32) + (seed * 40503 : U32) : U32), m)) <> idl(p, (i + 1 : U32), m, seed)

def et_b(-n: Nat, -v: Nat, -d: Nat, y: TA.Mat<n, d>, r: T.Bwd<TA.Mat<v, d>, List<&2, Nat>>) -> T.Two<TA.Mat<n, d>, TA.Mat<v, d>>:
  match r:
    case T.Bwd{p, dx, g}: T.Two{y, g}

def et_f(+n: Nat, +v: Nat, +d: Nat, lb: T.Layer<TA.Mat<v, d>, List<&2, Nat>, TA.Mat<n, d>, List<&2, Nat>>, dy: TA.Mat<n, d>, g: TA.Mat<v, d>, r: T.Fwd<TA.Mat<v, d>, TA.Mat<n, d>, List<&2, Nat>>) -> T.Two<TA.Mat<n, d>, TA.Mat<v, d>>:
  match r:
    case T.Fwd{p, y, s}: et_b(n, v, d, y, T.Layer.bwd(TA.Mat<v, d>, List<&2, Nat>, TA.Mat<n, d>, List<&2, Nat>, lb, p, s, dy, g))

# the layer's rows and its gradient (la runs the forward pass, lb the backward: two copies of one layer)
def et(+n: Nat, +v: Nat, +d: Nat, la: T.Layer<TA.Mat<v, d>, List<&2, Nat>, TA.Mat<n, d>, List<&2, Nat>>, lb: T.Layer<TA.Mat<v, d>, List<&2, Nat>, TA.Mat<n, d>, List<&2, Nat>>, +k: Nat, +m: U32, +s: U32) -> T.Two<TA.Mat<n, d>, TA.Mat<v, d>>:
  et_f(n, v, d, lb, mat(n, d, (s + 1 : U32)), mat(v, d, (s + 2 : U32)), T.Layer.fwd(TA.Mat<v, d>, List<&2, Nat>, TA.Mat<n, d>, List<&2, Nat>, la, mat(v, d, s), idl(k, 0, m, s)))

def c_emb(+n: Nat, +v: Nat, +d: Nat, a: T.Two<TA.Mat<n, d>, TA.Mat<v, d>>, b: T.Two<TA.Mat<n, d>, TA.Mat<v, d>>) -> U32:
  match a b:
    case T.Two{y1, g1} T.Two{y2, g2}: u32_max(dm(n, d, y1, y2), dm(v, d, g1, g2))

def emb1(+n: Nat, +v: Nat, +d: Nat, +k: Nat, +m: U32, +s: U32) -> U32:
  c_emb(n, v, d, et(n, v, d, T.Embedding(n, v, d), T.Embedding(n, v, d), k, m, s), et(n, v, d, G.Embedding(n, v, d), G.Embedding(n, v, d), k, m, s))

def emb() -> U32:
  max3(emb1(256n, 1000n, 576n, 256n, 97, 81), emb1(7n, 9n, 5n, 7n, 9, 83), emb1(7n, 9n, 5n, 4n, 3, 85))

# ---- CrossEntropy: the loss and the gradient over SmolLM2's 49,152 classes (3 * 2^14, so tree_sum carries a block),
# odd sizes, a label past the last class, fewer labels than rows, one class ----

def ce1(+n: Nat, +c: Nat, +ls: List<&2, Nat>, +s: U32) -> U32:
  c_loss(n, c, T.CrossEntropy(n, c, mat(n, c, s), ls), G.CrossEntropy(n, c, mat(n, c, s), ls))

def ce() -> U32:
  max4(u32_max(ce1(64n, 49152n, idl(64n, 0, 49152, 91), 91), ce1(9n, 1000n, idl(9n, 0, 1000, 92), 92)), u32_max(ce1(7n, 5n, [3n, 9n, 0n, 4n, 1n, 2n, 2n], 93), ce1(5n, 6n, [5n, 0n, 3n], 94)), ce1(3n, 1n, [0n, 0n, 0n], 95), ce1(6n, 13n, idl(6n, 0, 13, 96), 96))

# ---- Conv2d: y, dX and the weight's and bias's gradients. The patch matrix's columns are c·k·k and the rows are
# n·oh·ow (n·h·w cells for dX); the parameter type is main.bend's Lin<c·k·k, co>, so the gradient lives in Lin too.

def c_lin(+i: Nat, +o: Nat, a: T.Lin<i, o>, b: T.Lin<i, o>) -> U32:
  match a b:
    case T.Lin{w1, b1} T.Lin{w2, b2}: u32_max(dm(o, i, w1, w2), dm(1n, o, b1, b2))

# the image is the kernel plus a surplus (main.bend's `cimg`): h = k + hs - 2p, and oh = hs/s + 1
def c_conv(+n: Nat, +c: Nat, +co: Nat, +k: Nat, +hs: Nat, +ws: Nat, +p: Nat, +s1: Nat, a: RR<T.Lin<T.ckk(c, k), co>, TA.Mat<Nat.mul(n, T.chw(k, hs, ws, p)), c>, TA.Mat<Nat.mul(n, T.cohw(k, hs, ws, p, s1)), co>>, b: RR<T.Lin<T.ckk(c, k), co>, TA.Mat<Nat.mul(n, T.chw(k, hs, ws, p)), c>, TA.Mat<Nat.mul(n, T.cohw(k, hs, ws, p, s1)), co>>) -> U32:
  match a b:
    case RR{y1, d1, g1} RR{y2, d2, g2}: max3(dm(Nat.mul(n, T.cohw(k, hs, ws, p, s1)), co, y1, y2), dm(Nat.mul(n, T.chw(k, hs, ws, p)), c, d1, d2), c_lin(T.ckk(c, k), co, g1, g2))

# 2 images of 5 x 3, 3 channels, 2 output channels, 3 x 3, padding 1, stride 1: a small odd shape with a padded
# border (oh = 5, ow = 3, so 30 patch rows of 27 numbers and 30 image cells)
def conv_small() -> U32:
  c_conv(2n, 3n, 2n, 3n, 4n, 2n, 1n, 0n, run(~T.Lin<27n, 2n>, ~TA.Mat<30n, 3n>, ~TA.Mat<30n, 2n>, ~TA.Mat<30n, 27n>, ~T.Conv2d(2n, 3n, 2n, 3n, 4n, 2n, 1n, 0n, 0n, {==}, {==}), T.Lin{mat(2n, 27n, 171), mat(1n, 2n, 172)}, mat(30n, 3n, 173), mat(30n, 2n, 174), T.Lin{mat(2n, 27n, 175), mat(1n, 2n, 176)}), run(~T.Lin<27n, 2n>, ~TA.Mat<30n, 3n>, ~TA.Mat<30n, 2n>, ~TA.Mat<30n, 27n>, ~G.Conv2d(2n, 3n, 2n, 3n, 4n, 2n, 1n, 0n, 0n, {==}, {==}), T.Lin{mat(2n, 27n, 171), mat(1n, 2n, 172)}, mat(30n, 3n, 173), mat(30n, 2n, 174), T.Lin{mat(2n, 27n, 175), mat(1n, 2n, 176)}))

# 2 images of 32 x 32, 3 channels, 16 output channels, 3 x 3, padding 1, stride 1: CIFAR's shape (2048 patch rows of
# 27 numbers, 2048 image cells)
def conv_big() -> U32:
  c_conv(2n, 3n, 16n, 3n, 31n, 31n, 1n, 0n, run(~T.Lin<27n, 16n>, ~TA.Mat<2048n, 3n>, ~TA.Mat<2048n, 16n>, ~TA.Mat<2048n, 27n>, ~T.Conv2d(2n, 3n, 16n, 3n, 31n, 31n, 1n, 0n, 0n, {==}, {==}), T.Lin{mat(16n, 27n, 181), mat(1n, 16n, 182)}, mat(2048n, 3n, 183), mat(2048n, 16n, 184), T.Lin{mat(16n, 27n, 185), mat(1n, 16n, 186)}), run(~T.Lin<27n, 16n>, ~TA.Mat<2048n, 3n>, ~TA.Mat<2048n, 16n>, ~TA.Mat<2048n, 27n>, ~G.Conv2d(2n, 3n, 16n, 3n, 31n, 31n, 1n, 0n, 0n, {==}, {==}), T.Lin{mat(16n, 27n, 181), mat(1n, 16n, 182)}, mat(2048n, 3n, 183), mat(2048n, 16n, 184), T.Lin{mat(16n, 27n, 185), mat(1n, 16n, 186)}))


# 2 images of 7 x 5 and 7 x 6, 3 channels, 2 out, 3 x 3, padding 1, stride 2 (the review's shape): h + 2p - k is 6 for
# the 7 x 5 and 5 for the 7 x 6, so the odd surplus floors the last window and col2im's guards skip that candidate.
# Both are inside the Conv2d case, so the number of cases (and the zeros the Makefile and mutate.py expect) is the same.
def conv_stride() -> U32:
  u32_max(
    c_conv(2n, 3n, 2n, 3n, 6n, 4n, 1n, 1n, run(~T.Lin<27n, 2n>, ~TA.Mat<70n, 3n>, ~TA.Mat<24n, 2n>, ~TA.Mat<24n, 27n>, ~T.Conv2d(2n, 3n, 2n, 3n, 6n, 4n, 1n, 1n, 0n, {==}, {==}), T.Lin{mat(2n, 27n, 191), mat(1n, 2n, 192)}, mat(70n, 3n, 193), mat(24n, 2n, 194), T.Lin{mat(2n, 27n, 195), mat(1n, 2n, 196)}), run(~T.Lin<27n, 2n>, ~TA.Mat<70n, 3n>, ~TA.Mat<24n, 2n>, ~TA.Mat<24n, 27n>, ~G.Conv2d(2n, 3n, 2n, 3n, 6n, 4n, 1n, 1n, 0n, {==}, {==}), T.Lin{mat(2n, 27n, 191), mat(1n, 2n, 192)}, mat(70n, 3n, 193), mat(24n, 2n, 194), T.Lin{mat(2n, 27n, 195), mat(1n, 2n, 196)})),
    c_conv(2n, 3n, 2n, 3n, 6n, 5n, 1n, 1n, run(~T.Lin<27n, 2n>, ~TA.Mat<84n, 3n>, ~TA.Mat<24n, 2n>, ~TA.Mat<24n, 27n>, ~T.Conv2d(2n, 3n, 2n, 3n, 6n, 5n, 1n, 1n, 0n, {==}, {==}), T.Lin{mat(2n, 27n, 201), mat(1n, 2n, 202)}, mat(84n, 3n, 203), mat(24n, 2n, 204), T.Lin{mat(2n, 27n, 205), mat(1n, 2n, 206)}), run(~T.Lin<27n, 2n>, ~TA.Mat<84n, 3n>, ~TA.Mat<24n, 2n>, ~TA.Mat<24n, 27n>, ~G.Conv2d(2n, 3n, 2n, 3n, 6n, 5n, 1n, 1n, 0n, {==}, {==}), T.Lin{mat(2n, 27n, 201), mat(1n, 2n, 202)}, mat(84n, 3n, 203), mat(24n, 2n, 204), T.Lin{mat(2n, 27n, 205), mat(1n, 2n, 206)})))
def conv2d() -> U32:
  u32_max(conv_small(), u32_max(conv_big(), conv_stride()))

# ---- Conv2dNB (Conv2d without the bias): y, dX and the weight's gradient, at Conv2d's small odd shape, its realistic
# one and its two strided ones; the parameter is the co x c·k·k weight alone ----

def c_convnb(+n: Nat, +c: Nat, +co: Nat, +k: Nat, +hs: Nat, +ws: Nat, +p: Nat, +s1: Nat, a: RR<TA.Mat<co, T.ckk(c, k)>, TA.Mat<Nat.mul(n, T.chw(k, hs, ws, p)), c>, TA.Mat<Nat.mul(n, T.cohw(k, hs, ws, p, s1)), co>>, b: RR<TA.Mat<co, T.ckk(c, k)>, TA.Mat<Nat.mul(n, T.chw(k, hs, ws, p)), c>, TA.Mat<Nat.mul(n, T.cohw(k, hs, ws, p, s1)), co>>) -> U32:
  match a b:
    case RR{y1, d1, g1} RR{y2, d2, g2}: max3(dm(Nat.mul(n, T.cohw(k, hs, ws, p, s1)), co, y1, y2), dm(Nat.mul(n, T.chw(k, hs, ws, p)), c, d1, d2), dm(co, T.ckk(c, k), g1, g2))

def convnb() -> U32:
  max4(
    c_convnb(2n, 3n, 2n, 3n, 4n, 2n, 1n, 0n, run(~TA.Mat<2n, 27n>, ~TA.Mat<30n, 3n>, ~TA.Mat<30n, 2n>, ~TA.Mat<30n, 27n>, ~T.Conv2dNB(2n, 3n, 2n, 3n, 4n, 2n, 1n, 0n, 0n, {==}, {==}), mat(2n, 27n, 211), mat(30n, 3n, 212), mat(30n, 2n, 213), mat(2n, 27n, 214)), run(~TA.Mat<2n, 27n>, ~TA.Mat<30n, 3n>, ~TA.Mat<30n, 2n>, ~TA.Mat<30n, 27n>, ~G.Conv2dNB(2n, 3n, 2n, 3n, 4n, 2n, 1n, 0n, 0n, {==}, {==}), mat(2n, 27n, 211), mat(30n, 3n, 212), mat(30n, 2n, 213), mat(2n, 27n, 214))),
    c_convnb(2n, 3n, 16n, 3n, 31n, 31n, 1n, 0n, run(~TA.Mat<16n, 27n>, ~TA.Mat<2048n, 3n>, ~TA.Mat<2048n, 16n>, ~TA.Mat<2048n, 27n>, ~T.Conv2dNB(2n, 3n, 16n, 3n, 31n, 31n, 1n, 0n, 0n, {==}, {==}), mat(16n, 27n, 221), mat(2048n, 3n, 222), mat(2048n, 16n, 223), mat(16n, 27n, 224)), run(~TA.Mat<16n, 27n>, ~TA.Mat<2048n, 3n>, ~TA.Mat<2048n, 16n>, ~TA.Mat<2048n, 27n>, ~G.Conv2dNB(2n, 3n, 16n, 3n, 31n, 31n, 1n, 0n, 0n, {==}, {==}), mat(16n, 27n, 221), mat(2048n, 3n, 222), mat(2048n, 16n, 223), mat(16n, 27n, 224))),
    c_convnb(2n, 3n, 2n, 3n, 6n, 4n, 1n, 1n, run(~TA.Mat<2n, 27n>, ~TA.Mat<70n, 3n>, ~TA.Mat<24n, 2n>, ~TA.Mat<24n, 27n>, ~T.Conv2dNB(2n, 3n, 2n, 3n, 6n, 4n, 1n, 1n, 0n, {==}, {==}), mat(2n, 27n, 231), mat(70n, 3n, 232), mat(24n, 2n, 233), mat(2n, 27n, 234)), run(~TA.Mat<2n, 27n>, ~TA.Mat<70n, 3n>, ~TA.Mat<24n, 2n>, ~TA.Mat<24n, 27n>, ~G.Conv2dNB(2n, 3n, 2n, 3n, 6n, 4n, 1n, 1n, 0n, {==}, {==}), mat(2n, 27n, 231), mat(70n, 3n, 232), mat(24n, 2n, 233), mat(2n, 27n, 234))),
    c_convnb(2n, 3n, 2n, 3n, 6n, 5n, 1n, 1n, run(~TA.Mat<2n, 27n>, ~TA.Mat<84n, 3n>, ~TA.Mat<24n, 2n>, ~TA.Mat<24n, 27n>, ~T.Conv2dNB(2n, 3n, 2n, 3n, 6n, 5n, 1n, 1n, 0n, {==}, {==}), mat(2n, 27n, 241), mat(84n, 3n, 242), mat(24n, 2n, 243), mat(2n, 27n, 244)), run(~TA.Mat<2n, 27n>, ~TA.Mat<84n, 3n>, ~TA.Mat<24n, 2n>, ~TA.Mat<24n, 27n>, ~G.Conv2dNB(2n, 3n, 2n, 3n, 6n, 5n, 1n, 1n, 0n, {==}, {==}), mat(2n, 27n, 241), mat(84n, 3n, 242), mat(24n, 2n, 243), mat(2n, 27n, 244))))

# ---- MaxPool2d: y and dX. Windows that overlap by one row and column (2 images of 3 channels, 9 x 7, k 3, s 2);
# windows that tile, at a size past 2^14 leaves (4 x 16 x 32 x 32, k 2, s 2); every window over its neighbours, so a
# cell is the maximum of up to nine of them and dX adds their gradients, on an input of five levels, so that most of its
# 14,400 windows hold their maximum more than once and the first cell must take it (2 x 8 x 32 x 32, k 3, s 1); and a
# stride past the kernel, which leaves cells no window reads (1 x 5 x 7 x 5, k 2, s 3) ----

def c_mp(+rows: Nat, +orows: Nat, +c: Nat, a: RR<Unit, TA.Mat<rows, c>, TA.Mat<orows, c>>, z: RR<Unit, TA.Mat<rows, c>, TA.Mat<orows, c>>) -> U32:
  match a z:
    case RR{y1, d1, g1} RR{y2, d2, g2}: u32_max(dm(orows, c, y1, y2), dm(rows, c, d1, d2))

def maxpool() -> U32:
  max4(
    c_mp(126n, 24n, 3n, run(~Unit, ~TA.Mat<126n, 3n>, ~TA.Mat<24n, 3n>, ~TA.Mat<126n, 3n>, ~T.MaxPool2d(2n, 3n, 6n, 4n, 3n, 1n), Unit{}, mat(126n, 3n, 251), mat(24n, 3n, 252), Unit{}), run(~Unit, ~TA.Mat<126n, 3n>, ~TA.Mat<24n, 3n>, ~TA.Mat<126n, 3n>, ~G.MaxPool2d(2n, 3n, 6n, 4n, 3n, 1n), Unit{}, mat(126n, 3n, 251), mat(24n, 3n, 252), Unit{})),
    c_mp(4096n, 1024n, 16n, run(~Unit, ~TA.Mat<4096n, 16n>, ~TA.Mat<1024n, 16n>, ~TA.Mat<4096n, 16n>, ~T.MaxPool2d(4n, 16n, 30n, 30n, 2n, 1n), Unit{}, mat(4096n, 16n, 253), mat(1024n, 16n, 254), Unit{}), run(~Unit, ~TA.Mat<4096n, 16n>, ~TA.Mat<1024n, 16n>, ~TA.Mat<4096n, 16n>, ~G.MaxPool2d(4n, 16n, 30n, 30n, 2n, 1n), Unit{}, mat(4096n, 16n, 253), mat(1024n, 16n, 254), Unit{})),
    c_mp(2048n, 1800n, 8n, run(~Unit, ~TA.Mat<2048n, 8n>, ~TA.Mat<1800n, 8n>, ~TA.Mat<2048n, 8n>, ~T.MaxPool2d(2n, 8n, 29n, 29n, 3n, 0n), Unit{}, matq(2048n, 8n, 255), mat(1800n, 8n, 256), Unit{}), run(~Unit, ~TA.Mat<2048n, 8n>, ~TA.Mat<1800n, 8n>, ~TA.Mat<2048n, 8n>, ~G.MaxPool2d(2n, 8n, 29n, 29n, 3n, 0n), Unit{}, matq(2048n, 8n, 255), mat(1800n, 8n, 256), Unit{})),
    c_mp(35n, 4n, 5n, run(~Unit, ~TA.Mat<35n, 5n>, ~TA.Mat<4n, 5n>, ~TA.Mat<35n, 5n>, ~T.MaxPool2d(1n, 5n, 5n, 3n, 2n, 2n), Unit{}, mat(35n, 5n, 257), mat(4n, 5n, 258), Unit{}), run(~Unit, ~TA.Mat<35n, 5n>, ~TA.Mat<4n, 5n>, ~TA.Mat<35n, 5n>, ~G.MaxPool2d(1n, 5n, 5n, 3n, 2n, 2n), Unit{}, mat(35n, 5n, 257), mat(4n, 5n, 258), Unit{})))

# ---- GroupNorm: y, dx and the gain's and bias's gradients (added into gradients that are not zero); 8 images of 64
# pixels in 8 groups of 16 channels, and 3 images of 5 pixels in 3 groups of 2 ----

def c_gn(+m: Nat, +d: Nat, a: RR<T.LN<d>, TA.Mat<m, d>, TA.Mat<m, d>>, b: RR<T.LN<d>, TA.Mat<m, d>, TA.Mat<m, d>>) -> U32:
  match a b:
    case RR{y1, d1, T.LN{g1, b1}} RR{y2, d2, T.LN{g2, b2}}: max4(dm(m, d, y1, y2), dm(m, d, d1, d2), dm(1n, d, g1, g2), dm(1n, d, b1, b2))

def lnp(+d: Nat, +s: U32) -> T.LN<d>:
  T.LN{mat(1n, d, s), mat(1n, d, (s + 1 : U32))}

def gn1(+s: U32) -> U32:
  c_gn(15n, 6n, run(~T.LN<6n>, ~TA.Mat<15n, 6n>, ~TA.Mat<15n, 6n>, ~TA.Mat<15n, 6n>, ~T.GroupNorm(3n, 5n, 3n, 2n, 0.00001), lnp(6n, s), mat(15n, 6n, (s + 2 : U32)), mat(15n, 6n, (s + 3 : U32)), lnp(6n, (s + 4 : U32))), run(~T.LN<6n>, ~TA.Mat<15n, 6n>, ~TA.Mat<15n, 6n>, ~TA.Mat<15n, 6n>, ~G.GroupNorm(3n, 5n, 3n, 2n, 0.00001), lnp(6n, s), mat(15n, 6n, (s + 2 : U32)), mat(15n, 6n, (s + 3 : U32)), lnp(6n, (s + 4 : U32))))

def gn() -> U32:
  u32_max(c_gn(512n, 128n, run(~T.LN<128n>, ~TA.Mat<512n, 128n>, ~TA.Mat<512n, 128n>, ~TA.Mat<512n, 128n>, ~T.GroupNorm(8n, 64n, 8n, 16n, 0.00001), lnp(128n, 101), mat(512n, 128n, 103), mat(512n, 128n, 104), lnp(128n, 105)), run(~T.LN<128n>, ~TA.Mat<512n, 128n>, ~TA.Mat<512n, 128n>, ~TA.Mat<512n, 128n>, ~G.GroupNorm(8n, 64n, 8n, 16n, 0.00001), lnp(128n, 101), mat(512n, 128n, 103), mat(512n, 128n, 104), lnp(128n, 105))), gn1(111))

# ---- Conv1d: grouped + strided + dilated, and depthwise k=7 (non-zero initial gradients) ----

def c_conv1d(+n: Nat, +g1: Nat, +cg: Nat, +cog: Nat, +k1: Nat, +ts: Nat, +p: Nat, +s1: Nat, +d1: Nat,
  a: RR<T.Lin<T.c1k(cg, k1), T.c1ch(g1, cog)>, TA.Mat<Nat.mul(n, T.c1len(k1, d1, ts, p)), T.c1ch(g1, cg)>, TA.Mat<Nat.mul(n, T.c1out(k1, d1, ts, p, s1)), T.c1ch(g1, cog)>>,
  b: RR<T.Lin<T.c1k(cg, k1), T.c1ch(g1, cog)>, TA.Mat<Nat.mul(n, T.c1len(k1, d1, ts, p)), T.c1ch(g1, cg)>, TA.Mat<Nat.mul(n, T.c1out(k1, d1, ts, p, s1)), T.c1ch(g1, cog)>>) -> U32:
  match a b:
    case RR{y1, d1x, g1p} RR{y2, d2x, g2p}:
      max3(dm(Nat.mul(n, T.c1out(k1, d1, ts, p, s1)), T.c1ch(g1, cog), y1, y2),
           dm(Nat.mul(n, T.c1len(k1, d1, ts, p)), T.c1ch(g1, cg), d1x, d2x),
           c_lin(T.c1k(cg, k1), T.c1ch(g1, cog), g1p, g2p))

def conv1d_grp() -> U32:
  c_conv1d(2n, 1n, 2n, 3n, 2n, 5n, 1n, 1n, 1n,
    run(~T.Lin<6n, 6n>, ~TA.Mat<16n, 4n>, ~TA.Mat<6n, 6n>, ~TA.Mat<12n, 6n>, ~T.Conv1d(2n, 1n, 2n, 3n, 2n, 5n, 1n, 1n, 1n, 0n, {==}), T.Lin{mat(6n, 6n, 211), mat(1n, 6n, 212)}, mat(16n, 4n, 213), mat(6n, 6n, 214), T.Lin{mat(6n, 6n, 215), mat(1n, 6n, 216)}),
    run(~T.Lin<6n, 6n>, ~TA.Mat<16n, 4n>, ~TA.Mat<6n, 6n>, ~TA.Mat<12n, 6n>, ~G.Conv1d(2n, 1n, 2n, 3n, 2n, 5n, 1n, 1n, 1n, 0n, {==}), T.Lin{mat(6n, 6n, 211), mat(1n, 6n, 212)}, mat(16n, 4n, 213), mat(6n, 6n, 214), T.Lin{mat(6n, 6n, 215), mat(1n, 6n, 216)}))

def conv1d_dw() -> U32:
  c_conv1d(2n, 7n, 1n, 1n, 6n, 15n, 3n, 0n, 0n,
    run(~T.Lin<7n, 8n>, ~TA.Mat<32n, 8n>, ~TA.Mat<32n, 8n>, ~TA.Mat<256n, 7n>, ~T.Conv1d(2n, 7n, 1n, 1n, 6n, 15n, 3n, 0n, 0n, 0n, {==}), T.Lin{mat(8n, 7n, 221), mat(1n, 8n, 222)}, mat(32n, 8n, 223), mat(32n, 8n, 224), T.Lin{mat(8n, 7n, 225), mat(1n, 8n, 226)}),
    run(~T.Lin<7n, 8n>, ~TA.Mat<32n, 8n>, ~TA.Mat<32n, 8n>, ~TA.Mat<256n, 7n>, ~G.Conv1d(2n, 7n, 1n, 1n, 6n, 15n, 3n, 0n, 0n, 0n, {==}), T.Lin{mat(8n, 7n, 221), mat(1n, 8n, 222)}, mat(32n, 8n, 223), mat(32n, 8n, 224), T.Lin{mat(8n, 7n, 225), mat(1n, 8n, 226)}))

def conv1d() -> U32:
  u32_max(conv1d_grp(), conv1d_dw())

# ---- ConvTranspose1d: with its bias (stride 4, dilation 2, output_padding 3), and grouped without it (non-zero initial
# gradients); the shapes are reference/convtranspose1d_check.py's "holes" and "grouped" ----

def c_wb(a: T.Two<TA.Mat<2n, 4n>, TA.Mat<1n, 4n>>, b: T.Two<TA.Mat<2n, 4n>, TA.Mat<1n, 4n>>) -> U32:
  match a b:
    case T.Two{w1, b1} T.Two{w2, b2}: u32_max(dm(2n, 4n, w1, w2), dm(1n, 4n, b1, b2))

def c_ct1b(a: RR<T.Two<TA.Mat<2n, 4n>, TA.Mat<1n, 4n>>, TA.Mat<6n, 2n>, TA.Mat<24n, 4n>>,
  b: RR<T.Two<TA.Mat<2n, 4n>, TA.Mat<1n, 4n>>, TA.Mat<6n, 2n>, TA.Mat<24n, 4n>>) -> U32:
  match a b:
    case RR{y1, d1x, g1p} RR{y2, d2x, g2p}:
      max3(dm(24n, 4n, y1, y2), dm(6n, 2n, d1x, d2x), c_wb(g1p, g2p))

def ct1_bias() -> U32:
  c_ct1b(
    run(~T.Two<TA.Mat<2n, 4n>, TA.Mat<1n, 4n>>, ~TA.Mat<6n, 2n>, ~TA.Mat<24n, 4n>, ~T.Two<TA.Mat<6n, 2n>, Unit>, ~T.ConvTranspose1d(2n, 1n, 1n, 2n, 1n, 2n, 1n, 3n, 1n, 3n, {==}), T.Two{mat(2n, 4n, 231), mat(1n, 4n, 232)}, mat(6n, 2n, 233), mat(24n, 4n, 234), T.Two{mat(2n, 4n, 235), mat(1n, 4n, 236)}),
    run(~T.Two<TA.Mat<2n, 4n>, TA.Mat<1n, 4n>>, ~TA.Mat<6n, 2n>, ~TA.Mat<24n, 4n>, ~T.Two<TA.Mat<6n, 2n>, Unit>, ~G.ConvTranspose1d(2n, 1n, 1n, 2n, 1n, 2n, 1n, 3n, 1n, 3n, {==}), T.Two{mat(2n, 4n, 231), mat(1n, 4n, 232)}, mat(6n, 2n, 233), mat(24n, 4n, 234), T.Two{mat(2n, 4n, 235), mat(1n, 4n, 236)}))

def c_ct1nb(a: RR<TA.Mat<4n, 12n>, TA.Mat<6n, 4n>, TA.Mat<10n, 6n>>, b: RR<TA.Mat<4n, 12n>, TA.Mat<6n, 4n>, TA.Mat<10n, 6n>>) -> U32:
  match a b:
    case RR{y1, d1x, g1p} RR{y2, d2x, g2p}:
      max3(dm(10n, 6n, y1, y2), dm(6n, 4n, d1x, d2x), dm(4n, 12n, g1p, g2p))

def ct1_grouped() -> U32:
  c_ct1nb(
    run(~TA.Mat<4n, 12n>, ~TA.Mat<6n, 4n>, ~TA.Mat<10n, 6n>, ~TA.Mat<6n, 4n>, ~T.ConvTranspose1dNB(2n, 1n, 2n, 3n, 3n, 2n, 2n, 1n, 0n, 1n, {==}), mat(4n, 12n, 241), mat(6n, 4n, 242), mat(10n, 6n, 243), mat(4n, 12n, 244)),
    run(~TA.Mat<4n, 12n>, ~TA.Mat<6n, 4n>, ~TA.Mat<10n, 6n>, ~TA.Mat<6n, 4n>, ~G.ConvTranspose1dNB(2n, 1n, 2n, 3n, 3n, 2n, 2n, 1n, 0n, 1n, {==}), mat(4n, 12n, 241), mat(6n, 4n, 242), mat(10n, 6n, 243), mat(4n, 12n, 244)))

def convtranspose1d() -> U32:
  u32_max(ct1_bias(), ct1_grouped())

# every case, on one line
def all_cases() -> IO(Unit):
  IO.print(U32.show(silu()) ++ " " ++ U32.show(mul2()) ++ " " ++ U32.show(sumdup()) ++ " " ++ U32.show(rms()) ++ " " ++ U32.show(rope()) ++ " " ++ U32.show(attn()) ++ " " ++ U32.show(step(T.SGD{0.01}, 0n)) ++ " " ++ U32.show(step(T.Momentum{0.01, 0.9}, 1n)) ++ " " ++ U32.show(step(T.Opt.at(T.CAdamW{0.001, 0.9, 0.999, 0.00000001, 0.01, 0.1, 0.001}, 0.1, 0.001), 2n)) ++ " " ++ U32.show(mse()) ++ " " ++ U32.show(emb()) ++ " " ++ U32.show(ce()) ++ " " ++ U32.show(attn_small()) ++ " " ++ U32.show(gn()) ++ " " ++ U32.show(attnf()) ++ " " ++ U32.show(attnf_small()) ++ " " ++ U32.show(conv2d()) ++ " " ++ U32.show(gelue_y()) ++ " " ++ U32.show(gelue_dx()) ++ " " ++ U32.show(tile_y()) ++ " " ++ U32.show(tile_dx()) ++ " " ++ U32.show(rope2_y()) ++ " " ++ U32.show(rope2_dx()) ++ " " ++ U32.show(convnb()) ++ " " ++ U32.show(maxpool()) ++ " " ++ U32.show(conv1d()) ++ " " ++ U32.show(convtranspose1d()))

# case k alone (0 = SiLU .. 24 = MaxPool2d, 25 = Conv1d, 26 = ConvTranspose1d). In the line above, a case's bangs can follow host work in the same
# evaluation and then run on the CPU threads: under nsys, the whole line made 15 bangs on the device, and cross-entropy
# read 0 ulps there against 4 alone. So make gpu runs each case as its own program (nsys: every case's bangs on the
# device, 2026-10-21).
def one_26(k: Nat) -> U32:
  match k:
    case 0n: convtranspose1d()
    case 1n+q: 4294967295

def one_25(k: Nat) -> U32:
  match k:
    case 0n: conv1d()
    case 1n+q: one_26(q)

def one_24(k: Nat) -> U32:
  match k:
    case 0n: maxpool()
    case 1n+q: one_25(q)

def one_23(k: Nat) -> U32:
  match k:
    case 0n: convnb()
    case 1n+q: one_24(q)

def one_22(k: Nat) -> U32:
  match k:
    case 0n: rope2_dx()
    case 1n+q: one_23(q)

def one_21(k: Nat) -> U32:
  match k:
    case 0n: rope2_y()
    case 1n+q: one_22(q)

def one_20(k: Nat) -> U32:
  match k:
    case 0n: tile_dx()
    case 1n+q: one_21(q)

def one_19(k: Nat) -> U32:
  match k:
    case 0n: tile_y()
    case 1n+q: one_20(q)

def one_18(k: Nat) -> U32:
  match k:
    case 0n: gelue_dx()
    case 1n+q: one_19(q)

def one_17(k: Nat) -> U32:
  match k:
    case 0n: gelue_y()
    case 1n+q: one_18(q)

def one_16(k: Nat) -> U32:
  match k:
    case 0n: conv2d()
    case 1n+q: one_17(q)

def one_15(k: Nat) -> U32:
  match k:
    case 0n: attnf_small()
    case 1n+q: one_16(q)

def one_14(k: Nat) -> U32:
  match k:
    case 0n: attnf()
    case 1n+q: one_15(q)

def one_13(k: Nat) -> U32:
  match k:
    case 0n: gn()
    case 1n+q: one_14(q)

def one_12(k: Nat) -> U32:
  match k:
    case 0n: attn_small()
    case 1n+q: one_13(q)

def one_11(k: Nat) -> U32:
  match k:
    case 0n: ce()
    case 1n+q: one_12(q)

def one_10(k: Nat) -> U32:
  match k:
    case 0n: emb()
    case 1n+q: one_11(q)

def one_9(k: Nat) -> U32:
  match k:
    case 0n: mse()
    case 1n+q: one_10(q)

def one_8(k: Nat) -> U32:
  match k:
    case 0n: step(T.Opt.at(T.CAdamW{0.001, 0.9, 0.999, 0.00000001, 0.01, 0.1, 0.001}, 0.1, 0.001), 2n)
    case 1n+q: one_9(q)

def one_7(k: Nat) -> U32:
  match k:
    case 0n: step(T.Momentum{0.01, 0.9}, 1n)
    case 1n+q: one_8(q)

def one_6(k: Nat) -> U32:
  match k:
    case 0n: step(T.SGD{0.01}, 0n)
    case 1n+q: one_7(q)

def one_5(k: Nat) -> U32:
  match k:
    case 0n: attn()
    case 1n+q: one_6(q)

def one_4(k: Nat) -> U32:
  match k:
    case 0n: rope()
    case 1n+q: one_5(q)

def one_3(k: Nat) -> U32:
  match k:
    case 0n: rms()
    case 1n+q: one_4(q)

def one_2(k: Nat) -> U32:
  match k:
    case 0n: sumdup()
    case 1n+q: one_3(q)

def one_1(k: Nat) -> U32:
  match k:
    case 0n: mul2()
    case 1n+q: one_2(q)

def one(k: Nat) -> U32:
  match k:
    case 0n: silu()
    case 1n+q: one_1(q)

# an argument other than a case number is an error: since Bend 2.0.38 a runtime option goes between +RTS and -RTS, and
# one written without them arrives here while the program runs with the default options
def bad_arg(a: String) -> IO(Unit):
  do IO<Unit>:
    IO.print_err("unexpected argument " ++ a ++ ": a case number or none (runtime options go between +RTS and -RTS)")
    IO.exit(2)

def one_m(m: Maybe<&2, Nat>, a: String) -> IO(Unit):
  match m:
    case Some{k}: IO.print(U32.show(one(k)))
    case None{}: bad_arg(a)

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Nil{}: all_cases()
    case Con{prog, Nil{}}: all_cases()
    case Con{prog, Con{+a, Nil{}}}: one_m(Nat.read(a), a)
    case Con{prog, Con{a, Con{b, t}}}: bad_arg(a)

# no argument: every case on one line; `gpu_layers_test <k>`: case k alone; anything else is an error
def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
