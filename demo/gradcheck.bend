# Gradcheck: each layer's backward against central differences of its own forward.
#
#   .scratch/gradcheck
#
# For a layer, params p, input x and direction dy, L = sum(dy * forward(p, x)). Layer.bwd
# returns dL/dx and dL/dp. The numeric derivative is (L(v + eps) - L(v - eps)) / 2 eps for
# every input cell and every parameter cell (through dump/load, so the walk is the layer's
# own). Prints the largest absolute and relative (|a - n| / (|n| + 1)) difference for dx and
# dP, as raw words; reference/gradcheck.py decodes and gates them.
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import ../torch/main.bend as T

def eps() -> F32: 0.01

def absf(+neg: Bool, +x: F32) -> F32:
  match neg:
    case True{}: (0.0 - x : F32)
    case False{}: x

def maxf(+gt: Bool, +a: F32, +b: F32) -> F32:
  match gt:
    case True{}: a
    case False{}: b

def dota(xs: List<&2, F32>, ys: List<&2, F32>, +acc: F32) -> F32:
  match xs ys:
    case Nil{} _:
      acc
    case Con{x, t} Con{y, u}:
      dota(t, u, (acc + (x * y : F32) : F32))
    case _ Nil{}:
      acc

# xs with cell i replaced by v
def pert(+i: Nat, +v: F32, xs: List<&2, F32>) -> List<&2, F32>:
  match i xs:
    case 0n Con{h, t}:
      Con{v, t}
    case 1n+q Con{h, t}:
      Con{h, pert(q, v, t)}
    case _ Nil{}:
      Nil{}

def cell_of(+j: Nat, xs: List<&2, F32>) -> F32:
  match j xs:
    case 0n Con{h, t}:
      h
    case 1n+q Con{h, t}:
      cell_of(q, t)
    case _ Nil{}:
      0.0

# d replaces the running maximum m; a NaN d does too, and then stays
def worse(+d: F32, +m: F32) -> Bool:
  Bool.or(Bool.not(F32.is_eq(d, d)), F32.is_gt(d, m))

type AE is Type:
  AE{a: F32, r: F32}

def errs(xs: List<&2, F32>, ys: List<&2, F32>, +ma: F32, +mr: F32) -> AE:
  match xs ys:
    case Nil{} Nil{}:
      AE{ma, mr}
    case Con{x, t} Con{+y, u}:
      +d0 = (x - y : F32)
      +d = absf(F32.is_lt(d0, 0.0), d0)
      +q = (d / (absf(F32.is_lt(y, 0.0), y) + 1.0) : F32)
      errs(t, u, maxf(worse(d, ma), d, ma), maxf(worse(q, mr), q, mr))
    case _ _:
      AE{1.0, 1.0}

def show_dx(+name: String, e: AE) -> IO(Unit):
  match e:
    case AE{a, r}:
      IO.print(name ++ ".dx " ++ U32.show(T.bits(a)) ++ " " ++ U32.show(T.bits(r)))

def show_dp(+name: String, e: AE) -> IO(Unit):
  match e:
    case AE{a, r}:
      IO.print(name ++ ".dp " ++ U32.show(T.bits(a)) ++ " " ++ U32.show(T.bits(r)))

# a value from a fixed formula, so every list and matrix is rebuilt on demand
def vgen(+i: Nat) -> F32:
  (((F32.from_nat(Nat.mod(Nat.mul(i, 7n), 11n)) - 5.0 : F32) / 4.0 : F32))

def lst(+r: Nat, +c: Nat, m: TA.Mat<r, c>) -> List<&2, F32>:
  T.ml_list(r, c, TA.Mat.to_list(r, c, m))

def vals(+k: Nat, +i: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{vgen(i), vals(q, Nat.add(i, 1n))}

# ---------------------------------------------------------------- Linear: y = x·Wᵀ + b

def lin_n() -> Nat: 2n
def lin_i() -> Nat: 3n
def lin_o() -> Nat: 2n

def lin_l() -> T.Layer<T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>>:
  T.Linear(2n, 3n, 2n, 0n)

def lin_pl(r: T.PL<T.Lin<3n, 2n>>) -> T.Lin<3n, 2n>:
  match r:
    case T.PL{p, xs}:
      p

def lin_pof4(r: T.PA<T.Lin<3n, 2n>>) -> T.Lin<3n, 2n>:
  match r:
    case T.PA{p, xs, off}:
      p

def lin_pof3(p: T.Lin<3n, 2n>, m: TA.Mat<1n, Nat.mul(2n, Nat.add(1n, 3n))>) -> T.Lin<3n, 2n>:
  match m:
    case TA.Mat{a}:
      lin_pof4(T.Layer.load(T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>, lin_l(), p, a, 0))

def lin_pof2(+j: Nat, +v: F32, r: T.PL<T.Lin<3n, 2n>>) -> T.Lin<3n, 2n>:
  match r:
    case T.PL{p, xs}:
      lin_pof3(p, TA.Mat.from_list(1n, Nat.mul(2n, Nat.add(1n, 3n)), pert(j, v, xs)))

def lin_p() -> T.Lin<3n, 2n>:
  lin_pof3(T.Layer.zeros(T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>, lin_l()),
    TA.Mat.from_list(1n, Nat.mul(2n, Nat.add(1n, 3n)), vals(Nat.mul(2n, Nat.add(1n, 3n)), 1n)))

def lin_plxs(r: T.PL<T.Lin<3n, 2n>>) -> List<&2, F32>:
  match r:
    case T.PL{p, xs}:
      xs

def lin_pxs() -> List<&2, F32>:
  lin_plxs(T.Layer.dump(T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>, lin_l(), lin_p()))

def lin_xs() -> List<&2, F32>:
  vals(Nat.mul(lin_n(), lin_i()), 0n)

def lin_dl() -> List<&2, F32>:
  vals(Nat.mul(lin_n(), lin_o()), 3n)

def lin_x() -> TA.Mat<lin_n(), lin_i()>:
  TA.Mat.from_list(lin_n(), lin_i(), lin_xs())

def lin_dy() -> TA.Mat<lin_n(), lin_o()>:
  TA.Mat.from_list(lin_n(), lin_o(), lin_dl())

def lin_f(r: T.Fwd<T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>>) -> TA.Mat<lin_n(), lin_o()>:
  match r:
    case T.Fwd{pp, y, ss}:
      y

def lin_y(p: T.Lin<3n, 2n>, x: TA.Mat<lin_n(), lin_i()>) -> TA.Mat<lin_n(), lin_o()>:
  lin_f(T.Layer.fwd(T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>, lin_l(), p, x))

def lin_L(p: T.Lin<3n, 2n>, x: TA.Mat<lin_n(), lin_i()>) -> F32:
  dota(lin_dl(), lst(lin_n(), lin_o(), lin_y(p, x)), 0.0)

def lin_nxj(+j: Nat) -> F32:
  +v = cell_of(j, lin_xs())
  ((lin_L(lin_p(), TA.Mat.from_list(lin_n(), lin_i(), pert(j, (v + eps() : F32), lin_xs())))
    - lin_L(lin_p(), TA.Mat.from_list(lin_n(), lin_i(), pert(j, (v - eps() : F32), lin_xs()))) : F32)
    / (2.0 * eps() : F32) : F32)

def lin_nx(+k: Nat, +j: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{lin_nxj(j), lin_nx(q, Nat.add(j, 1n))}

def lin_pof(+j: Nat, +v: F32) -> T.Lin<3n, 2n>:
  lin_pof2(j, v, T.Layer.dump(T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>, lin_l(), lin_p()))

def lin_npj(+j: Nat) -> F32:
  +v = cell_of(j, lin_pxs())
  ((lin_L(lin_pof(j, (v + eps() : F32)), lin_x())
    - lin_L(lin_pof(j, (v - eps() : F32)), lin_x()) : F32)
    / (2.0 * eps() : F32) : F32)

def lin_np(+k: Nat, +j: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{lin_npj(j), lin_np(q, Nat.add(j, 1n))}

def lin_st2(r: T.Fwd<T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>>) -> TA.Mat<lin_n(), lin_i()>:
  match r:
    case T.Fwd{pp, y, ss}:
      ss

def lin_st() -> TA.Mat<lin_n(), lin_i()>:
  lin_st2(T.Layer.fwd(T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>, lin_l(), lin_p(), lin_x()))

def lin_bwd() -> T.Bwd<T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>>:
  T.Layer.bwd(T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>, lin_l(), lin_p(), lin_st(), lin_dy(),
    T.Layer.zeros(T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>, lin_l()))

def lin_gx2(r: T.Bwd<T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>>) -> TA.Mat<lin_n(), lin_i()>:
  match r:
    case T.Bwd{p, dx, g}:
      dx

def lin_gp2(r: T.Bwd<T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>>) -> T.Lin<3n, 2n>:
  match r:
    case T.Bwd{p, dx, g}:
      g

def lin_gx() -> TA.Mat<lin_n(), lin_i()>:
  lin_gx2(lin_bwd())

def lin_gp() -> List<&2, F32>:
  lin_plxs(T.Layer.dump(T.Lin<3n, 2n>, TA.Mat<lin_n(), lin_i()>, TA.Mat<lin_n(), lin_o()>, TA.Mat<lin_n(), lin_i()>, lin_l(), lin_gp2(lin_bwd())))

def lin_check(u: Unit) -> IO(Unit):
  do IO<Unit>:
    show_dx("lin", errs(lst(lin_n(), lin_i(), lin_gx()), lin_nx(Nat.mul(lin_n(), lin_i()), 0n), 0.0, 0.0))
    show_dp("lin", errs(lin_gp(), lin_np(Nat.mul(2n, Nat.add(1n, 3n)), 0n), 0.0, 0.0))

# ---------------------------------------------------------------- LayerNorm: y = (x - mean) / sqrt(var + eps) * g + b

def ln_n() -> Nat: 2n
def ln_i() -> Nat: 3n
def ln_o() -> Nat: 3n

def ln_l() -> T.Layer<T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>>:
  T.LayerNorm(2n, 3n, 0.00001)

def ln_pl(r: T.PL<T.LN<3n>>) -> T.LN<3n>:
  match r:
    case T.PL{p, xs}:
      p

def ln_p() -> T.LN<3n>:
  ln_pl(T.Layer.dump(T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>, ln_l(),
    T.Layer.init(T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>, ln_l())))

def ln_plxs(r: T.PL<T.LN<3n>>) -> List<&2, F32>:
  match r:
    case T.PL{p, xs}:
      xs

def ln_pxs() -> List<&2, F32>:
  ln_plxs(T.Layer.dump(T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>, ln_l(), ln_p()))

def ln_xs() -> List<&2, F32>:
  vals(Nat.mul(ln_n(), ln_i()), 0n)

def ln_dl() -> List<&2, F32>:
  vals(Nat.mul(ln_n(), ln_o()), 3n)

def ln_x() -> TA.Mat<ln_n(), ln_i()>:
  TA.Mat.from_list(ln_n(), ln_i(), ln_xs())

def ln_dy() -> TA.Mat<ln_n(), ln_o()>:
  TA.Mat.from_list(ln_n(), ln_o(), ln_dl())

def ln_f(r: T.Fwd<T.LN<3n>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>>) -> TA.Mat<ln_n(), ln_o()>:
  match r:
    case T.Fwd{pp, y, ss}:
      y

def ln_y(p: T.LN<3n>, x: TA.Mat<ln_n(), ln_i()>) -> TA.Mat<ln_n(), ln_o()>:
  ln_f(T.Layer.fwd(T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>, ln_l(), p, x))

def ln_L(p: T.LN<3n>, x: TA.Mat<ln_n(), ln_i()>) -> F32:
  dota(ln_dl(), lst(ln_n(), ln_o(), ln_y(p, x)), 0.0)

def ln_nxj(+j: Nat) -> F32:
  +v = cell_of(j, ln_xs())
  ((ln_L(ln_p(), TA.Mat.from_list(ln_n(), ln_i(), pert(j, (v + eps() : F32), ln_xs())))
    - ln_L(ln_p(), TA.Mat.from_list(ln_n(), ln_i(), pert(j, (v - eps() : F32), ln_xs()))) : F32)
    / (2.0 * eps() : F32) : F32)

def ln_nx(+k: Nat, +j: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{ln_nxj(j), ln_nx(q, Nat.add(j, 1n))}

def ln_pof4(r: T.PA<T.LN<3n>>) -> T.LN<3n>:
  match r:
    case T.PA{p, xs, off}:
      p

def ln_pof3(p: T.LN<3n>, m: TA.Mat<1n, Nat.mul(2n, 3n)>) -> T.LN<3n>:
  match m:
    case TA.Mat{a}:
      ln_pof4(T.Layer.load(T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>, ln_l(), p, a, 0))

def ln_pof2(+j: Nat, +v: F32, r: T.PL<T.LN<3n>>) -> T.LN<3n>:
  match r:
    case T.PL{p, xs}:
      ln_pof3(p, TA.Mat.from_list(1n, Nat.mul(2n, 3n), pert(j, v, xs)))

def ln_pof(+j: Nat, +v: F32) -> T.LN<3n>:
  ln_pof2(j, v, T.Layer.dump(T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>, ln_l(), ln_p()))

def ln_npj(+j: Nat) -> F32:
  +v = cell_of(j, ln_pxs())
  ((ln_L(ln_pof(j, (v + eps() : F32)), ln_x())
    - ln_L(ln_pof(j, (v - eps() : F32)), ln_x()) : F32)
    / (2.0 * eps() : F32) : F32)

def ln_np(+k: Nat, +j: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{ln_npj(j), ln_np(q, Nat.add(j, 1n))}

def ln_st2(r: T.Fwd<T.LN<3n>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>>) -> TA.Mat<ln_n(), ln_i()>:
  match r:
    case T.Fwd{pp, y, ss}:
      ss

def ln_st() -> TA.Mat<ln_n(), ln_i()>:
  ln_st2(T.Layer.fwd(T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>, ln_l(), ln_p(), ln_x()))

def ln_bwd() -> T.Bwd<T.LN<3n>, TA.Mat<ln_n(), ln_i()>>:
  T.Layer.bwd(T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>, ln_l(), ln_p(), ln_st(), ln_dy(),
    T.Layer.zeros(T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>, ln_l()))

def ln_gx2(r: T.Bwd<T.LN<3n>, TA.Mat<ln_n(), ln_i()>>) -> TA.Mat<ln_n(), ln_i()>:
  match r:
    case T.Bwd{p, dx, g}:
      dx

def ln_gp2(r: T.Bwd<T.LN<3n>, TA.Mat<ln_n(), ln_i()>>) -> T.LN<3n>:
  match r:
    case T.Bwd{p, dx, g}:
      g

def ln_gx() -> TA.Mat<ln_n(), ln_i()>:
  ln_gx2(ln_bwd())

def ln_gp() -> List<&2, F32>:
  ln_plxs(T.Layer.dump(T.LN<3n>, TA.Mat<ln_n(), ln_i()>, TA.Mat<ln_n(), ln_o()>, TA.Mat<ln_n(), ln_i()>, ln_l(), ln_gp2(ln_bwd())))

def ln_check(u: Unit) -> IO(Unit):
  do IO<Unit>:
    show_dx("ln", errs(lst(ln_n(), ln_i(), ln_gx()), ln_nx(Nat.mul(ln_n(), ln_i()), 0n), 0.0, 0.0))
    show_dp("ln", errs(ln_gp(), ln_np(Nat.mul(2n, 3n), 0n), 0.0, 0.0))

# ---------------------------------------------------------------- GroupNorm: 2 images of 2 pixels, 1 group of 3 channels

def gn_n() -> Nat: 4n
def gn_i() -> Nat: 3n
def gn_o() -> Nat: 3n

def gn_l() -> T.Layer<T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>>:
  T.GroupNorm(2n, 2n, 1n, 3n, 0.00001)

def gn_pl(r: T.PL<T.LN<3n>>) -> T.LN<3n>:
  match r:
    case T.PL{p, xs}:
      p

def gn_p() -> T.LN<3n>:
  gn_pl(T.Layer.dump(T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>, gn_l(),
    T.Layer.init(T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>, gn_l())))

def gn_plxs(r: T.PL<T.LN<3n>>) -> List<&2, F32>:
  match r:
    case T.PL{p, xs}:
      xs

def gn_pxs() -> List<&2, F32>:
  gn_plxs(T.Layer.dump(T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>, gn_l(), gn_p()))

def gn_xs() -> List<&2, F32>:
  vals(Nat.mul(gn_n(), gn_i()), 0n)

def gn_dl() -> List<&2, F32>:
  vals(Nat.mul(gn_n(), gn_o()), 3n)

def gn_x() -> TA.Mat<gn_n(), gn_i()>:
  TA.Mat.from_list(gn_n(), gn_i(), gn_xs())

def gn_dy() -> TA.Mat<gn_n(), gn_o()>:
  TA.Mat.from_list(gn_n(), gn_o(), gn_dl())

def gn_f(r: T.Fwd<T.LN<3n>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>>) -> TA.Mat<gn_n(), gn_o()>:
  match r:
    case T.Fwd{pp, y, ss}:
      y

def gn_y(p: T.LN<3n>, x: TA.Mat<gn_n(), gn_i()>) -> TA.Mat<gn_n(), gn_o()>:
  gn_f(T.Layer.fwd(T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>, gn_l(), p, x))

def gn_L(p: T.LN<3n>, x: TA.Mat<gn_n(), gn_i()>) -> F32:
  dota(gn_dl(), lst(gn_n(), gn_o(), gn_y(p, x)), 0.0)

def gn_nxj(+j: Nat) -> F32:
  +v = cell_of(j, gn_xs())
  ((gn_L(gn_p(), TA.Mat.from_list(gn_n(), gn_i(), pert(j, (v + eps() : F32), gn_xs())))
    - gn_L(gn_p(), TA.Mat.from_list(gn_n(), gn_i(), pert(j, (v - eps() : F32), gn_xs()))) : F32)
    / (2.0 * eps() : F32) : F32)

def gn_nx(+k: Nat, +j: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{gn_nxj(j), gn_nx(q, Nat.add(j, 1n))}

def gn_pof4(r: T.PA<T.LN<3n>>) -> T.LN<3n>:
  match r:
    case T.PA{p, xs, off}:
      p

def gn_pof3(p: T.LN<3n>, m: TA.Mat<1n, Nat.mul(2n, 3n)>) -> T.LN<3n>:
  match m:
    case TA.Mat{a}:
      gn_pof4(T.Layer.load(T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>, gn_l(), p, a, 0))

def gn_pof2(+j: Nat, +v: F32, r: T.PL<T.LN<3n>>) -> T.LN<3n>:
  match r:
    case T.PL{p, xs}:
      gn_pof3(p, TA.Mat.from_list(1n, Nat.mul(2n, 3n), pert(j, v, xs)))

def gn_pof(+j: Nat, +v: F32) -> T.LN<3n>:
  gn_pof2(j, v, T.Layer.dump(T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>, gn_l(), gn_p()))

def gn_npj(+j: Nat) -> F32:
  +v = cell_of(j, gn_pxs())
  ((gn_L(gn_pof(j, (v + eps() : F32)), gn_x())
    - gn_L(gn_pof(j, (v - eps() : F32)), gn_x()) : F32)
    / (2.0 * eps() : F32) : F32)

def gn_np(+k: Nat, +j: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{gn_npj(j), gn_np(q, Nat.add(j, 1n))}

def gn_st2(r: T.Fwd<T.LN<3n>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>>) -> TA.Mat<gn_n(), gn_i()>:
  match r:
    case T.Fwd{pp, y, ss}:
      ss

def gn_st() -> TA.Mat<gn_n(), gn_i()>:
  gn_st2(T.Layer.fwd(T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>, gn_l(), gn_p(), gn_x()))

def gn_bwd() -> T.Bwd<T.LN<3n>, TA.Mat<gn_n(), gn_i()>>:
  T.Layer.bwd(T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>, gn_l(), gn_p(), gn_st(), gn_dy(),
    T.Layer.zeros(T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>, gn_l()))

def gn_gx2(r: T.Bwd<T.LN<3n>, TA.Mat<gn_n(), gn_i()>>) -> TA.Mat<gn_n(), gn_i()>:
  match r:
    case T.Bwd{p, dx, g}:
      dx

def gn_gp2(r: T.Bwd<T.LN<3n>, TA.Mat<gn_n(), gn_i()>>) -> T.LN<3n>:
  match r:
    case T.Bwd{p, dx, g}:
      g

def gn_gx() -> TA.Mat<gn_n(), gn_i()>:
  gn_gx2(gn_bwd())

def gn_gp() -> List<&2, F32>:
  gn_plxs(T.Layer.dump(T.LN<3n>, TA.Mat<gn_n(), gn_i()>, TA.Mat<gn_n(), gn_o()>, TA.Mat<gn_n(), gn_i()>, gn_l(), gn_gp2(gn_bwd())))

def gn_check(u: Unit) -> IO(Unit):
  do IO<Unit>:
    show_dx("gn", errs(lst(gn_n(), gn_i(), gn_gx()), gn_nx(Nat.mul(gn_n(), gn_i()), 0n), 0.0, 0.0))
    show_dp("gn", errs(gn_gp(), gn_np(Nat.mul(2n, 3n), 0n), 0.0, 0.0))

# ---------------------------------------------------------------- Conv2d: im2col then y = col·Wᵀ + b
# 1 image of 4x4, 2 channels, 2 outputs, 3x3 kernel, padding 1, stride 1 (hs = h + 2p - k = 3)

def cv_n() -> Nat: 1n
def cv_c() -> Nat: 2n
def cv_co() -> Nat: 2n
def cv_k() -> Nat: 3n
def cv_hs() -> Nat: 3n
def cv_ws() -> Nat: 3n
def cv_pad() -> Nat: 1n
def cv_xr() -> Nat: Nat.mul(cv_n(), T.chw(cv_k(), cv_hs(), cv_ws(), cv_pad()))
def cv_yr() -> Nat: Nat.mul(cv_n(), T.cohw(cv_k(), cv_hs(), cv_ws(), cv_pad(), 0n))
def cv_kk() -> Nat: T.ckk(cv_c(), cv_k())

def cv_l() -> T.Layer<T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>>:
  T.Conv2d(cv_n(), cv_c(), cv_co(), cv_k(), cv_hs(), cv_ws(), cv_pad(), 0n, 0n, {==}, {==})

def cv_pl(r: T.PL<T.Lin<cv_kk(), cv_co()>>) -> T.Lin<cv_kk(), cv_co()>:
  match r:
    case T.PL{p, xs}:
      p

def cv_plxs(r: T.PL<T.Lin<cv_kk(), cv_co()>>) -> List<&2, F32>:
  match r:
    case T.PL{p, xs}:
      xs

def cv_pof4(r: T.PA<T.Lin<cv_kk(), cv_co()>>) -> T.Lin<cv_kk(), cv_co()>:
  match r:
    case T.PA{p, xs, off}:
      p

def cv_pof3(p: T.Lin<cv_kk(), cv_co()>, m: TA.Mat<1n, Nat.mul(cv_co(), Nat.add(1n, cv_kk()))>) -> T.Lin<cv_kk(), cv_co()>:
  match m:
    case TA.Mat{a}:
      cv_pof4(T.Layer.load(T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>, cv_l(), p, a, 0))

def cv_pof2(+j: Nat, +v: F32, r: T.PL<T.Lin<cv_kk(), cv_co()>>) -> T.Lin<cv_kk(), cv_co()>:
  match r:
    case T.PL{p, xs}:
      cv_pof3(p, TA.Mat.from_list(1n, Nat.mul(cv_co(), Nat.add(1n, cv_kk())), pert(j, v, xs)))

def cv_p() -> T.Lin<cv_kk(), cv_co()>:
  cv_pof3(T.Layer.zeros(T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>, cv_l()),
    TA.Mat.from_list(1n, Nat.mul(cv_co(), Nat.add(1n, cv_kk())), vals(Nat.mul(cv_co(), Nat.add(1n, cv_kk())), 1n)))

def cv_pxs() -> List<&2, F32>:
  cv_plxs(T.Layer.dump(T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>, cv_l(), cv_p()))

def cv_xs() -> List<&2, F32>:
  vals(Nat.mul(cv_xr(), cv_c()), 0n)

def cv_dl() -> List<&2, F32>:
  vals(Nat.mul(cv_yr(), cv_co()), 3n)

def cv_x() -> TA.Mat<cv_xr(), cv_c()>:
  TA.Mat.from_list(cv_xr(), cv_c(), cv_xs())

def cv_dy() -> TA.Mat<cv_yr(), cv_co()>:
  TA.Mat.from_list(cv_yr(), cv_co(), cv_dl())

def cv_f(r: T.Fwd<T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>>) -> TA.Mat<cv_yr(), cv_co()>:
  match r:
    case T.Fwd{pp, y, ss}:
      y

def cv_y(p: T.Lin<cv_kk(), cv_co()>, x: TA.Mat<cv_xr(), cv_c()>) -> TA.Mat<cv_yr(), cv_co()>:
  cv_f(T.Layer.fwd(T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>, cv_l(), p, x))

def cv_L(p: T.Lin<cv_kk(), cv_co()>, x: TA.Mat<cv_xr(), cv_c()>) -> F32:
  dota(cv_dl(), lst(cv_yr(), cv_co(), cv_y(p, x)), 0.0)

def cv_nxj(+j: Nat) -> F32:
  +v = cell_of(j, cv_xs())
  ((cv_L(cv_p(), TA.Mat.from_list(cv_xr(), cv_c(), pert(j, (v + eps() : F32), cv_xs())))
    - cv_L(cv_p(), TA.Mat.from_list(cv_xr(), cv_c(), pert(j, (v - eps() : F32), cv_xs()))) : F32)
    / (2.0 * eps() : F32) : F32)

def cv_nx(+k: Nat, +j: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{cv_nxj(j), cv_nx(q, Nat.add(j, 1n))}

def cv_pof(+j: Nat, +v: F32) -> T.Lin<cv_kk(), cv_co()>:
  cv_pof2(j, v, T.Layer.dump(T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>, cv_l(), cv_p()))

def cv_npj(+j: Nat) -> F32:
  +v = cell_of(j, cv_pxs())
  ((cv_L(cv_pof(j, (v + eps() : F32)), cv_x()) - cv_L(cv_pof(j, (v - eps() : F32)), cv_x()) : F32)
    / (2.0 * eps() : F32) : F32)

def cv_np(+k: Nat, +j: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{cv_npj(j), cv_np(q, Nat.add(j, 1n))}

def cv_st2(r: T.Fwd<T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>>) -> TA.Mat<cv_yr(), cv_kk()>:
  match r:
    case T.Fwd{pp, y, ss}:
      ss

def cv_bwd() -> T.Bwd<T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>>:
  T.Layer.bwd(T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>, cv_l(), cv_p(),
    cv_st2(T.Layer.fwd(T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>, cv_l(), cv_p(), cv_x())),
    cv_dy(), T.Layer.zeros(T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>, cv_l()))

def cv_gx2(r: T.Bwd<T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>>) -> TA.Mat<cv_xr(), cv_c()>:
  match r:
    case T.Bwd{p, dx, g}:
      dx

def cv_gp2(r: T.Bwd<T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>>) -> T.Lin<cv_kk(), cv_co()>:
  match r:
    case T.Bwd{p, dx, g}:
      g

def cv_check(u: Unit) -> IO(Unit):
  do IO<Unit>:
    show_dx("cv", errs(lst(cv_xr(), cv_c(), cv_gx2(cv_bwd())), cv_nx(Nat.mul(cv_xr(), cv_c()), 0n), 0.0, 0.0))
    show_dp("cv", errs(cv_plxs(T.Layer.dump(T.Lin<cv_kk(), cv_co()>, TA.Mat<cv_xr(), cv_c()>, TA.Mat<cv_yr(), cv_co()>, TA.Mat<cv_yr(), cv_kk()>, cv_l(), cv_gp2(cv_bwd()))),
      cv_np(Nat.mul(cv_co(), Nat.add(1n, cv_kk())), 0n), 0.0, 0.0))

# ---------------------------------------------------------------- MaxPool2d: no parameters, only dX
# 1 image of 4x4, 2 channels, 2x2 window, stride 2

def mp_c() -> Nat: 2n
def mp_h() -> Nat: 4n
def mp_w() -> Nat: 4n
def mp_k() -> Nat: 2n
def mp_xr() -> Nat: Nat.mul(mp_h(), mp_w())
def mp_yr() -> Nat: T.mp_ohw(mp_h(), mp_w(), mp_k(), 2n)

def mp_l() -> T.Layer<Unit, TA.Mat<mp_xr(), mp_c()>, TA.Mat<mp_yr(), mp_c()>, TA.Mat<mp_xr(), mp_c()>>:
  T.MaxPool2d(1n, mp_c(), Nat.sub(mp_h(), mp_k()), Nat.sub(mp_w(), mp_k()), mp_k(), 1n)

def mp_xs() -> List<&2, F32>:
  vals(Nat.mul(mp_xr(), mp_c()), 0n)

def mp_dl() -> List<&2, F32>:
  vals(Nat.mul(mp_yr(), mp_c()), 3n)

def mp_x() -> TA.Mat<mp_xr(), mp_c()>:
  TA.Mat.from_list(mp_xr(), mp_c(), mp_xs())

def mp_dy() -> TA.Mat<mp_yr(), mp_c()>:
  TA.Mat.from_list(mp_yr(), mp_c(), mp_dl())

def mp_f(r: T.Fwd<Unit, TA.Mat<mp_yr(), mp_c()>, TA.Mat<mp_xr(), mp_c()>>) -> TA.Mat<mp_yr(), mp_c()>:
  match r:
    case T.Fwd{pp, y, ss}:
      y

def mp_y(x: TA.Mat<mp_xr(), mp_c()>) -> TA.Mat<mp_yr(), mp_c()>:
  mp_f(T.Layer.fwd(Unit, TA.Mat<mp_xr(), mp_c()>, TA.Mat<mp_yr(), mp_c()>, TA.Mat<mp_xr(), mp_c()>, mp_l(), Unit{}, x))

def mp_L(x: TA.Mat<mp_xr(), mp_c()>) -> F32:
  dota(mp_dl(), lst(mp_yr(), mp_c(), mp_y(x)), 0.0)

def mp_nxj(+j: Nat) -> F32:
  +v = cell_of(j, mp_xs())
  ((mp_L(TA.Mat.from_list(mp_xr(), mp_c(), pert(j, (v + eps() : F32), mp_xs())))
    - mp_L(TA.Mat.from_list(mp_xr(), mp_c(), pert(j, (v - eps() : F32), mp_xs()))) : F32)
    / (2.0 * eps() : F32) : F32)

def mp_nx(+k: Nat, +j: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{mp_nxj(j), mp_nx(q, Nat.add(j, 1n))}

def mp_st2(r: T.Fwd<Unit, TA.Mat<mp_yr(), mp_c()>, TA.Mat<mp_xr(), mp_c()>>) -> TA.Mat<mp_xr(), mp_c()>:
  match r:
    case T.Fwd{pp, y, ss}:
      ss

def mp_bwd() -> T.Bwd<Unit, TA.Mat<mp_xr(), mp_c()>>:
  T.Layer.bwd(Unit, TA.Mat<mp_xr(), mp_c()>, TA.Mat<mp_yr(), mp_c()>, TA.Mat<mp_xr(), mp_c()>, mp_l(), Unit{},
    mp_st2(T.Layer.fwd(Unit, TA.Mat<mp_xr(), mp_c()>, TA.Mat<mp_yr(), mp_c()>, TA.Mat<mp_xr(), mp_c()>, mp_l(), Unit{}, mp_x())),
    mp_dy(), Unit{})

def mp_gx2(r: T.Bwd<Unit, TA.Mat<mp_xr(), mp_c()>>) -> TA.Mat<mp_xr(), mp_c()>:
  match r:
    case T.Bwd{p, dx, g}:
      dx

def mp_check(u: Unit) -> IO(Unit):
  do IO<Unit>:
    show_dx("mp", errs(lst(mp_xr(), mp_c(), mp_gx2(mp_bwd())), mp_nx(Nat.mul(mp_xr(), mp_c()), 0n), 0.0, 0.0))
    show_dp("mp", errs(Nil{}, Nil{}, 0.0, 0.0))


# ---------------------------------------------------------------- Attention: X is a triple of Mats
# 2 rows, 1 sequence of 2 positions, 1 KV head, 1 query group, head dim 2 (w = kvw = 2, scale 0.5)
#
# The triple's type is written as `AXA()` (a def returning the Type): the nested
# `T.Two<A, T.Two<B, C>>` written out in a signature's parameter position does not parse.

def at_n() -> Nat: 2n
def at_w() -> Nat: 2n
def at_kvw() -> Nat: 2n
def at_b() -> Nat: 1n
def at_t() -> Nat: 2n
def at_hd() -> Nat: 2n
def at_sc() -> F32: 0.5

def AQ() -> Type: TA.Mat<at_n(), at_w()>
def AK() -> Type: TA.Mat<at_n(), at_kvw()>
def AXV() -> Type: T.Two<AK(), AK()>
def AXA() -> Type: T.Two<AQ(), AXV()>

def at_l() -> T.Layer<Unit, AXA(), AQ(), T.AttnS>:
  T.Attention(at_n(), at_w(), at_kvw(), at_b(), at_t(), 1n, 1n, at_hd(), at_sc(), {==}, {==}, {==})

def at_nc() -> Nat:
  Nat.add(Nat.mul(at_n(), at_w()), Nat.mul(2n, Nat.mul(at_n(), at_kvw())))

def qn() -> Nat: Nat.mul(at_n(), at_w())
def kn() -> Nat: Nat.mul(at_n(), at_kvw())

# the triple as three lists, each from its own index range of the one formula
def at_dl() -> List<&2, F32>: vals(qn(), 5n)
def qs() -> List<&2, F32>: vals(qn(), 0n)
def ks() -> List<&2, F32>: vals(kn(), Nat.add(qn(), 0n))
def vs() -> List<&2, F32>: vals(kn(), Nat.add(qn(), kn()))

def pert_if(+ok: Bool, +i: Nat, +v: F32, xs: List<&2, F32>) -> List<&2, F32>:
  match ok:
    case True{}: pert(i, v, xs)
    case False{}: xs

# the triple with flat cell j (q, then k, then v) set to v
def at_of(+j: Nat, +v: F32) -> AXA():
  T.Two{TA.Mat.from_list(at_n(), at_w(), pert_if(Nat.is_lt(j, qn()), j, v, qs())),
    T.Two{TA.Mat.from_list(at_n(), at_kvw(), pert_if(Bool.and(Nat.is_le(qn(), j), Nat.is_lt(j, Nat.add(qn(), kn()))), Nat.sub(j, qn()), v, ks())),
      TA.Mat.from_list(at_n(), at_kvw(), pert_if(Nat.is_le(Nat.add(qn(), kn()), j), Nat.sub(j, Nat.add(qn(), kn())), v, vs()))}}

def at_st(r: T.Fwd<Unit, AQ(), T.AttnS>) -> T.AttnS:
  match r:
    case T.Fwd{pp, y, ss}:
      ss

def at_y(r: T.Fwd<Unit, AQ(), T.AttnS>) -> AQ():
  match r:
    case T.Fwd{pp, y, ss}:
      y

def at_f(x: AXA()) -> AQ():
  at_y(T.Layer.fwd(Unit, AXA(), AQ(), T.AttnS, at_l(), Unit{}, x))

def at_L(+j: Nat, +v: F32) -> F32:
  dota(at_dl(), lst(at_n(), at_w(), at_f(at_of(j, v))), 0.0)

def pick_kv(+isk: Bool, +ik: Nat, +iv: Nat) -> F32:
  match isk:
    case True{}: cell_of(ik, ks())
    case False{}: cell_of(iv, vs())

def pick_cell(+isq: Bool, +ik: Nat, +iv: Nat, +j: Nat) -> F32:
  match isq:
    case True{}: cell_of(j, qs())
    case False{}:
      pick_kv(Nat.is_lt(ik, kn()), ik, iv)

def at_cell(+j: Nat) -> F32:
  pick_cell(Nat.is_lt(j, qn()), Nat.sub(j, qn()), Nat.sub(j, Nat.add(qn(), kn())), j)

def at_nxj(+j: Nat) -> F32:
  +v = at_cell(j)
  ((at_L(j, (v + eps() : F32)) - at_L(j, (v - eps() : F32)) : F32) / (2.0 * eps() : F32) : F32)

def at_bwd() -> T.Bwd<Unit, AXA()>:
  T.Layer.bwd(Unit, AXA(), AQ(), T.AttnS, at_l(), Unit{},
    at_st(T.Layer.fwd(Unit, AXA(), AQ(), T.AttnS, at_l(), Unit{}, at_of(0n, at_cell(0n)))),
    TA.Mat.from_list(at_n(), at_w(), at_dl()), Unit{})

def flat3(x: AXA()) -> List<&2, F32>:
  match x:
    case T.Two{TA.Mat{a}, T.Two{TA.Mat{b}, TA.Mat{c}}}:
      List.append(&2, F32, lst(at_n(), at_w(), TA.Mat{a}),
        List.append(&2, F32, lst(at_n(), at_kvw(), TA.Mat{b}), lst(at_n(), at_kvw(), TA.Mat{c})))

def at_gx3(r: T.Bwd<Unit, AXA()>) -> List<&2, F32>:
  match r:
    case T.Bwd{p, dx, g}:
      flat3(dx)

def at_nx(+k: Nat, +j: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{at_nxj(j), at_nx(q, Nat.add(j, 1n))}

def at_check(u: Unit) -> IO(Unit):
  do IO<Unit>:
    show_dx("at", errs(at_gx3(at_bwd()), at_nx(at_nc(), 0n), 0.0, 0.0))
    show_dp("at", errs(Nil{}, Nil{}, 0.0, 0.0))

def main() -> IO(Unit):
  do IO<Unit>:
    lin_check(Unit{})
    ln_check(Unit{})
    gn_check(Unit{})
    cv_check(Unit{})
    mp_check(Unit{})
    at_check(Unit{})
