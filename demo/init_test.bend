# The initializer is separate from zeros: a norm gain starts at one, while the
# gradient and Adam moments still start at zero. Checks Layer.init on every
# layer, the five combinators' composition (Seq, Seq.at, Fork, Both, Tie and
# Residual), WithInit, and Train.init.
import Base
import ../torch/main.bend as T
import bend-ml-tensor-array@0.1.20.0/main.bend as TA

def M() -> Type:
  TA.Mat<2n, 3n>

def L() -> T.Layer<TA.Mat<3n, 3n>, M, M, M>:
  T.LinearNB(2n, 3n, 3n, 0n)

def R() -> T.Layer<TA.Mat<1n, 3n>, M, M, M>:
  T.RMSNorm(2n, 3n, 0.00001)

def SP() -> Type:
  T.Two<TA.Mat<3n, 3n>, TA.Mat<1n, 3n>>

def SS() -> Type:
  T.Two<M, M>

def S() -> T.Layer<SP, M, M, SS>:
  T.Seq(~TA.Mat<3n, 3n>, ~TA.Mat<1n, 3n>, ~M, ~M, ~M, ~M, ~M, ~L(), ~R())

# the owned form, Seq.at, composes init the same way
def SO() -> T.Layer<SP, M, M, SS>:
  T.Seq.at(TA.Mat<3n, 3n>, TA.Mat<1n, 3n>, M, M, M, M, M, L(), R())

# Fork: one input to two layers, here a linear and a norm
def FK() -> T.Layer<T.Two<TA.Mat<3n, 3n>, TA.Mat<1n, 3n>>, M,
  T.Two<M, M>, T.Two<M, M>>:
  T.Fork(~TA.Mat<3n, 3n>, ~TA.Mat<1n, 3n>, ~M, ~M, ~M, ~M, ~M,
    ~(m => T.Mat.dup(2n, 3n, m)), ~(a => b => T.Mat.sum2(2n, 3n, a, b)),
    ~L(), ~R())

# Both: two inputs, one layer each
def BT() -> T.Layer<T.Two<TA.Mat<3n, 3n>, TA.Mat<3n, 3n>>,
  T.Two<M, M>, T.Two<M, M>, T.Two<M, M>>:
  T.Both(~TA.Mat<3n, 3n>, ~TA.Mat<3n, 3n>, ~M, ~M, ~M, ~M, ~M, ~M,
    ~L(), ~L())

# Tie: first and last share one parameter
def TE() -> T.Layer<T.Two<TA.Mat<3n, 3n>, TA.Mat<3n, 3n>>, M, M,
  T.Three<M, M, M>>:
  T.Tie(~TA.Mat<3n, 3n>, ~TA.Mat<3n, 3n>, ~M, ~M, ~M, ~M, ~M, ~M, ~M,
    ~L(), ~L(), ~L())

# Residual: y = x + f(x), here f is a norm (its gain is the only parameter)
def RS() -> T.Layer<T.Two<T.Two<Unit, TA.Mat<1n, 3n>>, Unit>, M, M,
  T.Two<T.Two<Unit, M>, Unit>>:
  T.Residual(~2n, ~3n, ~TA.Mat<1n, 3n>, ~M, ~R())

def pl_mat_bind(-Z: Type, +r: Nat, +c: Nat, r0: T.PL<TA.Mat<r, c>>,
  k: List<&2, F32> -> Z) -> Z:
  match r0:
    case T.PL{_, xs}:
      k(xs)

def dump_mat(+r: Nat, +c: Nat, p: TA.Mat<r, c>) -> List<&2, F32>:
  pl_mat_bind(List<&2, F32>, r, c, T.Mat.dump(r, c, p), x => x)

def pl_layer_bind(-Z: Type, -P: Type, -X: Type, -Y: Type, -S: Type,
  r0: T.PL<P>, k: List<&2, F32> -> Z) -> Z:
  match r0:
    case T.PL{_, xs}:
      k(xs)

def dump_layer(-P: Type, -X: Type, -Y: Type, -S: Type,
  l: T.Layer<P, X, Y, S>, p: P) -> List<&2, F32>:
  pl_layer_bind(List<&2, F32>, P, X, Y, S, T.Layer.dump(P, X, Y, S, l, p), x => x)

def maybe_f32(-Z: Type, m: Maybe<&2, F32>, k: F32 -> Z, d: Unit -> Z) -> Z:
  match m:
    case Some{v}:
      k(v)
    case None{}:
      d(Unit{})

def eq_at(+i: Nat, +xs: List<&2, F32>, +v: F32) -> Bool:
  maybe_f32(Bool, List.get(&2, F32, xs, i), x => F32.is_eq(x, v), u => False{})

def all_at(left: Nat, +i: Nat, +xs: List<&2, F32>, +v: F32) -> Bool:
  match left:
    case 0n:
      True{}
    case 1n+q:
      Bool.and(eq_at(i, xs, v), all_at(q, (i + 1n : Nat), xs, v))

def all_f32(+left: Nat, +xs: List<&2, F32>, +v: F32) -> Bool:
  all_at(left, 0n, xs, v)

def check(name: String, ok: Bool) -> IO(Unit):
  match ok:
    case True{}:
      IO.print("ok " ++ name)
    case False{}:
      IO.die(Unit, 1, "FAIL " ++ name)

def seq_checks(+name: String, t: T.Two<TA.Mat<3n, 3n>, TA.Mat<1n, 3n>>) -> IO(Unit):
  match t:
    case T.Two{a, b}:
      do IO<Unit>:
        check(String.append(name, " left init is zero"),
          all_f32(9n, dump_mat(3n, 3n, a), 0.0))
        check(String.append(name, " right init is one"),
          all_f32(3n, dump_mat(1n, 3n, b), 1.0))

def moment_checks(st: T.OptState<SP>) -> IO(Unit):
  match st:
    case T.TwoMom{m, v}:
      do IO<Unit>:
        check("Train.init first moment is zero",
          all_f32(12n, dump_layer(SP, M, M, SS, S(), m), 0.0))
        check("Train.init second moment is zero",
          all_f32(12n, dump_layer(SP, M, M, SS, S(), v), 0.0))
    case _:
      IO.die(Unit, 1, "FAIL Train.init made no Adam moments")

def pair_checks(t: T.Two<TA.Mat<3n, 3n>, TA.Mat<3n, 3n>>) -> IO(Unit):
  match t:
    case T.Two{a, b}:
      do IO<Unit>:
        check("both left init is zero", all_f32(9n, dump_mat(3n, 3n, a), 0.0))
        check("both right init is zero", all_f32(9n, dump_mat(3n, 3n, b), 0.0))

def tie_checks(t: T.Two<TA.Mat<3n, 3n>, TA.Mat<3n, 3n>>) -> IO(Unit):
  match t:
    case T.Two{a, b}:
      do IO<Unit>:
        check("tie first init is zero", all_f32(9n, dump_mat(3n, 3n, a), 0.0))
        check("tie last init is zero", all_f32(9n, dump_mat(3n, 3n, b), 0.0))

def residual_checks(inner: T.Two<Unit, TA.Mat<1n, 3n>>, u: Unit) -> IO(Unit):
  match inner:
    case T.Two{u2, g}:
      check("residual norm init is one", all_f32(3n, dump_mat(1n, 3n, g), 1.0))

def residual_init(t: T.Two<T.Two<Unit, TA.Mat<1n, 3n>>, Unit>) -> IO(Unit):
  match t:
    case T.Two{inner, u}:
      residual_checks(inner, u)

def train_checks(tr: T.Train<SP>) -> IO(Unit):
  match tr:
    case T.Train{p, g, st, oc, p1, p2, l2}:
      do IO<Unit>:
        +xs : List<&2, F32> <- IO.pure(List<&2, F32>,
          dump_layer(SP, M, M, SS, S(), p))
        check("Train.init gradient is zero",
          all_f32(12n, dump_layer(SP, M, M, SS, S(), g), 0.0))
        check("Train.init sequence left is zero",
          all_f32(9n, List.take(&2, F32, xs, 9n), 0.0))
        check("Train.init sequence right is one",
          all_f32(3n, List.drop(&2, F32, xs, 9n), 1.0))
        moment_checks(st)

def LinInit() -> TA.Mat<3n, 3n>:
  T.Layer.init(TA.Mat<3n, 3n>, M, M, M, L())

def RmsInit() -> TA.Mat<1n, 3n>:
  T.Layer.init(TA.Mat<1n, 3n>, M, M, M, R())

def RmsZeros() -> TA.Mat<1n, 3n>:
  T.Layer.zeros(TA.Mat<1n, 3n>, M, M, M, R())

def SeqInit() -> T.Two<TA.Mat<3n, 3n>, TA.Mat<1n, 3n>>:
  T.Layer.init(SP, M, M, SS, S())

def SeqAtInit() -> T.Two<TA.Mat<3n, 3n>, TA.Mat<1n, 3n>>:
  T.Layer.init(SP, M, M, SS, SO())

def ForkInit() -> T.Two<TA.Mat<3n, 3n>, TA.Mat<1n, 3n>>:
  T.Layer.init(T.Two<TA.Mat<3n, 3n>, TA.Mat<1n, 3n>>, M, T.Two<M, M>,
    T.Two<M, M>, FK())

def BothInit() -> T.Two<TA.Mat<3n, 3n>, TA.Mat<3n, 3n>>:
  T.Layer.init(T.Two<TA.Mat<3n, 3n>, TA.Mat<3n, 3n>>, T.Two<M, M>,
    T.Two<M, M>, T.Two<M, M>, BT())

def TieInit() -> T.Two<TA.Mat<3n, 3n>, TA.Mat<3n, 3n>>:
  T.Layer.init(T.Two<TA.Mat<3n, 3n>, TA.Mat<3n, 3n>>, M, M, T.Three<M, M, M>, TE())

def ResidualInit() -> T.Two<T.Two<Unit, TA.Mat<1n, 3n>>, Unit>:
  T.Layer.init(T.Two<T.Two<Unit, TA.Mat<1n, 3n>>, Unit>, M, M,
    T.Two<T.Two<Unit, M>, Unit>, RS())

def LinOne() -> TA.Mat<3n, 3n>:
  T.Layer.init(TA.Mat<3n, 3n>, M, M, M,
    T.WithInit(TA.Mat<3n, 3n>, M, M, M, L(), u => TA.Mat.fill(3n, 3n, 1.0)))

def TrainOne() -> T.Train<SP>:
  T.Train.init(~SP, ~M, ~M, ~SS, ~S(),
    T.CAdamW{0.01, 0.9, 0.999, 0.00000001, 0.01, 0.1, 0.001})

def main() -> IO(Unit):
  do IO<Unit>:
    check("linear init is zero", all_f32(9n, dump_mat(3n, 3n, LinInit()), 0.0))
    check("rms init is one", all_f32(3n, dump_mat(1n, 3n, RmsInit()), 1.0))
    check("rms zeros is still zero", all_f32(3n, dump_mat(1n, 3n, RmsZeros()), 0.0))
    seq_checks("seq", SeqInit())
    seq_checks("seq.at", SeqAtInit())
    seq_checks("fork", ForkInit())
    pair_checks(BothInit())
    tie_checks(TieInit())
    residual_init(ResidualInit())
    check("WithInit overrides", all_f32(9n, dump_mat(3n, 3n, LinOne()), 1.0))
    train_checks(TrainOne())
