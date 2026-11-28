# The same layers run on either lane (make changes only the L import for the device).
# Flat parameters are W then optional b. Backward accumulates into nonzero parameters' gradients;
# the dump hands them back for a real SGD step. reference/convtranspose1d_check.py checks every word.
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import ../torch/main.bend as T
import ../torch/main.bend as L

def vals(left: Nat, +i: Nat, +den: F32) -> List<&2, F32>:
  match left:
    case 0n: Nil{}
    case 1n+n: Con{((F32.from_nat(Nat.mod(Nat.mul(i, 7n), 31n)) - 15.0 : F32) / den : F32), vals(n, Nat.add(i, 1n), den)}

def loaded(-P: Type, z: T.PA<P>) -> P:
  match z:
    case T.PA{p, a, off}: p

def array_of(-n: Nat, m: TA.Mat<1n, n>) -> Array<F32>:
  match m:
    case TA.Mat{a}: a

def values(+n: Nat, i: Nat, den: F32) -> Array<F32>:
  array_of(n, TA.Mat.from_list(1n, n, vals(n, i, den)))

def show(-P: Type, +tag: String, z: T.PL<P>) -> IO(P):
  match z:
    case T.PL{p, xs}:
      do IO<P>:
        IO.print(tag ++ T.words(xs))
        IO.pure(P, p)

def stepped(-P: Type, dump: P -> T.PL<P>, +tag: String, z: T.Step<P>) -> IO(Unit):
  match z:
    case T.Step{p, zero, st}:
      do IO<Unit>:
        p : P <- show(P, tag ++ ".step", dump(p))
        IO.pure(Unit, Unit{})

def back(~m: Nat, ~ci: Nat, ~rows: Nat, ~co: Nat, ~P: Type, ~S: Type,
  ~l: T.Layer<P, TA.Mat<m, ci>, TA.Mat<rows, co>, S>, +tag: String, z: T.Bwd<P, TA.Mat<m, ci>>) -> IO(Unit):
  match z:
    case T.Bwd{p, dx, g}:
      do IO<Unit>:
        T.Mat.print(m, ci, tag ++ ".dx", dx)
        grad : P <- show(P, tag ++ ".grad", T.Layer.dump(P, TA.Mat<m, ci>, TA.Mat<rows, co>, S, l, g))
        stepped(P, w => T.Layer.dump(P, TA.Mat<m, ci>, TA.Mat<rows, co>, S, l, w), tag,
          T.Layer.step(P, TA.Mat<m, ci>, TA.Mat<rows, co>, S, l, T.SGD{0.125}, p, grad, T.NoMom{}))

def forward(~m: Nat, ~ci: Nat, ~rows: Nat, ~co: Nat, ~P: Type, ~S: Type,
  ~l: T.Layer<P, TA.Mat<m, ci>, TA.Mat<rows, co>, S>, +tag: String, den: F32, g: P, z: T.Fwd<P, TA.Mat<rows, co>, S>) -> IO(Unit):
  match z:
    case T.Fwd{p, y, saved}:
      do IO<Unit>:
        T.Mat.print(rows, co, tag ++ ".y", y)
        back(~m, ~ci, ~rows, ~co, ~P, ~S, ~l, tag, T.Layer.bwd(P, TA.Mat<m, ci>, TA.Mat<rows, co>, S, l, p, saved,
          TA.Mat.from_list(rows, co, vals(Nat.mul(rows, co), 9n, den)), g))

def one(~m: Nat, ~ci: Nat, ~rows: Nat, ~co: Nat, ~P: Type, ~S: Type,
  ~l: T.Layer<P, TA.Mat<m, ci>, TA.Mat<rows, co>, S>, +tag: String, +den: F32) -> IO(Unit):
  +n = U32.to_nat(T.Layer.count(P, TA.Mat<m, ci>, TA.Mat<rows, co>, S, l))
  p = loaded(P, T.Layer.load(P, TA.Mat<m, ci>, TA.Mat<rows, co>, S, l,
    T.Layer.zeros(P, TA.Mat<m, ci>, TA.Mat<rows, co>, S, l), values(n, 5n, den), 0))
  g = loaded(P, T.Layer.load(P, TA.Mat<m, ci>, TA.Mat<rows, co>, S, l,
    T.Layer.zeros(P, TA.Mat<m, ci>, TA.Mat<rows, co>, S, l), values(n, 17n, den), 0))
  forward(~m, ~ci, ~rows, ~co, ~P, ~S, ~l, tag, den, g, T.Layer.fwd(P, TA.Mat<m, ci>, TA.Mat<rows, co>, S, l, p,
    TA.Mat.from_list(m, ci, vals(Nat.mul(m, ci), 0n, den))))

def run() -> IO(Unit):
  do IO<Unit>:
    one(~8n, ~2n, ~12n, ~3n, ~T.Two<TA.Mat<2n, 9n>, TA.Mat<1n, 3n>>, ~T.Two<TA.Mat<8n, 2n>, Unit>,
      ~L.ConvTranspose1d(2n, 0n, 2n, 3n, 2n, 3n, 0n, 0n, 0n, 0n, {==}), "overlap", 8.0)
    one(~6n, ~4n, ~10n, ~6n, ~TA.Mat<4n, 12n>, ~TA.Mat<6n, 4n>,
      ~L.ConvTranspose1dNB(2n, 1n, 2n, 3n, 3n, 2n, 2n, 1n, 0n, 1n, {==}), "grouped", 8.0)
    one(~4n, ~3n, ~8n, ~3n, ~T.Two<TA.Mat<3n, 3n>, TA.Mat<1n, 3n>>, ~T.Two<TA.Mat<4n, 3n>, Unit>,
      ~L.ConvTranspose1d(1n, 2n, 1n, 1n, 2n, 3n, 1n, 1n, 0n, 1n, {==}), "depthwise", 8.0)
    one(~3n, ~2n, ~9n, ~1n, ~TA.Mat<2n, 3n>, ~TA.Mat<3n, 2n>,
      ~L.ConvTranspose1dNB(1n, 0n, 2n, 1n, 2n, 2n, 1n, 0n, 2n, 2n, {==}), "dilated", 8.0)
    one(~1n, ~1n, ~1n, ~2n, ~T.Two<TA.Mat<1n, 6n>, TA.Mat<1n, 2n>>, ~T.Two<TA.Mat<1n, 1n>, Unit>,
      ~L.ConvTranspose1d(1n, 0n, 1n, 2n, 2n, 0n, 1n, 0n, 0n, 0n, {==}), "single", 8.0)

    # Most tenths round in F32. The untouched time cells in each group get only its bias.
    one(~6n, ~2n, ~24n, ~4n, ~T.Two<TA.Mat<2n, 4n>, TA.Mat<1n, 4n>>, ~T.Two<TA.Mat<6n, 2n>, Unit>,
      ~L.ConvTranspose1d(2n, 1n, 1n, 2n, 1n, 2n, 1n, 3n, 1n, 3n, {==}), "holes", 10.0)
    one(~4n, ~3n, ~4n, ~2n, ~TA.Mat<3n, 2n>, ~TA.Mat<4n, 3n>,
      ~L.ConvTranspose1dNB(1n, 0n, 3n, 2n, 0n, 3n, 0n, 0n, 0n, 0n, {==}), "point", 10.0)

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{prog, Nil{}}: run()
    case _: IO.die(Unit, 2, "usage: convtranspose1d_probe")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
