# One square matmul (A x B^T) at a runtime size and split depth, timed with IO.now.
#
#   .scratch/bench_matmul <n> <par>
#
# The operands are filled before the timer; the result is materialised after it.
# reference/bench_matmul.py runs this over sizes, par values and thread counts and compares PyTorch.
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA

def show_ml(+n: Nat, +par: Nat, +ms: Nat, ml: TA.ML<n, n>) -> IO(Unit):
  match ml:
    case TA.ML{mat, l}:
      IO.print("matmul n=" ++ Nat.show(n) ++ " par=" ++ Nat.show(par) ++ " ms=" ++ Nat.show(ms) ++ " cells=" ++ Nat.show(List.length(&2, F32, l)))

def show(+n: Nat, +par: Nat, +ms: Nat, r: TA.MMulNT<n, n, n>) -> IO(Unit):
  match r:
    case TA.MMulNT{a2, b2, c}:
      show_ml(n, par, ms, TA.Mat.to_list(n, n, c))

def bench(+n: Nat, +par: Nat) -> IO(Unit):
  do IO<Unit>:
    a : TA.Mat<n, n> <- IO.pure(TA.Mat<n, n>, TA.Mat.fill(n, n, 1.0))
    b : TA.Mat<n, n> <- IO.pure(TA.Mat<n, n>, TA.Mat.fill(n, n, 1.0))
    t0 : Nat <- IO.now()
    r : TA.MMulNT<n, n, n> <- IO.pure(TA.MMulNT<n, n, n>, TA.Mat.matmul_nt(n, n, n, par, a, b))
    t1 : Nat <- IO.now()
    show(n, par, Nat.sub(t1, t0), r)

def parse(ns: Maybe<&2, Nat>, ps: Maybe<&2, Nat>) -> IO(Unit):
  match ns ps:
    case Some{nn} Some{pp}:
      bench(nn, pp)
    case _ _:
      IO.print("usage: bench_matmul <n> <par>")

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{prog, Con{n, Con{par, Nil{}}}}:
      parse(Nat.read(n), Nat.read(par))
    case _:
      IO.print("usage: bench_matmul <n> <par>")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
