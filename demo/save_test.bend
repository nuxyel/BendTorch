# Writes a two-tensor model as safetensors and prints where, so reference/save_check.py can load it
# with the Python reader and compare every number.
#
#   .scratch/save_test <path>
#
# w is 3x2, b is 1x3, both from ((i*7) mod 11 - 5)/4 at their own index (w from 0, b from 7), which
# the twin reproduces.
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import ../torch/main.bend as T
import ../torch/save.bend as S

def vals(+k: Nat, +i: Nat) -> List<&2, F32>:
  match k:
    case 0n:
      Nil{}
    case 1n+q:
      Con{(((F32.from_nat(Nat.mod(Nat.mul(i, 7n), 11n)) - 5.0 : F32) / 4.0 : F32)), vals(q, Nat.add(i, 1n))}

def lst(+r: Nat, +c: Nat, m: TA.Mat<r, c>) -> List<&2, F32>:
  T.ml_list(r, c, TA.Mat.to_list(r, c, m))

def run(+path: String) -> IO(Unit):
  do IO<Unit>:
    w : TA.Mat<3n, 2n> <- IO.pure(TA.Mat<3n, 2n>, TA.Mat.from_list(3n, 2n, vals(6n, 0n)))
    b : TA.Mat<1n, 3n> <- IO.pure(TA.Mat<1n, 3n>, TA.Mat.from_list(1n, 3n, vals(3n, 7n)))
    S.save(path, [S.TE{"w", "[3,2]", 6n, lst(3n, 2n, w)}, S.TE{"b", "[1,3]", 3n, lst(1n, 3n, b)}])
    IO.print("written " ++ path)

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{prog, Con{path, Nil{}}}:
      run(path)
    case _:
      IO.print("usage: save_test <path>")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
