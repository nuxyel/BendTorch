# Compare the CPU counter paths with the original division-based walks.
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import ../torch/main.bend as T

def vals(+left: Nat, +i: Nat) -> List<&2, F32>:
  match left:
    case 0n:
      Nil{}
    case 1n+q:
      Con{((F32.from_nat(Nat.mod(Nat.mul(i, 7n), 13n)) - 6.0 : F32) / 7.0 : F32),
        vals(q, Nat.add(i, 1n))}

def cells(+r: Nat, +c: Nat, m: TA.Mat<r, c>) -> List<&2, F32>:
  T.ml_list(r, c, TA.Mat.to_list(r, c, m))

def array(-r: Nat, -c: Nat, m: TA.Mat<r, c>) -> Array<F32>:
  match m:
    case TA.Mat{d}:
      d

def same(xs: List<&2, F32>, ys: List<&2, F32>) -> Bool:
  match xs ys:
    case Nil{} Nil{}:
      True{}
    case Con{+x, xt} Con{+y, yt}:
      Bool.and(U32.is_eq(T.bits(x), T.bits(y)), same(xt, yt))
    case _ _:
      False{}

# 2 images, 4x5, 2 channels, a 3x3 kernel, padding 1 and stride 2.
def image() -> TA.Mat<40n, 2n>:
  TA.Mat.from_list(40n, 2n, vals(80n, 0n))

def patches() -> TA.Mat<12n, 18n>:
  TA.Mat.from_list(12n, 18n, vals(216n, 3n))

def col2_ref(d: Array<F32>) -> TA.Mat<40n, 2n>:
  TA.Mat{T.c2_go(216n, 0n, 2n, 4n, 5n, 2n, 3n, 1n, 2n, 2n, 3n, 18n, 6n, 216n,
    Array.get(F32, d, 0), T.zeros_a(80n))}

# 2 sequences, length 7, 2 groups of 2 channels, kernel 3, padding 2, stride 2, dilation 2.
def sequence() -> TA.Mat<14n, 4n>:
  TA.Mat.from_list(14n, 4n, vals(56n, 5n))

def windows() -> TA.Mat<16n, 6n>:
  TA.Mat.from_list(16n, 6n, vals(96n, 9n))

def col1_ref(d: Array<F32>) -> TA.Mat<14n, 4n>:
  TA.Mat{T.c1_c2_go(96n, 0n, 2n, 7n, 2n, 2n, 3n, 2n, 2n, 2n, 4n, 8n, 6n, 96n,
    Array.get(F32, d, 0), T.zeros_a(56n))}

# Overlapping 3x3 windows, stride 2, in 2 images of 5x6 with 2 channels.
def pool_input() -> TA.Mat<60n, 2n>:
  TA.Mat.from_list(60n, 2n, vals(120n, 6n))

def pool_window(+i: Nat, d: Array<F32>) -> T.MPM:
  T.mp_win(9n, T.mp_row(2n, 4n, 2n, 2n, i), T.mp_col(2n, 4n, 2n, 2n, i),
    6n, 3n, T.mp_base(2n, 5n, 6n, 4n, i), 2n, 0n, 0n, True{}, 0.0, 0n,
    Array.get(F32, d, U32.from_nat(T.mp_first(2n, 5n, 6n, 4n, 2n, 3n, 2n, i))))

def pool_ref(left: Nat, +i: Nat, m: T.MPM) -> List<&2, F32>:
  match left m:
    case 0n T.MPM{d, +v, ix}:
      [v]
    case 1n+q T.MPM{d, +v, ix}:
      Con{v, pool_ref(q, Nat.add(i, 1n), pool_window(i, d))}

def pool_y(r: T.Fwd<Unit, TA.Mat<8n, 2n>, TA.Mat<60n, 2n>>) -> List<&2, F32>:
  match r:
    case T.Fwd{p, y, s}:
      cells(8n, 2n, y)

def pool() -> List<&2, F32>:
  pool_y(T.Layer.fwd(Unit, TA.Mat<60n, 2n>, TA.Mat<8n, 2n>, TA.Mat<60n, 2n>,
    T.MaxPool2d(2n, 2n, 2n, 3n, 3n, 1n), Unit{}, pool_input()))

def check(+label: String, equal: Bool) -> IO(Unit):
  match equal:
    case True{}:
      IO.print(label ++ ": same bits")
    case False{}:
      IO.die(Unit, 1, label ++ ": different bits")

def main() -> IO(Unit):
  do IO<Unit>:
    check("im2col", same(cells(12n, 18n, T.im2col(2n, 4n, 5n, 2n, 3n, 1n, 2n, image())),
      T.im2col_n(2n, 4n, 5n, 2n, 3n, 1n, 2n, array(40n, 2n, image()))))
    check("col2im", same(cells(40n, 2n, T.col2im(2n, 4n, 5n, 2n, 3n, 1n, 2n, patches())),
      cells(40n, 2n, col2_ref(array(12n, 18n, patches())))))
    check("im2col1d", same(cells(16n, 6n, T.im2col1d(2n, 7n, 2n, 2n, 2n, 2n, 2n, 1n, sequence())),
      T.im2col1d_n(2n, 7n, 2n, 2n, 2n, 2n, 2n, 1n, array(14n, 4n, sequence()))))
    check("col2im1d", same(cells(14n, 4n, T.col2im1d(2n, 7n, 2n, 2n, 2n, 2n, 2n, 1n, windows())),
      cells(14n, 4n, col1_ref(array(16n, 6n, windows())))))
    check("MaxPool2d", same(pool(),
      pool_ref(15n, 1n, pool_window(0n, array(60n, 2n, pool_input())))))
