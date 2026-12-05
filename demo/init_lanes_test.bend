# The same split on the other lanes: fast.bend's and gpu.bend's reimplemented
# norm layers start their gain at 1 and their bias at 0, and their zeros stays
# the identity. The device lane is not needed for parameters: init is host code.
import Base
import ../torch/main.bend as T
import ../torch/fast.bend as F
import ../torch/gpu.bend as G
import bend-ml-tensor-array@0.1.20.0/main.bend as TA

def M() -> Type:
  TA.Mat<2n, 3n>

def G3() -> Type:
  TA.Mat<1n, 3n>

def pl_bind(-Z: Type, -P: Type, r0: T.PL<P>, k: List<&2, F32> -> Z) -> Z:
  match r0:
    case T.PL{_, xs}:
      k(xs)

def dump_mat(+r: Nat, +c: Nat, p: TA.Mat<r, c>) -> List<&2, F32>:
  pl_bind(List<&2, F32>, TA.Mat<r, c>, T.Mat.dump(r, c, p), x => x)

def show_list(xs: List<&2, F32>, acc: String) -> String:
  match xs:
    case Nil{}:
      acc
    case Con{+x, t}:
      show_list(t, String.append(acc, String.append(" ", F32.show(x))))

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

def all_f32(+n: Nat, +xs: List<&2, F32>, +v: F32) -> Bool:
  all_at(n, 0n, xs, v)

def check(name: String, ok: Bool) -> IO(Unit):
  match ok:
    case True{}:
      IO.print("ok " ++ name)
    case False{}:
      IO.die(Unit, 1, "FAIL " ++ name)

def ln_checks(+name: String, g: TA.Mat<1n, 3n>, b: TA.Mat<1n, 3n>) -> IO(Unit):
  do IO<Unit>:
    check(String.append(name, " gain is one"), all_f32(3n, dump_mat(1n, 3n, g), 1.0))
    check(String.append(name, " bias is zero"), all_f32(3n, dump_mat(1n, 3n, b), 0.0))

def fast_rms() -> TA.Mat<1n, 3n>:
  T.Layer.init(TA.Mat<1n, 3n>, M, M, M, F.RMSNorm(2n, 3n, 0.00001))

def fast_rms_zero() -> TA.Mat<1n, 3n>:
  T.Layer.zeros(TA.Mat<1n, 3n>, M, M, M, F.RMSNorm(2n, 3n, 0.00001))

def fast_gn() -> T.LN<3n>:
  T.Layer.init(T.LN<3n>, M, M, M, F.GroupNorm(2n, 1n, 1n, 3n, 0.00001))

def gpu_rms() -> TA.Mat<1n, 3n>:
  T.Layer.init(TA.Mat<1n, 3n>, M, M, M, G.RMSNorm(2n, 3n, 0.00001))

def gpu_rms_zero() -> TA.Mat<1n, 3n>:
  T.Layer.zeros(TA.Mat<1n, 3n>, M, M, M, G.RMSNorm(2n, 3n, 0.00001))

def gpu_gn() -> T.LN<3n>:
  T.Layer.init(T.LN<3n>, M, M, M, G.GroupNorm(2n, 1n, 1n, 3n, 0.00001))

def ln_pair(+name: String, t: T.LN<3n>) -> IO(Unit):
  match t:
    case T.LN{g, b}:
      ln_checks(name, g, b)

def main() -> IO(Unit):
  do IO<Unit>:
    check("fast rms init is one", all_f32(3n, dump_mat(1n, 3n, fast_rms()), 1.0))
    check("fast rms zeros is zero", all_f32(3n, dump_mat(1n, 3n, fast_rms_zero()), 0.0))
    ln_pair("fast groupnorm", fast_gn())
    check("gpu rms init is one", all_f32(3n, dump_mat(1n, 3n, gpu_rms()), 1.0))
    check("gpu rms zeros is zero", all_f32(3n, dump_mat(1n, 3n, gpu_rms_zero()), 0.0))
    ln_pair("gpu groupnorm", gpu_gn())
