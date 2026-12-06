# One Conv2d forward, timed with IO.now. Fixed shape: 8 images of 32x32,
# 32 channels, 64 outputs, 3x3, padding 1, stride 1; only par varies.
#
#   .scratch/bench_conv2d <par>
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import ../torch/main.bend as T

def N() -> Nat: 4n
def C() -> Nat: 8n
def CO() -> Nat: 16n
def K() -> Nat: 3n
def HS() -> Nat: 32n
def WS() -> Nat: 32n
def PAD() -> Nat: 1n

def XR() -> Nat: Nat.mul(N(), T.chw(K(), HS(), WS(), PAD()))
def YR() -> Nat: Nat.mul(N(), T.cohw(K(), HS(), WS(), PAD(), 2n))
def P() -> Type: T.Lin<T.ckk(C(), K()), CO()>
def X() -> Type: TA.Mat<XR(), C()>
def Y() -> Type: TA.Mat<YR(), CO()>
def S() -> Type: TA.Mat<YR(), T.ckk(C(), K())>

def L(+par: Nat) -> T.Layer<P(), X(), Y(), S()>:
  T.Conv2d(N(), C(), CO(), K(), HS(), WS(), PAD(), 2n, par, {==}, {==})

def show_ml(+par: Nat, +ms: Nat, ml: TA.ML<YR(), CO()>) -> IO(Unit):
  match ml:
    case TA.ML{mat, l}:
      IO.print("conv2d par=" ++ Nat.show(par) ++ " ms=" ++ Nat.show(ms) ++ " cells=" ++ Nat.show(List.length(&2, F32, l)))

def show(+par: Nat, +ms: Nat, f: T.Fwd<P(), Y(), S()>) -> IO(Unit):
  match f:
    case T.Fwd{pp, y, ss}:
      show_ml(par, ms, TA.Mat.to_list(YR(), CO(), y))

def bench(+par: Nat) -> IO(Unit):
  do IO<Unit>:
    x : X() <- IO.pure(X(), TA.Mat.fill(XR(), C(), 1.0))
    z : P() <- IO.pure(P(), T.Layer.zeros(P(), X(), Y(), S(), L(par)))
    t0 : Nat <- IO.now()
    f : T.Fwd<P(), Y(), S()> <- IO.pure(T.Fwd<P(), Y(), S()>, T.Layer.fwd(P(), X(), Y(), S(), L(par), z, x))
    t1 : Nat <- IO.now()
    show(par, Nat.sub(t1, t0), f)

def read_par(ps: Maybe<&2, Nat>) -> IO(Unit):
  match ps:
    case Some{p}: bench(p)
    case None{}: IO.print("usage: bench_conv2d <par>")

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{prog, Con{par, Nil{}}}: read_par(Nat.read(par))
    case _: IO.print("usage: bench_conv2d <par>")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
