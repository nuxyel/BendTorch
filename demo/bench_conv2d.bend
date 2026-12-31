# A fixed Conv2d forward, repeated, timed with IO.now. The shape is 4 images
# of 33x33, 16 channels, 32 outputs, 3x3 kernel, padding 1, stride 2 (passed as
# s1 = 1, since Conv2d's s1 is stride - 1, and hs = h + 2p - k = 32); only par
# varies.
#
#   .scratch/bench_conv2d <par>
#
# The timer is millisecond-resolution, so the forward runs ITERS times and the
# total is printed; reference/bench_conv2d.py does the same on the PyTorch side,
# materializing its input and weight tensors per call as the loop here does.
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import ../torch/main.bend as T

def N() -> Nat: 4n
def C() -> Nat: 16n
def CO() -> Nat: 32n
def K() -> Nat: 3n
def HS() -> Nat: 32n
def WS() -> Nat: 32n
def PAD() -> Nat: 1n
def ITERS() -> Nat: 8n

def XR() -> Nat: Nat.mul(N(), T.chw(K(), HS(), WS(), PAD()))
def YR() -> Nat: Nat.mul(N(), T.cohw(K(), HS(), WS(), PAD(), 1n))
def P() -> Type: T.Lin<T.ckk(C(), K()), CO()>
def X() -> Type: TA.Mat<XR(), C()>
def Y() -> Type: TA.Mat<YR(), CO()>
def S() -> Type: TA.Mat<YR(), T.ckk(C(), K())>

def L(+par: Nat) -> T.Layer<P(), X(), Y(), S()>:
  T.Conv2d(N(), C(), CO(), K(), HS(), WS(), PAD(), 1n, par, {==}, {==})

def show_ml(+par: Nat, +ms: Nat, ml: TA.ML<YR(), CO()>) -> IO(Unit):
  match ml:
    case TA.ML{mat, l}:
      IO.print("conv2d par=" ++ Nat.show(par) ++ " iters=" ++ Nat.show(ITERS())
        ++ " ms=" ++ Nat.show(ms) ++ " cells=" ++ Nat.show(List.length(&2, F32, l)))

def show(+par: Nat, +ms: Nat, f: T.Fwd<P(), Y(), S()>) -> IO(Unit):
  match f:
    case T.Fwd{pp, y, ss}:
      show_ml(par, ms, TA.Mat.to_list(YR(), CO(), y))

# k more forwards, each on a freshly materialized input and a fresh zero
# parameter set (the PyTorch side builds its tensors per call too)
def loop(+par: Nat, +k: Nat, f: T.Fwd<P(), Y(), S()>) -> IO(T.Fwd<P(), Y(), S()>):
  match k:
    case 0n: IO.pure(T.Fwd<P(), Y(), S()>, f)
    case 1n+q:
      do IO<T.Fwd<P(), Y(), S()>>:
        x : X() <- IO.pure(X(), TA.Mat.fill(XR(), C(), 1.0))
        z : P() <- IO.pure(P(), T.Layer.zeros(P(), X(), Y(), S(), L(par)))
        g : T.Fwd<P(), Y(), S()> <- IO.pure(T.Fwd<P(), Y(), S()>,
          T.Layer.fwd(P(), X(), Y(), S(), L(par), z, x))
        loop(par, q, g)

def bench(+par: Nat) -> IO(Unit):
  do IO<Unit>:
    x : X() <- IO.pure(X(), TA.Mat.fill(XR(), C(), 1.0))
    z : P() <- IO.pure(P(), T.Layer.zeros(P(), X(), Y(), S(), L(par)))
    f0 : T.Fwd<P(), Y(), S()> <- IO.pure(T.Fwd<P(), Y(), S()>,
      T.Layer.fwd(P(), X(), Y(), S(), L(par), z, x))
    t0 : Nat <- IO.now()
    f : T.Fwd<P(), Y(), S()> <- loop(par, ITERS(), f0)
    t1 : Nat <- IO.now()
    show(par, Nat.sub(t1, t0), f)

def read_par(ps: Maybe<&2, Nat>) -> IO(Unit):
  match ps:
    case Some{par}: bench(par)
    case None{}: IO.print("usage: bench_conv2d <par>")

def use_par(p: String) -> IO(Unit):
  read_par(Nat.read(p))

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{prog, Con{p, Nil{}}}: use_par(p)
    case _: IO.print("usage: bench_conv2d <par>")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
