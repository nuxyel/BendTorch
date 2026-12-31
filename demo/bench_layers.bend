# Fixed-shape forward timings for the norm layers and the two attention paths.
#
#   .scratch/bench_layers <ln|rms|gn|attn|full>
#
# Shapes: 512 rows x 576 channels for the norms; one batch of 8 sequences of
# 64 positions, 4 KV heads and 4 query groups of 64 numbers for attention.
import Base
import bend-ml-tensor-array@0.1.20.0/main.bend as TA
import ../torch/main.bend as T

def ROWS() -> Nat: 4096n
def CH() -> Nat: 1024n

def LN() -> T.Layer<T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>>:
  T.LayerNorm(ROWS(), CH(), 0.00001)

def RMS() -> T.Layer<TA.Mat<1n, CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>>:
  T.RMSNorm(ROWS(), CH(), 0.00001)

def GN() -> T.Layer<T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>>:
  T.GroupNorm(8n, 512n, 8n, 128n, 0.00001)

def B() -> Nat: 8n
def TT() -> Nat: 64n
def KV() -> Nat: 4n
def G() -> Nat: 4n
def HD() -> Nat: 64n
def N() -> Nat: Nat.mul(B(), TT())
def W() -> Nat: Nat.mul(Nat.mul(KV(), G()), HD())
def KVW() -> Nat: Nat.mul(KV(), HD())

def QK() -> Type: TA.Mat<N(), W()>
def KVX() -> Type: TA.Mat<N(), KVW()>
def AX() -> Type: T.Two<QK(), T.Two<KVX(), KVX()>>

def L(+causal: Bool) -> T.Layer<Unit, AX(), QK(), T.AttnS>:
  match causal:
    case True{}: T.Attention(N(), W(), KVW(), B(), TT(), KV(), G(), HD(), 0.125, {==}, {==}, {==})
    case False{}: T.FullAttention(N(), W(), KVW(), B(), TT(), KV(), G(), HD(), 0.125, {==}, {==}, {==})

def show_ml(+name: String, +ms: Nat, ml: TA.ML<ROWS(), CH()>) -> IO(Unit):
  match ml:
    case TA.ML{mat, l}:
      IO.print(name ++ " ms=" ++ Nat.show(ms) ++ " cells=" ++ Nat.show(List.length(&2, F32, l)))

def show_attn_ml(+name: String, +ms: Nat, ml: TA.ML<N(), W()>) -> IO(Unit):
  match ml:
    case TA.ML{mat, l}:
      IO.print(name ++ " ms=" ++ Nat.show(ms) ++ " cells=" ++ Nat.show(List.length(&2, F32, l)))

def show_attn(+name: String, +ms: Nat, f: T.Fwd<Unit, QK(), T.AttnS>) -> IO(Unit):
  match f:
    case T.Fwd{pp, y, ss}:
      show_attn_ml(name, ms, TA.Mat.to_list(N(), W(), y))

def show_norm_fwd(+name: String, +ms: Nat, f: T.Fwd<TA.Mat<1n, CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>>) -> IO(Unit):
  match f:
    case T.Fwd{pp, y, ss}:
      show_ml(name, ms, TA.Mat.to_list(ROWS(), CH(), y))

def show_gn_fwd(+name: String, +ms: Nat, f: T.Fwd<T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>>) -> IO(Unit):
  match f:
    case T.Fwd{pp, y, ss}:
      show_ml(name, ms, TA.Mat.to_list(ROWS(), CH(), y))

def bench_ln() -> IO(Unit):
  do IO<Unit>:
    x : TA.Mat<ROWS(), CH()> <- IO.pure(TA.Mat<ROWS(), CH()>, TA.Mat.fill(ROWS(), CH(), 1.0))
    z : T.LN<CH()> <- IO.pure(T.LN<CH()>, T.Layer.zeros(T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, LN()))
    t0 : Nat <- IO.now()
    f : T.Fwd<T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>> <- IO.pure(T.Fwd<T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>>,
      T.Layer.fwd(T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, LN(), z, x))
    t1 : Nat <- IO.now()
    show_gn_fwd("ln", Nat.sub(t1, t0), f)

def bench_rms() -> IO(Unit):
  do IO<Unit>:
    x : TA.Mat<ROWS(), CH()> <- IO.pure(TA.Mat<ROWS(), CH()>, TA.Mat.fill(ROWS(), CH(), 1.0))
    z : TA.Mat<1n, CH()> <- IO.pure(TA.Mat<1n, CH()>, T.Layer.zeros(TA.Mat<1n, CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, RMS()))
    t0 : Nat <- IO.now()
    f : T.Fwd<TA.Mat<1n, CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>> <- IO.pure(T.Fwd<TA.Mat<1n, CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>>,
      T.Layer.fwd(TA.Mat<1n, CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, RMS(), z, x))
    t1 : Nat <- IO.now()
    show_norm_fwd("rms", Nat.sub(t1, t0), f)

def bench_gn() -> IO(Unit):
  do IO<Unit>:
    x : TA.Mat<ROWS(), CH()> <- IO.pure(TA.Mat<ROWS(), CH()>, TA.Mat.fill(ROWS(), CH(), 1.0))
    z : T.LN<CH()> <- IO.pure(T.LN<CH()>, T.Layer.zeros(T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, GN()))
    t0 : Nat <- IO.now()
    f : T.Fwd<T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>> <- IO.pure(T.Fwd<T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>>,
      T.Layer.fwd(T.LN<CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, TA.Mat<ROWS(), CH()>, GN(), z, x))
    t1 : Nat <- IO.now()
    show_gn_fwd("gn", Nat.sub(t1, t0), f)

def bench_attn(+name: String, +causal: Bool) -> IO(Unit):
  do IO<Unit>:
    q : QK() <- IO.pure(QK(), TA.Mat.fill(N(), W(), 1.0))
    k : KVX() <- IO.pure(KVX(), TA.Mat.fill(N(), KVW(), 1.0))
    v : KVX() <- IO.pure(KVX(), TA.Mat.fill(N(), KVW(), 1.0))
    x : AX() <- IO.pure(AX(), T.Two{q, T.Two{k, v}})
    t0 : Nat <- IO.now()
    f : T.Fwd<Unit, QK(), T.AttnS> <- IO.pure(T.Fwd<Unit, QK(), T.AttnS>,
      T.Layer.fwd(Unit, AX(), QK(), T.AttnS, L(causal), Unit{}, x))
    t1 : Nat <- IO.now()
    show_attn(name, Nat.sub(t1, t0), f)

def route(+is_ln: Bool, +is_rms: Bool, +is_gn: Bool, +is_attn: Bool, +is_full: Bool) -> IO(Unit):
  match is_ln:
    case True{}: bench_ln()
    case False{}:
      match is_rms:
        case True{}: bench_rms()
        case False{}:
          match is_gn:
            case True{}: bench_gn()
            case False{}:
              match is_attn:
                case True{}: bench_attn("attn", True{})
                case False{}:
                  match is_full:
                    case True{}: bench_attn("full", False{})
                    case False{}: IO.print("usage: bench_layers <ln|rms|gn|attn|full>")

def dispatch(+s: String) -> IO(Unit):
  route(String.eq(s, "ln"), String.eq(s, "rms"), String.eq(s, "gn"),
    String.eq(s, "attn"), String.eq(s, "full"))

def use_args(args: List<String>) -> IO(Unit):
  match args:
    case Con{prog, Con{s, Nil{}}}: dispatch(s)
    case _: IO.print("usage: bench_layers <ln|rms|gn|attn|full>")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    use_args(args)
