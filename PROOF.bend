# The proofs of LAWS.bend. Every proof is plain Bend: no @unsafe, no ?TODO, no axioms. The arithmetic lemmas come
# from bend-ml-nat-lemmas; the division lemmas behind gqa_head are llama.bend's (MIT, same author).

import Base
import ./torch/main.bend as T
import ./torch/spec.bend as Spec
import ./torch/tensor.bend as TT
import ./LAWS.bend as Laws
import bend-ml-nat-lemmas@0.1.2.0/main.bend as NL
import bend-ml-tensor-array@0.1.20.0/main.bend as TA

# =====================================================================================================
# Dot products
# =====================================================================================================

# dot(a + b, v) == dot(a, v) + dot(b, v): induction on the three vectors; at each entry (x + y)·z splits into x·z + y·z
# (distributivity) and add4 regroups the four terms
def dot_vadd(a: List<&2, Nat>, b: List<&2, Nat>, v: List<&2, Nat>) -> {Spec.dotn(Spec.vadd(a, b), v) == Nat.add(Spec.dotn(a, v), Spec.dotn(b, v)) : Nat}:
  match a b v:
    case Nil{} _ _:
      {==}
    case Con{+x, +xt} Nil{} +v:
      Equal.sym(Nat, Nat.add(Spec.dotn(Con{x, xt}, v), 0n), Spec.dotn(Con{x, xt}, v), NL.add_zero(Spec.dotn(Con{x, xt}, v)))
    case Con{x, xt} Con{y, yt} Nil{}:
      {==}
    case Con{+x, +xt} Con{+y, +yt} Con{+z, +zt}:
      +xz = Nat.mul(x, z)
      +yz = Nat.mul(y, z)
      +pa = Spec.dotn(xt, zt)
      +pb = Spec.dotn(yt, zt)
      Equal.trans(Nat, Nat.add(Nat.mul(Nat.add(x, y), z), Spec.dotn(Spec.vadd(xt, yt), zt)), Nat.add(Nat.mul(Nat.add(x, y), z), Nat.add(pa, pb)), Nat.add(Nat.add(xz, pa), Nat.add(yz, pb)),
        Equal.cong(Nat, Nat, s => Nat.add(Nat.mul(Nat.add(x, y), z), s), Spec.dotn(Spec.vadd(xt, yt), zt), Nat.add(pa, pb), dot_vadd(xt, yt, zt)),
        Equal.trans(Nat, Nat.add(Nat.mul(Nat.add(x, y), z), Nat.add(pa, pb)), Nat.add(Nat.add(xz, yz), Nat.add(pa, pb)), Nat.add(Nat.add(xz, pa), Nat.add(yz, pb)),
          Equal.cong(Nat, Nat, s => Nat.add(s, Nat.add(pa, pb)), Nat.mul(Nat.add(x, y), z), Nat.add(xz, yz), Equal.sym(Nat, Nat.add(xz, yz), Nat.mul(Nat.add(x, y), z), NL.mul_dist(x, y, z))),
          NL.add4(xz, yz, pa, pb)))

# dot(k·r, v) == k · dot(r, v): at each entry (k·x)·z == k·(x·z) (associativity), then k factors out of the sum
def dot_scale(+k: Nat, r: List<&2, Nat>, v: List<&2, Nat>) -> {Spec.dotn(Spec.vscale(k, r), v) == Nat.mul(k, Spec.dotn(r, v)) : Nat}:
  match r v:
    case Nil{} _:
      Equal.sym(Nat, Nat.mul(k, 0n), 0n, NL.mul_zero(k))
    case Con{x, xt} Nil{}:
      Equal.sym(Nat, Nat.mul(k, 0n), 0n, NL.mul_zero(k))
    case Con{+x, +xt} Con{+z, +zt}:
      +d = Spec.dotn(xt, zt)
      Equal.trans(Nat, Nat.add(Nat.mul(Nat.mul(k, x), z), Spec.dotn(Spec.vscale(k, xt), zt)), Nat.add(Nat.mul(Nat.mul(k, x), z), Nat.mul(k, d)), Nat.mul(k, Nat.add(Nat.mul(x, z), d)),
        Equal.cong(Nat, Nat, s => Nat.add(Nat.mul(Nat.mul(k, x), z), s), Spec.dotn(Spec.vscale(k, xt), zt), Nat.mul(k, d), dot_scale(k, xt, zt)),
        Equal.trans(Nat, Nat.add(Nat.mul(Nat.mul(k, x), z), Nat.mul(k, d)), Nat.add(Nat.mul(k, Nat.mul(x, z)), Nat.mul(k, d)), Nat.mul(k, Nat.add(Nat.mul(x, z), d)),
          Equal.cong(Nat, Nat, s => Nat.add(s, Nat.mul(k, d)), Nat.mul(Nat.mul(k, x), z), Nat.mul(k, Nat.mul(x, z)), Equal.sym(Nat, Nat.mul(k, Nat.mul(x, z)), Nat.mul(Nat.mul(k, x), z), NL.mul_assoc(k, x, z))),
          Equal.sym(Nat, Nat.mul(k, Nat.add(Nat.mul(x, z), d)), Nat.add(Nat.mul(k, Nat.mul(x, z)), Nat.mul(k, d)), NL.mul_dist_l(k, Nat.mul(x, z), d))))

# dot(a, b) == dot(b, a)
def dot_comm(a: List<&2, Nat>, b: List<&2, Nat>) -> {Spec.dotn(a, b) == Spec.dotn(b, a) : Nat}:
  match a b:
    case Nil{} Nil{}:
      {==}
    case Nil{} Con{y, yt}:
      {==}
    case Con{x, xt} Nil{}:
      {==}
    case Con{+x, +xt} Con{+y, +yt}:
      Equal.trans(Nat, Nat.add(Nat.mul(x, y), Spec.dotn(xt, yt)), Nat.add(Nat.mul(y, x), Spec.dotn(xt, yt)), Nat.add(Nat.mul(y, x), Spec.dotn(yt, xt)),
        Equal.cong(Nat, Nat, s => Nat.add(s, Spec.dotn(xt, yt)), Nat.mul(x, y), Nat.mul(y, x), NL.mul_comm(x, y)),
        Equal.cong(Nat, Nat, s => Nat.add(Nat.mul(y, x), s), Spec.dotn(xt, yt), Spec.dotn(yt, xt), dot_comm(xt, yt)))

# =====================================================================================================
# The linear laws
# =====================================================================================================

# PROOF (adjoint): induction on the rows of W and the entries of dy. Row r with weight g_i contributes g_i·(r·x) on the
# left and (g_i·r)·x on the right (dot_scale); the right side's sum of weighted rows splits by dot_vadd.
def Laws.adjoint(w, g, v):
  match w g:
    case Nil{} Nil{}:
      {==}
    case Nil{} Con{gi, gt}:
      {==}
    case Con{r, rt} Nil{}:
      {==}
    case Con{+r, +rt} Con{+gi, +gt}:
      +a = Spec.dotn(Spec.vscale(gi, r), v)
      +m = Spec.mtv(rt, gt)
      Equal.trans(Nat, Nat.add(Nat.mul(gi, Spec.dotn(r, v)), Spec.dotn(gt, Spec.mv(rt, v))), Nat.add(Nat.mul(gi, Spec.dotn(r, v)), Spec.dotn(m, v)), Spec.dotn(Spec.vadd(Spec.vscale(gi, r), m), v),
        Equal.cong(Nat, Nat, s => Nat.add(Nat.mul(gi, Spec.dotn(r, v)), s), Spec.dotn(gt, Spec.mv(rt, v)), Spec.dotn(m, v), Laws.adjoint(rt, gt, v)),
        Equal.trans(Nat, Nat.add(Nat.mul(gi, Spec.dotn(r, v)), Spec.dotn(m, v)), Nat.add(a, Spec.dotn(m, v)), Spec.dotn(Spec.vadd(Spec.vscale(gi, r), m), v),
          Equal.cong(Nat, Nat, s => Nat.add(s, Spec.dotn(m, v)), Nat.mul(gi, Spec.dotn(r, v)), a, Equal.sym(Nat, a, Nat.mul(gi, Spec.dotn(r, v)), dot_scale(gi, r, v))),
          Equal.sym(Nat, Spec.dotn(Spec.vadd(Spec.vscale(gi, r), m), v), Nat.add(a, Spec.dotn(m, v)), dot_vadd(Spec.vscale(gi, r), m, v))))

# PROOF (weight_adjoint): row by row, g_i·(r·x) == (g_i·x)·r, by dot_comm and dot_scale.
def Laws.weight_adjoint(w, g, v):
  match w g:
    case Nil{} Nil{}:
      {==}
    case Nil{} Con{gi, gt}:
      {==}
    case Con{r, rt} Nil{}:
      {==}
    case Con{+r, +rt} Con{+gi, +gt}:
      +f = Spec.frob(Spec.outer(gt, v), rt)
      Equal.trans(Nat, Nat.add(Nat.mul(gi, Spec.dotn(r, v)), Spec.dotn(gt, Spec.mv(rt, v))), Nat.add(Nat.mul(gi, Spec.dotn(r, v)), f), Nat.add(Spec.dotn(Spec.vscale(gi, v), r), f),
        Equal.cong(Nat, Nat, s => Nat.add(Nat.mul(gi, Spec.dotn(r, v)), s), Spec.dotn(gt, Spec.mv(rt, v)), f, Laws.weight_adjoint(rt, gt, v)),
        Equal.cong(Nat, Nat, s => Nat.add(s, f), Nat.mul(gi, Spec.dotn(r, v)), Spec.dotn(Spec.vscale(gi, v), r),
          Equal.trans(Nat, Nat.mul(gi, Spec.dotn(r, v)), Nat.mul(gi, Spec.dotn(v, r)), Spec.dotn(Spec.vscale(gi, v), r),
            Equal.cong(Nat, Nat, s => Nat.mul(gi, s), Spec.dotn(r, v), Spec.dotn(v, r), dot_comm(r, v)),
            Equal.sym(Nat, Spec.dotn(Spec.vscale(gi, v), r), Nat.mul(gi, Spec.dotn(v, r)), dot_scale(gi, v, r)))))

# PROOF (adjoint_seq): adjoint once for W2 (with W1·x as the input), then once for W1.
def Laws.adjoint_seq(w1, w2, g, v):
  Equal.trans(Nat, Spec.dotn(g, Spec.mv(w2, Spec.mv(w1, v))), Spec.dotn(Spec.mtv(w2, g), Spec.mv(w1, v)), Spec.dotn(Spec.mtv(w1, Spec.mtv(w2, g)), v), Laws.adjoint(w2, g, Spec.mv(w1, v)), Laws.adjoint(w1, Spec.mtv(w2, g), v))

# =====================================================================================================
# Causal attention
# =====================================================================================================

# PROOF (seq_chain): Seq's forward pass computes W2·(W1·x) and saves x and W1·x; its backward pass computes
# W1ᵀ·(W2ᵀ·dy). Every step of the combinator reduces, so this is adjoint_seq.
def Laws.seq_chain(w1, w2, x, dy, g1, g2):
  Laws.adjoint_seq(w1, w2, dy, x)

# PROOF (fork_sum): Fork's backward pass is W1ᵀ·dy1 + W2ᵀ·dy2 (vadd, the add it was given); the dot of a sum is the sum
# of the dots (dot_vadd), and each is its layer's adjoint law.
def Laws.fork_sum(w1, w2, x, dy1, dy2, g1, g2):
  Equal.trans(Nat, Nat.add(Spec.dotn(dy1, Spec.mv(w1, x)), Spec.dotn(dy2, Spec.mv(w2, x))), Nat.add(Spec.dotn(Spec.mtv(w1, dy1), x), Spec.dotn(Spec.mtv(w2, dy2), x)), Spec.dotn(Spec.vadd(Spec.mtv(w1, dy1), Spec.mtv(w2, dy2)), x),
    Equal.trans(Nat, Nat.add(Spec.dotn(dy1, Spec.mv(w1, x)), Spec.dotn(dy2, Spec.mv(w2, x))), Nat.add(Spec.dotn(Spec.mtv(w1, dy1), x), Spec.dotn(dy2, Spec.mv(w2, x))), Nat.add(Spec.dotn(Spec.mtv(w1, dy1), x), Spec.dotn(Spec.mtv(w2, dy2), x)),
      Equal.cong(Nat, Nat, z => Nat.add(z, Spec.dotn(dy2, Spec.mv(w2, x))), Spec.dotn(dy1, Spec.mv(w1, x)), Spec.dotn(Spec.mtv(w1, dy1), x), Laws.adjoint(w1, dy1, x)),
      Equal.cong(Nat, Nat, z => Nat.add(Spec.dotn(Spec.mtv(w1, dy1), x), z), Spec.dotn(dy2, Spec.mv(w2, x)), Spec.dotn(Spec.mtv(w2, dy2), x), Laws.adjoint(w2, dy2, x))),
    Equal.sym(Nat, Spec.dotn(Spec.vadd(Spec.mtv(w1, dy1), Spec.mtv(w2, dy2)), x), Nat.add(Spec.dotn(Spec.mtv(w1, dy1), x), Spec.dotn(Spec.mtv(w2, dy2), x)), dot_vadd(Spec.mtv(w1, dy1), Spec.mtv(w2, dy2), x)))

# PROOF (both_sum): Both runs each layer on its own side, so both sides are pairs of linear passes; each half of the sum
# is its layer's adjoint law.
def Laws.both_sum(w1, w2, x1, x2, dy1, dy2, g1, g2):
  Equal.trans(Nat, Nat.add(Spec.dotn(dy1, Spec.mv(w1, x1)), Spec.dotn(dy2, Spec.mv(w2, x2))), Nat.add(Spec.dotn(Spec.mtv(w1, dy1), x1), Spec.dotn(dy2, Spec.mv(w2, x2))), Nat.add(Spec.dotn(Spec.mtv(w1, dy1), x1), Spec.dotn(Spec.mtv(w2, dy2), x2)),
    Equal.cong(Nat, Nat, z => Nat.add(z, Spec.dotn(dy2, Spec.mv(w2, x2))), Spec.dotn(dy1, Spec.mv(w1, x1)), Spec.dotn(Spec.mtv(w1, dy1), x1), Laws.adjoint(w1, dy1, x1)),
    Equal.cong(Nat, Nat, z => Nat.add(Spec.dotn(Spec.mtv(w1, dy1), x1), z), Spec.dotn(dy2, Spec.mv(w2, x2)), Spec.dotn(Spec.mtv(w2, dy2), x2), Laws.adjoint(w2, dy2, x2)))

# PROOF (residual): the forward pass gives x + W·x and the backward pass dy + Wᵀ·dy (Id hands dy back, the linear layer
# Wᵀ·dy, Fork adds them). Then dy·(x + W·x) = x·dy + (W·x)·dy (dot_comm, dot_vadd) = dy·x + dy·(W·x) (dot_comm twice)
# = dy·x + (Wᵀ·dy)·x (adjoint) = (dy + Wᵀ·dy)·x (dot_vadd).
def Laws.residual(w, x, dy, g):
  +wx = Spec.mv(w, x)
  +wd = Spec.mtv(w, dy)
  Equal.trans(Nat, Spec.dotn(dy, Spec.vadd(x, wx)), Spec.dotn(Spec.vadd(x, wx), dy), Spec.dotn(Spec.vadd(dy, wd), x),
    dot_comm(dy, Spec.vadd(x, wx)),
    Equal.trans(Nat, Spec.dotn(Spec.vadd(x, wx), dy), Nat.add(Spec.dotn(x, dy), Spec.dotn(wx, dy)), Spec.dotn(Spec.vadd(dy, wd), x),
      dot_vadd(x, wx, dy),
      Equal.trans(Nat, Nat.add(Spec.dotn(x, dy), Spec.dotn(wx, dy)), Nat.add(Spec.dotn(dy, x), Spec.dotn(wx, dy)), Spec.dotn(Spec.vadd(dy, wd), x),
        Equal.cong(Nat, Nat, z => Nat.add(z, Spec.dotn(wx, dy)), Spec.dotn(x, dy), Spec.dotn(dy, x), dot_comm(x, dy)),
        Equal.trans(Nat, Nat.add(Spec.dotn(dy, x), Spec.dotn(wx, dy)), Nat.add(Spec.dotn(dy, x), Spec.dotn(wd, x)), Spec.dotn(Spec.vadd(dy, wd), x),
          Equal.cong(Nat, Nat, z => Nat.add(Spec.dotn(dy, x), z), Spec.dotn(wx, dy), Spec.dotn(wd, x),
            Equal.trans(Nat, Spec.dotn(wx, dy), Spec.dotn(dy, wx), Spec.dotn(wd, x), dot_comm(wx, dy), Laws.adjoint(w, dy, x))),
          Equal.sym(Nat, Spec.dotn(Spec.vadd(dy, wd), x), Nat.add(Spec.dotn(dy, x), Spec.dotn(wd, x)), dot_vadd(dy, wd, x))))))

def disc(b: Bool) -> Type:
  match b:
    case True{}:
      Unit
    case False{}:
      Empty

# False == True is impossible: rewriting the goal Empty = disc(False) with it gives disc(True) = Unit
def false_true(e: {False{} == True{} : Bool}) -> Empty:
  %Equal.sym(Bool, False{}, True{}, e) : disc(_)
  Unit{}

# xs reversed onto acc has the length of both
def len_rcat(+xs: List<&2, F32>, +acc: List<&2, F32>) -> {List.length(&2, F32, T.rcat(xs, acc)) == Nat.add(List.length(&2, F32, xs), List.length(&2, F32, acc)) : Nat}:
  match xs:
    case Nil{}:
      {==}
    case Con{+x, +t}:
      Equal.trans(Nat, List.length(&2, F32, T.rcat(t, x <> acc)), Nat.add(List.length(&2, F32, t), 1n+List.length(&2, F32, acc)), 1n+Nat.add(List.length(&2, F32, t), List.length(&2, F32, acc)), len_rcat(t, x <> acc), Equal.sym(Nat, 1n+Nat.add(List.length(&2, F32, t), List.length(&2, F32, acc)), Nat.add(List.length(&2, F32, t), 1n+List.length(&2, F32, acc)), NL.add_succ(List.length(&2, F32, t), List.length(&2, F32, acc))))

# drow's row has the current dot, the m after it, and acc: 1 + m + |acc| numbers
def len_drow(m: Nat, +hd: Nat, +ia: U32, +ib: U32, +bs: U32, +acc: List<&2, F32>, r: T.D2) -> {List.length(&2, F32, T.dr_row(T.drow(m, hd, ia, ib, bs, acc, r))) == Nat.add(1n+m, List.length(&2, F32, acc)) : Nat}:
  match m r:
    case 0n T.D2{a, b, +s}:
      Equal.trans(Nat, List.length(&2, F32, T.rcat(s <> acc, Nil{})), Nat.add(1n+List.length(&2, F32, acc), 0n), 1n+List.length(&2, F32, acc), len_rcat(s <> acc, Nil{}), NL.add_zero(1n+List.length(&2, F32, acc)))
    case 1n++p T.D2{a, b, +s}:
      Equal.trans(Nat, List.length(&2, F32, T.dr_row(T.drow(p, hd, ia, (ib + bs : U32), bs, s <> acc, T.dot0(hd, ia, (ib + bs : U32), 1, 1, a, b)))), Nat.add(1n+p, 1n+List.length(&2, F32, acc)), 2n+Nat.add(p, List.length(&2, F32, acc)), len_drow(p, hd, ia, (ib + bs : U32), bs, s <> acc, T.dot0(hd, ia, (ib + bs : U32), 1, 1, a, b)), Equal.cong(Nat, Nat, z => 1n+z, Nat.add(p, 1n+List.length(&2, F32, acc)), 1n+Nat.add(p, List.length(&2, F32, acc)), Equal.sym(Nat, 1n+Nat.add(p, List.length(&2, F32, acc)), Nat.add(p, 1n+List.length(&2, F32, acc)), NL.add_succ(p, List.length(&2, F32, acc)))))

# PROOF (causal_keys): qrow is drow(i, ..) from an empty accumulator, so its row has 1 + i + 0 numbers (len_drow).
def Laws.causal_keys(i, hd, qs, qc, ks, kc, q, k):
  Equal.trans(Nat, List.length(&2, F32, T.dr_row(T.qrow(i, hd, qs, qc, ks, kc, q, k))), Nat.add(1n+i, 0n), 1n+i, len_drow(i, hd, ((U32.from_nat(i) * qs : U32) + qc : U32), kc, ks, Nil{}, T.dot0(hd, ((U32.from_nat(i) * qs : U32) + qc : U32), kc, 1, 1, q, k)), NL.add_zero(1n+i))

# n - 0 is n
def sub0(+n: Nat) -> {Nat.sub(n, 0n) == n : Nat}:
  match n:
    case 0n:
      {==}
    case 1n+p:
      {==}

# the division loop of a softmax counts the 1 + k numbers it divides onto c (pr_of hands the count on as the row's)
def cnt_div(q: Array<F32>, k: Array<F32>, kk: Nat, +idx: U32, +s: F32, +c: Nat, r: Array<F32> & F32) -> {T.pr_n(T.pr_of(q, k, T.pdiv(kk, idx, s, c, r))) == Nat.add(1n+kk, c) : Nat}:
  match kk r:
    case 0n Tuple{a, +x}:
      {==}
    case 1n++j Tuple{a, +x}:
      Equal.trans(Nat, T.pr_n(T.pr_of(q, k, T.pdiv(j, (idx + 1 : U32), s, 1n+c, Array.get(F32, Array.set(F32, a, idx, (x / s : F32)), (idx + 1 : U32))))), Nat.add(1n+j, 1n+c), 2n+Nat.add(j, c), cnt_div(q, k, j, (idx + 1 : U32), s, 1n+c, Array.get(F32, Array.set(F32, a, idx, (x / s : F32)), (idx + 1 : U32))), Equal.cong(Nat, Nat, z => 1n+z, Nat.add(j, 1n+c), 1n+Nat.add(j, c), Equal.sym(Nat, 1n+Nat.add(j, c), Nat.add(j, 1n+c), NL.add_succ(j, c))))

# the whole softmax over 1 + kk numbers reports 1 + kk, whatever max and exp found (they are matched, not computed)
def cnt_psm3(q: Array<F32>, k: Array<F32>, +kk: Nat, +off: U32, r: T.AS) -> {T.pr_n(T.pr_of(q, k, T.psm3(kk, off, r))) == 1n+kk : Nat}:
  match r:
    case T.AS{a, +s}:
      Equal.trans(Nat, T.pr_n(T.pr_of(q, k, T.pdiv(kk, off, s, 0n, Array.get(F32, a, off)))), Nat.add(1n+kk, 0n), 1n+kk, cnt_div(q, k, kk, off, s, 0n, Array.get(F32, a, off)), NL.add_zero(1n+kk))

def cnt_psm2(q: Array<F32>, k: Array<F32>, +kk: Nat, +off: U32, r: T.AS) -> {T.pr_n(T.pr_of(q, k, T.psm2(kk, off, r))) == 1n+kk : Nat}:
  match r:
    case T.AS{a, +m}:
      cnt_psm3(q, k, kk, off, T.pexp(kk, off, m, 0.0, Array.get(F32, a, off)))

# pw writes xs and counts them from n; the softmax prow3 runs on them reports 1 + (|xs| + n - 1)
def cnt_pw(+xs: List<&2, F32>, +idx: U32, +sc: F32, +n: Nat, +off: U32, q: Array<F32>, k: Array<F32>, p: Array<F32>) -> {T.pr_n(T.prow3(off, q, k, T.pw(xs, idx, sc, n, p))) == 1n+Nat.sub(Nat.add(List.length(&2, F32, xs), n), 1n) : Nat}:
  match xs:
    case Nil{}:
      cnt_psm2(q, k, Nat.sub(n, 1n), off, T.pmax0(Nat.sub(n, 1n), off, Array.get(F32, p, off)))
    case Con{+x, +t}:
      Equal.trans(Nat, T.pr_n(T.prow3(off, q, k, T.pw(t, (idx + 1 : U32), sc, 1n+n, Array.set(F32, p, idx, (x * sc : F32))))), 1n+Nat.sub(Nat.add(List.length(&2, F32, t), 1n+n), 1n), 1n+Nat.sub(1n+Nat.add(List.length(&2, F32, t), n), 1n), cnt_pw(t, (idx + 1 : U32), sc, 1n+n, off, q, k, Array.set(F32, p, idx, (x * sc : F32))), Equal.cong(Nat, Nat, z => 1n+Nat.sub(z, 1n), Nat.add(List.length(&2, F32, t), 1n+n), 1n+Nat.add(List.length(&2, F32, t), n), Equal.sym(Nat, 1n+Nat.add(List.length(&2, F32, t), n), Nat.add(List.length(&2, F32, t), 1n+n), NL.add_succ(List.length(&2, F32, t), n))))

# the count prow2 hands on for drow's row: 1 + m + |acc|, as len_drow, through cnt_pw
def cnt_drow(m: Nat, +hd: Nat, +ia: U32, +ib: U32, +bs: U32, +acc: List<&2, F32>, r: T.D2, +sc: F32, +off: U32, pa: Array<F32>) -> {T.pr_n(T.prow2(sc, off, pa, T.drow(m, hd, ia, ib, bs, acc, r))) == Nat.add(1n+m, List.length(&2, F32, acc)) : Nat}:
  match m r:
    case 0n T.D2{a, b, +s}:
      +rw = T.rcat(s <> acc, Nil{})
      +la = List.length(&2, F32, acc)
      Equal.trans(Nat, T.pr_n(T.prow3(off, a, b, T.pw(rw, off, sc, 0n, pa))), 1n+Nat.sub(Nat.add(List.length(&2, F32, rw), 0n), 1n), 1n+la, cnt_pw(rw, off, sc, 0n, off, a, b, pa),
        Equal.cong(Nat, Nat, z => 1n+z, Nat.sub(Nat.add(List.length(&2, F32, rw), 0n), 1n), la,
          Equal.trans(Nat, Nat.sub(Nat.add(List.length(&2, F32, rw), 0n), 1n), Nat.sub(1n+la, 1n), la,
            Equal.cong(Nat, Nat, z => Nat.sub(z, 1n), Nat.add(List.length(&2, F32, rw), 0n), 1n+la,
              Equal.trans(Nat, Nat.add(List.length(&2, F32, rw), 0n), List.length(&2, F32, rw), 1n+la, NL.add_zero(List.length(&2, F32, rw)),
                Equal.trans(Nat, List.length(&2, F32, rw), Nat.add(1n+la, 0n), 1n+la, len_rcat(s <> acc, Nil{}), NL.add_zero(1n+la)))),
            sub0(la))))
    case 1n++p T.D2{a, b, +s}:
      Equal.trans(Nat, T.pr_n(T.prow2(sc, off, pa, T.drow(p, hd, ia, (ib + bs : U32), bs, s <> acc, T.dot0(hd, ia, (ib + bs : U32), 1, 1, a, b)))), Nat.add(1n+p, 1n+List.length(&2, F32, acc)), 2n+Nat.add(p, List.length(&2, F32, acc)), cnt_drow(p, hd, ia, (ib + bs : U32), bs, s <> acc, T.dot0(hd, ia, (ib + bs : U32), 1, 1, a, b), sc, off, pa), Equal.cong(Nat, Nat, z => 1n+z, Nat.add(p, 1n+List.length(&2, F32, acc)), 1n+Nat.add(p, List.length(&2, F32, acc)), Equal.sym(Nat, 1n+Nat.add(p, List.length(&2, F32, acc)), Nat.add(p, 1n+List.length(&2, F32, acc)), NL.add_succ(p, List.length(&2, F32, acc)))))

# PROOF (causal): prow runs prow2 on qrow's row, drow(i, ..) from an empty accumulator, so the count it hands the
# softmax is 1 + i + 0 (cnt_drow).
def Laws.causal(i, t, hd, sc, qs, qc, ks, kc, q, k, p):
  Equal.trans(Nat, T.pr_n(T.prow(i, t, hd, sc, qs, qc, ks, kc, q, k, p)), Nat.add(1n+i, 0n), 1n+i, cnt_drow(i, hd, ((U32.from_nat(i) * qs : U32) + qc : U32), kc, ks, Nil{}, T.dot0(hd, ((U32.from_nat(i) * qs : U32) + qc : U32), kc, 1, 1, q, k), sc, (U32.from_nat(i) * U32.from_nat(t) : U32), p), NL.add_zero(1n+i))

# gw writes xs and counts them from n: gr3 hands on |xs| + n (as cnt_pw for the forward pass)
def cnt_gw(+xs: List<&2, F32>, +idx: U32, +n: Nat, +sc: F32, +off: U32, d: Array<F32>, v: Array<F32>, p: Array<F32>, g: Array<F32>) -> {T.gr_n(T.gr3(sc, off, d, v, p, T.gw(xs, idx, n, g))) == Nat.add(List.length(&2, F32, xs), n) : Nat}:
  match xs:
    case Nil{}:
      {==}
    case Con{+x, +t}:
      Equal.trans(Nat, T.gr_n(T.gr3(sc, off, d, v, p, T.gw(t, (idx + 1 : U32), 1n+n, Array.set(F32, g, idx, x)))), Nat.add(List.length(&2, F32, t), 1n+n), 1n+Nat.add(List.length(&2, F32, t), n), cnt_gw(t, (idx + 1 : U32), 1n+n, sc, off, d, v, p, Array.set(F32, g, idx, x)), Equal.sym(Nat, 1n+Nat.add(List.length(&2, F32, t), n), Nat.add(List.length(&2, F32, t), 1n+n), NL.add_succ(List.length(&2, F32, t), n)))

# the count gr2 hands on for drow's row: 1 + m + |acc|, as len_drow, through cnt_gw (cnt_drow's twin)
def cnt_gdrow(m: Nat, +hd: Nat, +ia: U32, +ib: U32, +bs: U32, +acc: List<&2, F32>, r: T.D2, +sc: F32, +off: U32, pa: Array<F32>, ga: Array<F32>) -> {T.gr_n(T.gr2(sc, off, pa, ga, T.drow(m, hd, ia, ib, bs, acc, r))) == Nat.add(1n+m, List.length(&2, F32, acc)) : Nat}:
  match m r:
    case 0n T.D2{a, b, +s}:
      +rw = T.rcat(s <> acc, Nil{})
      Equal.trans(Nat, T.gr_n(T.gr3(sc, off, a, b, pa, T.gw(rw, off, 0n, ga))), Nat.add(List.length(&2, F32, rw), 0n), 1n+List.length(&2, F32, acc), cnt_gw(rw, off, 0n, sc, off, a, b, pa, ga),
        Equal.trans(Nat, Nat.add(List.length(&2, F32, rw), 0n), List.length(&2, F32, rw), 1n+List.length(&2, F32, acc), NL.add_zero(List.length(&2, F32, rw)),
          Equal.trans(Nat, List.length(&2, F32, rw), Nat.add(1n+List.length(&2, F32, acc), 0n), 1n+List.length(&2, F32, acc), len_rcat(s <> acc, Nil{}), NL.add_zero(1n+List.length(&2, F32, acc)))))
    case 1n++p T.D2{a, b, +s}:
      Equal.trans(Nat, T.gr_n(T.gr2(sc, off, pa, ga, T.drow(p, hd, ia, (ib + bs : U32), bs, s <> acc, T.dot0(hd, ia, (ib + bs : U32), 1, 1, a, b)))), Nat.add(1n+p, 1n+List.length(&2, F32, acc)), 2n+Nat.add(p, List.length(&2, F32, acc)), cnt_gdrow(p, hd, ia, (ib + bs : U32), bs, s <> acc, T.dot0(hd, ia, (ib + bs : U32), 1, 1, a, b), sc, off, pa, ga), Equal.cong(Nat, Nat, z => 1n+z, Nat.add(p, 1n+List.length(&2, F32, acc)), 1n+Nat.add(p, List.length(&2, F32, acc)), Equal.sym(Nat, 1n+Nat.add(p, List.length(&2, F32, acc)), Nat.add(p, 1n+List.length(&2, F32, acc)), NL.add_succ(p, List.length(&2, F32, acc)))))

# PROOF (causal_grad): grow runs gr2 on drow(i, ..) from an empty accumulator, so the count is 1 + i + 0 (cnt_gdrow).
def Laws.causal_grad(i, t, hd, sc, ds, dc, vs, vc, d, v, p, g):
  Equal.trans(Nat, T.gr_n(T.grow(i, t, hd, sc, ds, dc, vs, vc, d, v, p, g)), Nat.add(1n+i, 0n), 1n+i, cnt_gdrow(i, hd, ((U32.from_nat(i) * ds : U32) + dc : U32), vc, vs, Nil{}, T.dot0(hd, ((U32.from_nat(i) * ds : U32) + dc : U32), vc, 1, 1, d, v), sc, (U32.from_nat(i) * U32.from_nat(t) : U32), p, g), NL.add_zero(1n+i))

# trow hands on the count k it was given, whatever it wrote
def cnt_trow(left: Nat, +d: U32, +k: Nat, +ia: U32, +bs: U32, +bc: U32, +orow: U32, o: Array<F32>, r: T.D2) -> {T.pn_n(T.trow(left, d, k, ia, bs, bc, orow, o, r)) == k : Nat}:
  match left r:
    case 0n T.D2{a, b, +s}:
      {==}
    case 1n+n T.D2{a, b, +s}:
      cnt_trow(n, (d + 1 : U32), k, ia, bs, bc, orow, Array.set(F32, o, (orow + d : U32), s), T.dot0(k, ia, (bc + (d + 1 : U32) : U32), 1, bs, a, b))

# PROOF (causal_pv): trow0 is trow with k = 1 + i, and trow hands k on (cnt_trow).
def Laws.causal_pv(i, c, t, bs, bc, ow, oc, a, b, o):
  cnt_trow(Nat.sub(c, 1n), 0, 1n+i, (U32.from_nat(i) * U32.from_nat(t) : U32), bs, bc, ((U32.from_nat(i) * ow : U32) + oc : U32), o, T.dot0(1n+i, (U32.from_nat(i) * U32.from_nat(t) : U32), bc, 1, bs, a, b))

# tcol hands on the count k it was given, as trow
def cnt_tcol(left: Nat, +d: U32, +k: Nat, +ia: U32, +sa: U32, +ib0: U32, +bs: U32, +orow: U32, o: Array<F32>, r: T.D2) -> {T.pn_n(T.tcol(left, d, k, ia, sa, ib0, bs, orow, o, r)) == k : Nat}:
  match left r:
    case 0n T.D2{a, b, +s}:
      {==}
    case 1n+n T.D2{a, b, +s}:
      cnt_tcol(n, (d + 1 : U32), k, ia, sa, ib0, bs, orow, T.acc_set((orow + d : U32), s, Array.get(F32, o, (orow + d : U32))), T.dot0(k, ia, (ib0 + (d + 1 : U32) : U32), sa, bs, a, b))

# PROOF (causal_kv): tcol0 is tcol with k = 1 + r (cnt_tcol).
def Laws.causal_kv(j, r, c, t, bs, bc, a, b, o):
  cnt_tcol(Nat.sub(c, 1n), 0, 1n+r, ((U32.from_nat(j) * U32.from_nat(t) : U32) + U32.from_nat(j) : U32), U32.from_nat(t), ((U32.from_nat(j) * bs : U32) + bc : U32), bs, (U32.from_nat(j) * U32.from_nat(c) : U32), o, T.dot0(1n+r, ((U32.from_nat(j) * U32.from_nat(t) : U32) + U32.from_nat(j) : U32), ((U32.from_nat(j) * bs : U32) + bc : U32), U32.from_nat(t), bs, a, b))

# PROOF (full_keys, full, full_grad): the causal proofs with m in place of i, because a full row reads every key
# 0..m; the row's count is then 1 + m from the same drow lemmas.
def Laws.full_keys(i, m, hd, qs, qc, ks, kc, q, k):
  Equal.trans(Nat, List.length(&2, F32, T.dr_row(T.frow(i, m, hd, qs, qc, ks, kc, q, k))), Nat.add(1n+m, 0n), 1n+m, len_drow(m, hd, ((U32.from_nat(i) * qs : U32) + qc : U32), kc, ks, Nil{}, T.dot0(hd, ((U32.from_nat(i) * qs : U32) + qc : U32), kc, 1, 1, q, k)), NL.add_zero(1n+m))

def Laws.full(i, m, hd, sc, qs, qc, ks, kc, q, k, pa):
  Equal.trans(Nat, T.pr_n(T.fprow(i, m, hd, sc, qs, qc, ks, kc, q, k, pa)), Nat.add(1n+m, 0n), 1n+m, cnt_drow(m, hd, ((U32.from_nat(i) * qs : U32) + qc : U32), kc, ks, Nil{}, T.dot0(hd, ((U32.from_nat(i) * qs : U32) + qc : U32), kc, 1, 1, q, k), sc, (U32.from_nat(i) * U32.from_nat(1n+m) : U32), pa), NL.add_zero(1n+m))

def Laws.full_grad(i, m, hd, sc, ds, dc, vs, vc, d, v, pa, ga):
  Equal.trans(Nat, T.gr_n(T.fgrow(i, m, hd, sc, ds, dc, vs, vc, d, v, pa, ga)), Nat.add(1n+m, 0n), 1n+m, cnt_gdrow(m, hd, ((U32.from_nat(i) * ds : U32) + dc : U32), vc, vs, Nil{}, T.dot0(hd, ((U32.from_nat(i) * ds : U32) + dc : U32), vc, 1, 1, d, v), sc, (U32.from_nat(i) * U32.from_nat(1n+m) : U32), pa, ga), NL.add_zero(1n+m))

# =====================================================================================================
# Attention's trees of sequences: parallel = sequential
# =====================================================================================================

# a ++ b == a2 ++ b2 from a == a2 and b == b2
def app2(-A: Type, -a: List<&1, A>, -a2: List<&1, A>, -b: List<&1, A>, -b2: List<&1, A>, ea: {a == a2 : List<&1, A>}, eb: {b == b2 : List<&1, A>}) -> {List.append(&1, A, a, b) == List.append(&1, A, a2, b2) : List<&1, A>}:
  Equal.trans(List<&1, A>, List.append(&1, A, a, b), List.append(&1, A, a2, b), List.append(&1, A, a2, b2), Equal.cong(List<&1, A>, List<&1, A>, z => List.append(&1, A, z, b), a, a2, ea), Equal.cong(List<&1, A>, List<&1, A>, z => List.append(&1, A, a2, z), b, b2, eb))

# ---- the sequential map the tree is compared with: f(x) = fs_o(fheads(h, 0, dm, x)) for each x, in order ----

def fmap(+h: Nat, +dm: T.Dm, xs: List<&1, T.FS>) -> List<&1, Array<F32>>:
  match xs:
    case Nil{}:
      Nil{}
    case Con{x, t}:
      T.fs_o(T.fheads(h, 0n, dm, x)) <> fmap(h, dm, t)

# ---- fleaf (the code's loop with an accumulator) is the map pushed onto the accumulator ----

type L1R<-h: Nat, -dm: T.Dm, -xs: List<&1, T.FS>, -acc: List<&1, Array<F32>>> is Type:
  L1R{ys: List<&1, T.FS>, same: {ys == xs : List<&1, T.FS>}, fact: {T.fleaf(xs, h, dm, acc) == List.reverse.go(&1, Array<F32>, acc, fmap(h, dm, xs)) : List<&1, Array<F32>>}}

def l1_con(x: T.FS, -t: List<&1, T.FS>, +h: Nat, +dm: T.Dm, -acc: List<&1, Array<F32>>, r: L1R<h, dm, t, T.fs_o(T.fheads(h, 0n, dm, x)) <> acc>) -> L1R<h, dm, x <> t, acc>:
  match r:
    case L1R{ys, same, fact}:
      L1R{x <> ys, Equal.cong(List<&1, T.FS>, List<&1, T.FS>, z => x <> z, ys, t, same), fact}

def l1(xs: List<&1, T.FS>, +h: Nat, +dm: T.Dm, -acc: List<&1, Array<F32>>) -> L1R<h, dm, xs, acc>:
  match xs:
    case Nil{}:
      L1R{Nil{}, {==}, {==}}
    case Con{x, t}:
      l1_con(x, t, h, dm, acc, l1(t, h, dm, T.fs_o(T.fheads(h, 0n, dm, x)) <> acc))

# ---- the map of two lists appended is the two maps appended ----

type MAR<-h: Nat, -dm: T.Dm, -a: List<&1, T.FS>, -b: List<&1, T.FS>> is Type:
  MAR{ys: List<&1, T.FS>, same: {ys == a : List<&1, T.FS>}, fact: {fmap(h, dm, List.append(&1, T.FS, a, b)) == List.append(&1, Array<F32>, fmap(h, dm, a), fmap(h, dm, b)) : List<&1, Array<F32>>}}

def ma_con(x: T.FS, -t: List<&1, T.FS>, +h: Nat, +dm: T.Dm, -b: List<&1, T.FS>, r: MAR<h, dm, t, b>) -> MAR<h, dm, x <> t, b>:
  match r:
    case MAR{ys, same, fact}:
      MAR{x <> ys, Equal.cong(List<&1, T.FS>, List<&1, T.FS>, z => x <> z, ys, t, same), Equal.cong(List<&1, Array<F32>>, List<&1, Array<F32>>, z => T.fs_o(T.fheads(h, 0n, dm, x)) <> z, fmap(h, dm, List.append(&1, T.FS, t, b)), List.append(&1, Array<F32>, fmap(h, dm, t), fmap(h, dm, b)), fact)}

def map_app(a: List<&1, T.FS>, +h: Nat, +dm: T.Dm, -b: List<&1, T.FS>) -> MAR<h, dm, a, b>:
  match a:
    case Nil{}:
      MAR{Nil{}, {==}, {==}}
    case Con{x, t}:
      ma_con(x, t, h, dm, b, map_app(t, h, dm, b))

# ---- a reversed onto b, then c appended: a reversed onto b ++ c ----

type GAR<-a: List<&1, T.FS>, -b: List<&1, T.FS>, -c: List<&1, T.FS>> is Type:
  GAR{ys: List<&1, T.FS>, same: {ys == a : List<&1, T.FS>}, fact: {List.append(&1, T.FS, List.reverse.go(&1, T.FS, a, b), c) == List.reverse.go(&1, T.FS, a, List.append(&1, T.FS, b, c)) : List<&1, T.FS>}}

def ga_con(x: T.FS, -t: List<&1, T.FS>, -b: List<&1, T.FS>, -c: List<&1, T.FS>, r: GAR<t, x <> b, c>) -> GAR<x <> t, b, c>:
  match r:
    case GAR{ys, same, fact}:
      GAR{x <> ys, Equal.cong(List<&1, T.FS>, List<&1, T.FS>, z => x <> z, ys, t, same), fact}

def go_app(a: List<&1, T.FS>, -b: List<&1, T.FS>, -c: List<&1, T.FS>) -> GAR<a, b, c>:
  match a:
    case Nil{}:
      GAR{Nil{}, {==}, {==}}
    case Con{x, t}:
      ga_con(x, t, b, c, go_app(t, x <> b, c))

# ---- cut gives two halves that, appended, are acc reversed onto xs ----

type CGR<-k: Nat, -xs: List<&1, T.FS>, -acc: List<&1, T.FS>> is Type:
  CGR{hh: T.Halves<T.FS>, same: {hh == T.cut(T.FS, k, xs, acc) : T.Halves<T.FS>}, cat: {T.hcat(T.FS, hh) == List.reverse.go(&1, T.FS, acc, xs) : List<&1, T.FS>}}

def cg_base(-k: Nat, xs: List<&1, T.FS>, -acc: List<&1, T.FS>, e: {T.cut(T.FS, k, xs, acc) == T.Halves{List.reverse(&1, T.FS, acc), xs} : T.Halves<T.FS>}, r: GAR<acc, Nil{}, xs>) -> CGR<k, xs, acc>:
  match r:
    case GAR{ys, +same, fact}:
      CGR{T.Halves{List.reverse(&1, T.FS, ys), xs},
        Equal.trans(T.Halves<T.FS>, T.Halves{List.reverse(&1, T.FS, ys), xs}, T.Halves{List.reverse(&1, T.FS, acc), xs}, T.cut(T.FS, k, xs, acc), Equal.cong(List<&1, T.FS>, T.Halves<T.FS>, z => T.Halves{List.reverse(&1, T.FS, z), xs}, ys, acc, same), Equal.sym(T.Halves<T.FS>, T.cut(T.FS, k, xs, acc), T.Halves{List.reverse(&1, T.FS, acc), xs}, e)),
        Equal.trans(List<&1, T.FS>, List.append(&1, T.FS, List.reverse.go(&1, T.FS, ys, Nil{}), xs), List.append(&1, T.FS, List.reverse.go(&1, T.FS, acc, Nil{}), xs), List.reverse.go(&1, T.FS, acc, xs), Equal.cong(List<&1, T.FS>, List<&1, T.FS>, z => List.append(&1, T.FS, List.reverse.go(&1, T.FS, z, Nil{}), xs), ys, acc, same), fact)}

def cg_con(-m: Nat, -x: T.FS, -t: List<&1, T.FS>, -acc: List<&1, T.FS>, r: CGR<m, t, x <> acc>) -> CGR<1n+m, x <> t, acc>:
  match r:
    case CGR{hh, same, cat}:
      CGR{hh, same, cat}

def cg(k: Nat, xs: List<&1, T.FS>, acc: List<&1, T.FS>) -> CGR<k, xs, acc>:
  match k xs:
    case 1n+m Con{x, t}:
      cg_con(m, x, t, acc, cg(m, t, x <> acc))
    case 0n ys:
      cg_base(0n, ys, acc, {==}, go_app(acc, Nil{}, ys))
    case 1n+m Nil{}:
      cg_base(1n+m, Nil{}, acc, {==}, go_app(acc, Nil{}, Nil{}))

# ---- the tree: fpar at depth d on two halves is the map of the halves appended ----

type MR<-d: Nat, -gs: T.Halves<T.FS>, -n: Nat, -h: Nat, -dm: T.Dm> is Type:
  MR{ys: List<&1, T.FS>, same: {ys == T.hcat(T.FS, gs) : List<&1, T.FS>}, fact: {T.fpar(d, gs, n, h, dm) == fmap(h, dm, T.hcat(T.FS, gs)) : List<&1, Array<F32>>}}

# depth 0: the two leaves' loops, appended
def m0c(-l: List<&1, T.FS>, -r: List<&1, T.FS>, -n: Nat, +h: Nat, +dm: T.Dm, -l1y: List<&1, T.FS>, +sl: {l1y == l : List<&1, T.FS>}, fl: {T.fleaf(l, h, dm, Nil{}) == fmap(h, dm, l) : List<&1, Array<F32>>}, r1: List<&1, T.FS>, sr: {r1 == r : List<&1, T.FS>}, fr: {T.fleaf(r, h, dm, Nil{}) == fmap(h, dm, r) : List<&1, Array<F32>>}, c: MAR<h, dm, l1y, r>) -> MR<0n, T.Halves{l, r}, n, h, dm>:
  match c:
    case MAR{l2, s2, fa}:
      MR{List.append(&1, T.FS, l2, r1), app2(T.FS, l2, l, r1, r, Equal.trans(List<&1, T.FS>, l2, l1y, l, s2, sl), sr),
        Equal.trans(List<&1, Array<F32>>, List.append(&1, Array<F32>, T.fleaf(l, h, dm, Nil{}), T.fleaf(r, h, dm, Nil{})), List.append(&1, Array<F32>, fmap(h, dm, l), fmap(h, dm, r)), fmap(h, dm, List.append(&1, T.FS, l, r)), app2(Array<F32>, T.fleaf(l, h, dm, Nil{}), fmap(h, dm, l), T.fleaf(r, h, dm, Nil{}), fmap(h, dm, r), fl, fr),
          Equal.sym(List<&1, Array<F32>>, fmap(h, dm, List.append(&1, T.FS, l, r)), List.append(&1, Array<F32>, fmap(h, dm, l), fmap(h, dm, r)),
            Equal.trans(List<&1, Array<F32>>, fmap(h, dm, List.append(&1, T.FS, l, r)), fmap(h, dm, List.append(&1, T.FS, l1y, r)), List.append(&1, Array<F32>, fmap(h, dm, l), fmap(h, dm, r)), Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => fmap(h, dm, List.append(&1, T.FS, z, r)), l, l1y, Equal.sym(List<&1, T.FS>, l1y, l, sl)),
              Equal.trans(List<&1, Array<F32>>, fmap(h, dm, List.append(&1, T.FS, l1y, r)), List.append(&1, Array<F32>, fmap(h, dm, l1y), fmap(h, dm, r)), List.append(&1, Array<F32>, fmap(h, dm, l), fmap(h, dm, r)), fa, Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => List.append(&1, Array<F32>, fmap(h, dm, z), fmap(h, dm, r)), l1y, l, sl)))))}

def m0b(-l: List<&1, T.FS>, -r: List<&1, T.FS>, -n: Nat, +h: Nat, +dm: T.Dm, l1y: List<&1, T.FS>, +sl: {l1y == l : List<&1, T.FS>}, fl: {T.fleaf(l, h, dm, Nil{}) == fmap(h, dm, l) : List<&1, Array<F32>>}, b: L1R<h, dm, r, Nil{}>) -> MR<0n, T.Halves{l, r}, n, h, dm>:
  match b:
    case L1R{r1, sr, fr}:
      m0c(l, r, n, h, dm, l1y, sl, fl, r1, sr, fr, map_app(l1y, h, dm, r))

def m0a(-l: List<&1, T.FS>, r: List<&1, T.FS>, -n: Nat, +h: Nat, +dm: T.Dm, a: L1R<h, dm, l, Nil{}>) -> MR<0n, T.Halves{l, r}, n, h, dm>:
  match a:
    case L1R{l1y, sl, fl}:
      m0b(l, r, n, h, dm, l1y, sl, fl, l1(r, h, dm, Nil{}))

# depth 1 + e: each half cut in two and its tree (the closures run main at depth e), then the two maps appended
def m1c(-e: Nat, -l: List<&1, T.FS>, -r: List<&1, T.FS>, +n: Nat, +h: Nat, +dm: T.Dm, -hh1: T.Halves<T.FS>, s1: {hh1 == T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}) : T.Halves<T.FS>}, +cat1: {T.hcat(T.FS, hh1) == l : List<&1, T.FS>}, -hh2: T.Halves<T.FS>, s2: {hh2 == T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}) : T.Halves<T.FS>}, +cat2: {T.hcat(T.FS, hh2) == r : List<&1, T.FS>}, -y1: List<&1, T.FS>, sy1: {y1 == T.hcat(T.FS, hh1) : List<&1, T.FS>}, f1: {T.fpar(e, hh1, TA.half(n), h, dm) == fmap(h, dm, T.hcat(T.FS, hh1)) : List<&1, Array<F32>>}, y2: List<&1, T.FS>, sy2: {y2 == T.hcat(T.FS, hh2) : List<&1, T.FS>}, f2: {T.fpar(e, hh2, Nat.sub(n, TA.half(n)), h, dm) == fmap(h, dm, T.hcat(T.FS, hh2)) : List<&1, Array<F32>>}, ma: MAR<h, dm, y1, y2>) -> MR<1n+e, T.Halves{l, r}, n, h, dm>:
  match ma:
    case MAR{y1b, sb, fa}:
      +ly1 = Equal.trans(List<&1, T.FS>, y1, T.hcat(T.FS, hh1), l, sy1, cat1)
      +ly2 = Equal.trans(List<&1, T.FS>, y2, T.hcat(T.FS, hh2), r, sy2, cat2)
      +q1 = Equal.trans(List<&1, Array<F32>>, T.fpar(e, T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), T.fpar(e, hh1, TA.half(n), h, dm), fmap(h, dm, l), Equal.cong(T.Halves<T.FS>, List<&1, Array<F32>>, z => T.fpar(e, z, TA.half(n), h, dm), T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}), hh1, Equal.sym(T.Halves<T.FS>, hh1, T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}), s1)), Equal.trans(List<&1, Array<F32>>, T.fpar(e, hh1, TA.half(n), h, dm), fmap(h, dm, T.hcat(T.FS, hh1)), fmap(h, dm, l), f1, Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => fmap(h, dm, z), T.hcat(T.FS, hh1), l, cat1)))
      +q2 = Equal.trans(List<&1, Array<F32>>, T.fpar(e, T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm), T.fpar(e, hh2, Nat.sub(n, TA.half(n)), h, dm), fmap(h, dm, r), Equal.cong(T.Halves<T.FS>, List<&1, Array<F32>>, z => T.fpar(e, z, Nat.sub(n, TA.half(n)), h, dm), T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), hh2, Equal.sym(T.Halves<T.FS>, hh2, T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), s2)), Equal.trans(List<&1, Array<F32>>, T.fpar(e, hh2, Nat.sub(n, TA.half(n)), h, dm), fmap(h, dm, T.hcat(T.FS, hh2)), fmap(h, dm, r), f2, Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => fmap(h, dm, z), T.hcat(T.FS, hh2), r, cat2)))
      +bb = Equal.trans(List<&1, Array<F32>>, fmap(h, dm, List.append(&1, T.FS, l, r)), fmap(h, dm, List.append(&1, T.FS, y1, y2)), List.append(&1, Array<F32>, fmap(h, dm, l), fmap(h, dm, r)), Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => fmap(h, dm, z), List.append(&1, T.FS, l, r), List.append(&1, T.FS, y1, y2), app2(T.FS, l, y1, r, y2, Equal.sym(List<&1, T.FS>, y1, l, ly1), Equal.sym(List<&1, T.FS>, y2, r, ly2))), Equal.trans(List<&1, Array<F32>>, fmap(h, dm, List.append(&1, T.FS, y1, y2)), List.append(&1, Array<F32>, fmap(h, dm, y1), fmap(h, dm, y2)), List.append(&1, Array<F32>, fmap(h, dm, l), fmap(h, dm, r)), fa, app2(Array<F32>, fmap(h, dm, y1), fmap(h, dm, l), fmap(h, dm, y2), fmap(h, dm, r), Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => fmap(h, dm, z), y1, l, ly1), Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => fmap(h, dm, z), y2, r, ly2))))
      MR{List.append(&1, T.FS, y1b, y2), app2(T.FS, y1b, l, y2, r, Equal.trans(List<&1, T.FS>, y1b, y1, l, sb, ly1), ly2),
        Equal.trans(List<&1, Array<F32>>, List.append(&1, Array<F32>, T.fpar(e, T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), T.fpar(e, T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm)), List.append(&1, Array<F32>, fmap(h, dm, l), fmap(h, dm, r)), fmap(h, dm, List.append(&1, T.FS, l, r)), app2(Array<F32>, T.fpar(e, T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), fmap(h, dm, l), T.fpar(e, T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm), fmap(h, dm, r), q1, q2), Equal.sym(List<&1, Array<F32>>, fmap(h, dm, List.append(&1, T.FS, l, r)), List.append(&1, Array<F32>, fmap(h, dm, l), fmap(h, dm, r)), bb))}

def m1b(-e: Nat, -l: List<&1, T.FS>, -r: List<&1, T.FS>, +n: Nat, +h: Nat, +dm: T.Dm, -hh1: T.Halves<T.FS>, s1: {hh1 == T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}) : T.Halves<T.FS>}, cat1: {T.hcat(T.FS, hh1) == l : List<&1, T.FS>}, -hh2: T.Halves<T.FS>, s2: {hh2 == T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}) : T.Halves<T.FS>}, cat2: {T.hcat(T.FS, hh2) == r : List<&1, T.FS>}, r1: MR<e, hh1, TA.half(n), h, dm>, r2: MR<e, hh2, Nat.sub(n, TA.half(n)), h, dm>) -> MR<1n+e, T.Halves{l, r}, n, h, dm>:
  match r1 r2:
    case MR{y1, sy1, f1} MR{y2, sy2, f2}:
      m1c(e, l, r, n, h, dm, hh1, s1, cat1, hh2, s2, cat2, y1, sy1, f1, y2, sy2, f2, map_app(y1, h, dm, y2))

def m1a(-e: Nat, -l: List<&1, T.FS>, -r: List<&1, T.FS>, +n: Nat, +h: Nat, +dm: T.Dm, c1: CGR<TA.half(TA.half(n)), l, Nil{}>, c2: CGR<TA.half(Nat.sub(n, TA.half(n))), r, Nil{}>, k1: @g: T.Halves<T.FS> -> MR<e, g, TA.half(n), h, dm>, k2: @g: T.Halves<T.FS> -> MR<e, g, Nat.sub(n, TA.half(n)), h, dm>) -> MR<1n+e, T.Halves{l, r}, n, h, dm>:
  match c1 c2:
    case CGR{hh1, s1, cat1} CGR{hh2, s2, cat2}:
      m1b(e, l, r, n, h, dm, hh1, s1, cat1, hh2, s2, cat2, k1(hh1), k2(hh2))

def tree(d: Nat, gs: T.Halves<T.FS>, +n: Nat, +h: Nat, +dm: T.Dm) -> MR<d, gs, n, h, dm>:
  match d gs:
    case 0n T.Halves{l, r}:
      m0a(l, r, n, h, dm, l1(l, h, dm, Nil{}))
    case 1n++e T.Halves{l, r}:
      m1a(e, l, r, n, h, dm, cg(TA.half(TA.half(n)), l, Nil{}), cg(TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), g1 => tree(e, g1, TA.half(n), h, dm), g2 => tree(e, g2, Nat.sub(n, TA.half(n)), h, dm))

# the law: the tree gives what fleaf, the loop over the sequences one after another, gives
def par_fin(-d: Nat, -gs: T.Halves<T.FS>, -n: Nat, +h: Nat, +dm: T.Dm, -ys: List<&1, T.FS>, +sy: {ys == T.hcat(T.FS, gs) : List<&1, T.FS>}, f: {T.fpar(d, gs, n, h, dm) == fmap(h, dm, T.hcat(T.FS, gs)) : List<&1, Array<F32>>}, r: L1R<h, dm, ys, Nil{}>) -> {T.fpar(d, gs, n, h, dm) == T.fleaf(T.hcat(T.FS, gs), h, dm, Nil{}) : List<&1, Array<F32>>}:
  match r:
    case L1R{ys2, s2, fl}:
      Equal.trans(List<&1, Array<F32>>, T.fpar(d, gs, n, h, dm), fmap(h, dm, T.hcat(T.FS, gs)), T.fleaf(T.hcat(T.FS, gs), h, dm, Nil{}), f,
        Equal.sym(List<&1, Array<F32>>, T.fleaf(T.hcat(T.FS, gs), h, dm, Nil{}), fmap(h, dm, T.hcat(T.FS, gs)),
          Equal.trans(List<&1, Array<F32>>, T.fleaf(T.hcat(T.FS, gs), h, dm, Nil{}), T.fleaf(ys, h, dm, Nil{}), fmap(h, dm, T.hcat(T.FS, gs)), Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => T.fleaf(z, h, dm, Nil{}), T.hcat(T.FS, gs), ys, Equal.sym(List<&1, T.FS>, ys, T.hcat(T.FS, gs), sy)),
            Equal.trans(List<&1, Array<F32>>, T.fleaf(ys, h, dm, Nil{}), fmap(h, dm, ys), fmap(h, dm, T.hcat(T.FS, gs)), fl, Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => fmap(h, dm, z), ys, T.hcat(T.FS, gs), sy)))))

def par_mid(-d: Nat, -gs: T.Halves<T.FS>, -n: Nat, +h: Nat, +dm: T.Dm, r: MR<d, gs, n, h, dm>) -> {T.fpar(d, gs, n, h, dm) == T.fleaf(T.hcat(T.FS, gs), h, dm, Nil{}) : List<&1, Array<F32>>}:
  match r:
    case MR{ys, sy, f}:
      par_fin(d, gs, n, h, dm, ys, sy, f, l1(ys, h, dm, Nil{}))

def ffmap(+h: Nat, +dm: T.Dm, xs: List<&1, T.FS>) -> List<&1, Array<F32>>:
  match xs:
    case Nil{}:
      Nil{}
    case Con{x, t}:
      T.fs_o(T.fheads_full(h, 0n, dm, x)) <> ffmap(h, dm, t)

# ---- fleaf (the code's loop with an accumulator) is the map pushed onto the accumulator ----

type L1RF<-h: Nat, -dm: T.Dm, -xs: List<&1, T.FS>, -acc: List<&1, Array<F32>>> is Type:
  L1RF{ys: List<&1, T.FS>, same: {ys == xs : List<&1, T.FS>}, fact: {T.fleaf_full(xs, h, dm, acc) == List.reverse.go(&1, Array<F32>, acc, ffmap(h, dm, xs)) : List<&1, Array<F32>>}}

def lf_con(x: T.FS, -t: List<&1, T.FS>, +h: Nat, +dm: T.Dm, -acc: List<&1, Array<F32>>, r: L1RF<h, dm, t, T.fs_o(T.fheads_full(h, 0n, dm, x)) <> acc>) -> L1RF<h, dm, x <> t, acc>:
  match r:
    case L1RF{ys, same, fact}:
      L1RF{x <> ys, Equal.cong(List<&1, T.FS>, List<&1, T.FS>, z => x <> z, ys, t, same), fact}

def lf1(xs: List<&1, T.FS>, +h: Nat, +dm: T.Dm, -acc: List<&1, Array<F32>>) -> L1RF<h, dm, xs, acc>:
  match xs:
    case Nil{}:
      L1RF{Nil{}, {==}, {==}}
    case Con{x, t}:
      lf_con(x, t, h, dm, acc, lf1(t, h, dm, T.fs_o(T.fheads_full(h, 0n, dm, x)) <> acc))

# ---- the map of two lists appended is the two maps appended ----

type MARF<-h: Nat, -dm: T.Dm, -a: List<&1, T.FS>, -b: List<&1, T.FS>> is Type:
  MARF{ys: List<&1, T.FS>, same: {ys == a : List<&1, T.FS>}, fact: {ffmap(h, dm, List.append(&1, T.FS, a, b)) == List.append(&1, Array<F32>, ffmap(h, dm, a), ffmap(h, dm, b)) : List<&1, Array<F32>>}}

def ma_conf(x: T.FS, -t: List<&1, T.FS>, +h: Nat, +dm: T.Dm, -b: List<&1, T.FS>, r: MARF<h, dm, t, b>) -> MARF<h, dm, x <> t, b>:
  match r:
    case MARF{ys, same, fact}:
      MARF{x <> ys, Equal.cong(List<&1, T.FS>, List<&1, T.FS>, z => x <> z, ys, t, same), Equal.cong(List<&1, Array<F32>>, List<&1, Array<F32>>, z => T.fs_o(T.fheads_full(h, 0n, dm, x)) <> z, ffmap(h, dm, List.append(&1, T.FS, t, b)), List.append(&1, Array<F32>, ffmap(h, dm, t), ffmap(h, dm, b)), fact)}

def map_appf(a: List<&1, T.FS>, +h: Nat, +dm: T.Dm, -b: List<&1, T.FS>) -> MARF<h, dm, a, b>:
  match a:
    case Nil{}:
      MARF{Nil{}, {==}, {==}}
    case Con{x, t}:
      ma_conf(x, t, h, dm, b, map_appf(t, h, dm, b))

# ---- a reversed onto b, then c appended: a reversed onto b ++ c ----

type MRF<-d: Nat, -gs: T.Halves<T.FS>, -n: Nat, -h: Nat, -dm: T.Dm> is Type:
  MRF{ys: List<&1, T.FS>, same: {ys == T.hcat(T.FS, gs) : List<&1, T.FS>}, fact: {T.fpar_full(d, gs, n, h, dm) == ffmap(h, dm, T.hcat(T.FS, gs)) : List<&1, Array<F32>>}}

# depth 0: the two leaves' loops, appended
def fm0c(-l: List<&1, T.FS>, -r: List<&1, T.FS>, -n: Nat, +h: Nat, +dm: T.Dm, -l1y: List<&1, T.FS>, +sl: {l1y == l : List<&1, T.FS>}, fl: {T.fleaf_full(l, h, dm, Nil{}) == ffmap(h, dm, l) : List<&1, Array<F32>>}, r1: List<&1, T.FS>, sr: {r1 == r : List<&1, T.FS>}, fr: {T.fleaf_full(r, h, dm, Nil{}) == ffmap(h, dm, r) : List<&1, Array<F32>>}, c: MARF<h, dm, l1y, r>) -> MRF<0n, T.Halves{l, r}, n, h, dm>:
  match c:
    case MARF{l2, s2, fa}:
      MRF{List.append(&1, T.FS, l2, r1), app2(T.FS, l2, l, r1, r, Equal.trans(List<&1, T.FS>, l2, l1y, l, s2, sl), sr),
        Equal.trans(List<&1, Array<F32>>, List.append(&1, Array<F32>, T.fleaf_full(l, h, dm, Nil{}), T.fleaf_full(r, h, dm, Nil{})), List.append(&1, Array<F32>, ffmap(h, dm, l), ffmap(h, dm, r)), ffmap(h, dm, List.append(&1, T.FS, l, r)), app2(Array<F32>, T.fleaf_full(l, h, dm, Nil{}), ffmap(h, dm, l), T.fleaf_full(r, h, dm, Nil{}), ffmap(h, dm, r), fl, fr),
          Equal.sym(List<&1, Array<F32>>, ffmap(h, dm, List.append(&1, T.FS, l, r)), List.append(&1, Array<F32>, ffmap(h, dm, l), ffmap(h, dm, r)),
            Equal.trans(List<&1, Array<F32>>, ffmap(h, dm, List.append(&1, T.FS, l, r)), ffmap(h, dm, List.append(&1, T.FS, l1y, r)), List.append(&1, Array<F32>, ffmap(h, dm, l), ffmap(h, dm, r)), Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => ffmap(h, dm, List.append(&1, T.FS, z, r)), l, l1y, Equal.sym(List<&1, T.FS>, l1y, l, sl)),
              Equal.trans(List<&1, Array<F32>>, ffmap(h, dm, List.append(&1, T.FS, l1y, r)), List.append(&1, Array<F32>, ffmap(h, dm, l1y), ffmap(h, dm, r)), List.append(&1, Array<F32>, ffmap(h, dm, l), ffmap(h, dm, r)), fa, Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => List.append(&1, Array<F32>, ffmap(h, dm, z), ffmap(h, dm, r)), l1y, l, sl)))))}

def fm0b(-l: List<&1, T.FS>, -r: List<&1, T.FS>, -n: Nat, +h: Nat, +dm: T.Dm, l1y: List<&1, T.FS>, +sl: {l1y == l : List<&1, T.FS>}, fl: {T.fleaf_full(l, h, dm, Nil{}) == ffmap(h, dm, l) : List<&1, Array<F32>>}, b: L1RF<h, dm, r, Nil{}>) -> MRF<0n, T.Halves{l, r}, n, h, dm>:
  match b:
    case L1RF{r1, sr, fr}:
      fm0c(l, r, n, h, dm, l1y, sl, fl, r1, sr, fr, map_appf(l1y, h, dm, r))

def fm0a(-l: List<&1, T.FS>, r: List<&1, T.FS>, -n: Nat, +h: Nat, +dm: T.Dm, a: L1RF<h, dm, l, Nil{}>) -> MRF<0n, T.Halves{l, r}, n, h, dm>:
  match a:
    case L1RF{l1y, sl, fl}:
      fm0b(l, r, n, h, dm, l1y, sl, fl, lf1(r, h, dm, Nil{}))

# depth 1 + e: each half cut in two and its treef (the closures run main at depth e), then the two maps appended
def fm1c(-e: Nat, -l: List<&1, T.FS>, -r: List<&1, T.FS>, +n: Nat, +h: Nat, +dm: T.Dm, -hh1: T.Halves<T.FS>, s1: {hh1 == T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}) : T.Halves<T.FS>}, +cat1: {T.hcat(T.FS, hh1) == l : List<&1, T.FS>}, -hh2: T.Halves<T.FS>, s2: {hh2 == T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}) : T.Halves<T.FS>}, +cat2: {T.hcat(T.FS, hh2) == r : List<&1, T.FS>}, -y1: List<&1, T.FS>, sy1: {y1 == T.hcat(T.FS, hh1) : List<&1, T.FS>}, f1: {T.fpar_full(e, hh1, TA.half(n), h, dm) == ffmap(h, dm, T.hcat(T.FS, hh1)) : List<&1, Array<F32>>}, y2: List<&1, T.FS>, sy2: {y2 == T.hcat(T.FS, hh2) : List<&1, T.FS>}, f2: {T.fpar_full(e, hh2, Nat.sub(n, TA.half(n)), h, dm) == ffmap(h, dm, T.hcat(T.FS, hh2)) : List<&1, Array<F32>>}, ma: MARF<h, dm, y1, y2>) -> MRF<1n+e, T.Halves{l, r}, n, h, dm>:
  match ma:
    case MARF{y1b, sb, fa}:
      +ly1 = Equal.trans(List<&1, T.FS>, y1, T.hcat(T.FS, hh1), l, sy1, cat1)
      +ly2 = Equal.trans(List<&1, T.FS>, y2, T.hcat(T.FS, hh2), r, sy2, cat2)
      +q1 = Equal.trans(List<&1, Array<F32>>, T.fpar_full(e, T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), T.fpar_full(e, hh1, TA.half(n), h, dm), ffmap(h, dm, l), Equal.cong(T.Halves<T.FS>, List<&1, Array<F32>>, z => T.fpar_full(e, z, TA.half(n), h, dm), T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}), hh1, Equal.sym(T.Halves<T.FS>, hh1, T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}), s1)), Equal.trans(List<&1, Array<F32>>, T.fpar_full(e, hh1, TA.half(n), h, dm), ffmap(h, dm, T.hcat(T.FS, hh1)), ffmap(h, dm, l), f1, Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => ffmap(h, dm, z), T.hcat(T.FS, hh1), l, cat1)))
      +q2 = Equal.trans(List<&1, Array<F32>>, T.fpar_full(e, T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm), T.fpar_full(e, hh2, Nat.sub(n, TA.half(n)), h, dm), ffmap(h, dm, r), Equal.cong(T.Halves<T.FS>, List<&1, Array<F32>>, z => T.fpar_full(e, z, Nat.sub(n, TA.half(n)), h, dm), T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), hh2, Equal.sym(T.Halves<T.FS>, hh2, T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), s2)), Equal.trans(List<&1, Array<F32>>, T.fpar_full(e, hh2, Nat.sub(n, TA.half(n)), h, dm), ffmap(h, dm, T.hcat(T.FS, hh2)), ffmap(h, dm, r), f2, Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => ffmap(h, dm, z), T.hcat(T.FS, hh2), r, cat2)))
      +bb = Equal.trans(List<&1, Array<F32>>, ffmap(h, dm, List.append(&1, T.FS, l, r)), ffmap(h, dm, List.append(&1, T.FS, y1, y2)), List.append(&1, Array<F32>, ffmap(h, dm, l), ffmap(h, dm, r)), Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => ffmap(h, dm, z), List.append(&1, T.FS, l, r), List.append(&1, T.FS, y1, y2), app2(T.FS, l, y1, r, y2, Equal.sym(List<&1, T.FS>, y1, l, ly1), Equal.sym(List<&1, T.FS>, y2, r, ly2))), Equal.trans(List<&1, Array<F32>>, ffmap(h, dm, List.append(&1, T.FS, y1, y2)), List.append(&1, Array<F32>, ffmap(h, dm, y1), ffmap(h, dm, y2)), List.append(&1, Array<F32>, ffmap(h, dm, l), ffmap(h, dm, r)), fa, app2(Array<F32>, ffmap(h, dm, y1), ffmap(h, dm, l), ffmap(h, dm, y2), ffmap(h, dm, r), Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => ffmap(h, dm, z), y1, l, ly1), Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => ffmap(h, dm, z), y2, r, ly2))))
      MRF{List.append(&1, T.FS, y1b, y2), app2(T.FS, y1b, l, y2, r, Equal.trans(List<&1, T.FS>, y1b, y1, l, sb, ly1), ly2),
        Equal.trans(List<&1, Array<F32>>, List.append(&1, Array<F32>, T.fpar_full(e, T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), T.fpar_full(e, T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm)), List.append(&1, Array<F32>, ffmap(h, dm, l), ffmap(h, dm, r)), ffmap(h, dm, List.append(&1, T.FS, l, r)), app2(Array<F32>, T.fpar_full(e, T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), ffmap(h, dm, l), T.fpar_full(e, T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm), ffmap(h, dm, r), q1, q2), Equal.sym(List<&1, Array<F32>>, ffmap(h, dm, List.append(&1, T.FS, l, r)), List.append(&1, Array<F32>, ffmap(h, dm, l), ffmap(h, dm, r)), bb))}

def fm1b(-e: Nat, -l: List<&1, T.FS>, -r: List<&1, T.FS>, +n: Nat, +h: Nat, +dm: T.Dm, -hh1: T.Halves<T.FS>, s1: {hh1 == T.cut(T.FS, TA.half(TA.half(n)), l, Nil{}) : T.Halves<T.FS>}, cat1: {T.hcat(T.FS, hh1) == l : List<&1, T.FS>}, -hh2: T.Halves<T.FS>, s2: {hh2 == T.cut(T.FS, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}) : T.Halves<T.FS>}, cat2: {T.hcat(T.FS, hh2) == r : List<&1, T.FS>}, r1: MRF<e, hh1, TA.half(n), h, dm>, r2: MRF<e, hh2, Nat.sub(n, TA.half(n)), h, dm>) -> MRF<1n+e, T.Halves{l, r}, n, h, dm>:
  match r1 r2:
    case MRF{y1, sy1, f1} MRF{y2, sy2, f2}:
      fm1c(e, l, r, n, h, dm, hh1, s1, cat1, hh2, s2, cat2, y1, sy1, f1, y2, sy2, f2, map_appf(y1, h, dm, y2))

def fm1a(-e: Nat, -l: List<&1, T.FS>, -r: List<&1, T.FS>, +n: Nat, +h: Nat, +dm: T.Dm, c1: CGR<TA.half(TA.half(n)), l, Nil{}>, c2: CGR<TA.half(Nat.sub(n, TA.half(n))), r, Nil{}>, k1: @g: T.Halves<T.FS> -> MRF<e, g, TA.half(n), h, dm>, k2: @g: T.Halves<T.FS> -> MRF<e, g, Nat.sub(n, TA.half(n)), h, dm>) -> MRF<1n+e, T.Halves{l, r}, n, h, dm>:
  match c1 c2:
    case CGR{hh1, s1, cat1} CGR{hh2, s2, cat2}:
      fm1b(e, l, r, n, h, dm, hh1, s1, cat1, hh2, s2, cat2, k1(hh1), k2(hh2))

def treef(d: Nat, gs: T.Halves<T.FS>, +n: Nat, +h: Nat, +dm: T.Dm) -> MRF<d, gs, n, h, dm>:
  match d gs:
    case 0n T.Halves{l, r}:
      fm0a(l, r, n, h, dm, lf1(l, h, dm, Nil{}))
    case 1n++e T.Halves{l, r}:
      fm1a(e, l, r, n, h, dm, cg(TA.half(TA.half(n)), l, Nil{}), cg(TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), g1 => treef(e, g1, TA.half(n), h, dm), g2 => treef(e, g2, Nat.sub(n, TA.half(n)), h, dm))

# the law: the treef gives what fleaf, the loop over the sequences one after another, gives
def par_fin_f(-d: Nat, -gs: T.Halves<T.FS>, -n: Nat, +h: Nat, +dm: T.Dm, -ys: List<&1, T.FS>, +sy: {ys == T.hcat(T.FS, gs) : List<&1, T.FS>}, f: {T.fpar_full(d, gs, n, h, dm) == ffmap(h, dm, T.hcat(T.FS, gs)) : List<&1, Array<F32>>}, r: L1RF<h, dm, ys, Nil{}>) -> {T.fpar_full(d, gs, n, h, dm) == T.fleaf_full(T.hcat(T.FS, gs), h, dm, Nil{}) : List<&1, Array<F32>>}:
  match r:
    case L1RF{ys2, s2, fl}:
      Equal.trans(List<&1, Array<F32>>, T.fpar_full(d, gs, n, h, dm), ffmap(h, dm, T.hcat(T.FS, gs)), T.fleaf_full(T.hcat(T.FS, gs), h, dm, Nil{}), f,
        Equal.sym(List<&1, Array<F32>>, T.fleaf_full(T.hcat(T.FS, gs), h, dm, Nil{}), ffmap(h, dm, T.hcat(T.FS, gs)),
          Equal.trans(List<&1, Array<F32>>, T.fleaf_full(T.hcat(T.FS, gs), h, dm, Nil{}), T.fleaf_full(ys, h, dm, Nil{}), ffmap(h, dm, T.hcat(T.FS, gs)), Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => T.fleaf_full(z, h, dm, Nil{}), T.hcat(T.FS, gs), ys, Equal.sym(List<&1, T.FS>, ys, T.hcat(T.FS, gs), sy)),
            Equal.trans(List<&1, Array<F32>>, T.fleaf_full(ys, h, dm, Nil{}), ffmap(h, dm, ys), ffmap(h, dm, T.hcat(T.FS, gs)), fl, Equal.cong(List<&1, T.FS>, List<&1, Array<F32>>, z => ffmap(h, dm, z), ys, T.hcat(T.FS, gs), sy)))))

def par_mid_f(-d: Nat, -gs: T.Halves<T.FS>, -n: Nat, +h: Nat, +dm: T.Dm, r: MRF<d, gs, n, h, dm>) -> {T.fpar_full(d, gs, n, h, dm) == T.fleaf_full(T.hcat(T.FS, gs), h, dm, Nil{}) : List<&1, Array<F32>>}:
  match r:
    case MRF{ys, sy, f}:
      par_fin_f(d, gs, n, h, dm, ys, sy, f, lf1(ys, h, dm, Nil{}))

# PROOF (attn_par_fwd_full): attn_par_fwd's proof for the full-visible leaf; the depth induction, cut and append
# lemmas are the same, and cg (which is about cut and hcat, not about a leaf) is shared with it.
def Laws.attn_par_fwd_full(d, gs, n, h, dm):
  par_mid_f(d, gs, n, h, dm, treef(d, gs, n, h, dm))

# PROOF (attn_par_fwd): by induction on the depth, each fact handing its list back (the lists hold arrays, so each is
# used once): a leaf pair is fleaf twice, and fleaf is the map pushed onto its accumulator (l1); the map of two lists
# appended is the two maps appended (map_app); cut's halves, appended, are the list it cut (cg); a deeper tree is two
# trees on cut's halves (the closures).
def Laws.attn_par_fwd(d, gs, n, h, dm):
  par_mid(d, gs, n, h, dm, tree(d, gs, n, h, dm))

# ---- the sequential map the b_tree is compared with: f(x) = fs_o(fheads(h, 0, dm, x)) for each x, in order ----

def b_fmap(+h: Nat, +dm: T.Dm, xs: List<&1, T.BG>) -> List<&1, T.DB>:
  match xs:
    case Nil{}:
      Nil{}
    case Con{x, t}:
      T.db_of(T.bgroups(h, 0n, dm, x)) <> b_fmap(h, dm, t)

# ---- fleaf (the code's loop with an accumulator) is the map pushed onto the accumulator ----

type b_L1R<-h: Nat, -dm: T.Dm, -xs: List<&1, T.BG>, -acc: List<&1, T.DB>> is Type:
  b_L1R{ys: List<&1, T.BG>, same: {ys == xs : List<&1, T.BG>}, fact: {T.bleaf(xs, h, dm, acc) == List.reverse.go(&1, T.DB, acc, b_fmap(h, dm, xs)) : List<&1, T.DB>}}

def b_l1_con(x: T.BG, -t: List<&1, T.BG>, +h: Nat, +dm: T.Dm, -acc: List<&1, T.DB>, r: b_L1R<h, dm, t, T.db_of(T.bgroups(h, 0n, dm, x)) <> acc>) -> b_L1R<h, dm, x <> t, acc>:
  match r:
    case b_L1R{ys, same, fact}:
      b_L1R{x <> ys, Equal.cong(List<&1, T.BG>, List<&1, T.BG>, z => x <> z, ys, t, same), fact}

def b_l1(xs: List<&1, T.BG>, +h: Nat, +dm: T.Dm, -acc: List<&1, T.DB>) -> b_L1R<h, dm, xs, acc>:
  match xs:
    case Nil{}:
      b_L1R{Nil{}, {==}, {==}}
    case Con{x, t}:
      b_l1_con(x, t, h, dm, acc, b_l1(t, h, dm, T.db_of(T.bgroups(h, 0n, dm, x)) <> acc))

# ---- the map of two lists appended is the two maps appended ----

type b_MAR<-h: Nat, -dm: T.Dm, -a: List<&1, T.BG>, -b: List<&1, T.BG>> is Type:
  b_MAR{ys: List<&1, T.BG>, same: {ys == a : List<&1, T.BG>}, fact: {b_fmap(h, dm, List.append(&1, T.BG, a, b)) == List.append(&1, T.DB, b_fmap(h, dm, a), b_fmap(h, dm, b)) : List<&1, T.DB>}}

def b_ma_con(x: T.BG, -t: List<&1, T.BG>, +h: Nat, +dm: T.Dm, -b: List<&1, T.BG>, r: b_MAR<h, dm, t, b>) -> b_MAR<h, dm, x <> t, b>:
  match r:
    case b_MAR{ys, same, fact}:
      b_MAR{x <> ys, Equal.cong(List<&1, T.BG>, List<&1, T.BG>, z => x <> z, ys, t, same), Equal.cong(List<&1, T.DB>, List<&1, T.DB>, z => T.db_of(T.bgroups(h, 0n, dm, x)) <> z, b_fmap(h, dm, List.append(&1, T.BG, t, b)), List.append(&1, T.DB, b_fmap(h, dm, t), b_fmap(h, dm, b)), fact)}

def b_map_app(a: List<&1, T.BG>, +h: Nat, +dm: T.Dm, -b: List<&1, T.BG>) -> b_MAR<h, dm, a, b>:
  match a:
    case Nil{}:
      b_MAR{Nil{}, {==}, {==}}
    case Con{x, t}:
      b_ma_con(x, t, h, dm, b, b_map_app(t, h, dm, b))

# ---- a reversed onto b, then c appended: a reversed onto b ++ c ----

type b_GAR<-a: List<&1, T.BG>, -b: List<&1, T.BG>, -c: List<&1, T.BG>> is Type:
  b_GAR{ys: List<&1, T.BG>, same: {ys == a : List<&1, T.BG>}, fact: {List.append(&1, T.BG, List.reverse.go(&1, T.BG, a, b), c) == List.reverse.go(&1, T.BG, a, List.append(&1, T.BG, b, c)) : List<&1, T.BG>}}

def b_ga_con(x: T.BG, -t: List<&1, T.BG>, -b: List<&1, T.BG>, -c: List<&1, T.BG>, r: b_GAR<t, x <> b, c>) -> b_GAR<x <> t, b, c>:
  match r:
    case b_GAR{ys, same, fact}:
      b_GAR{x <> ys, Equal.cong(List<&1, T.BG>, List<&1, T.BG>, z => x <> z, ys, t, same), fact}

def b_go_app(a: List<&1, T.BG>, -b: List<&1, T.BG>, -c: List<&1, T.BG>) -> b_GAR<a, b, c>:
  match a:
    case Nil{}:
      b_GAR{Nil{}, {==}, {==}}
    case Con{x, t}:
      b_ga_con(x, t, b, c, b_go_app(t, x <> b, c))

# ---- cut gives two halves that, appended, are acc reversed onto xs ----

type b_CGR<-k: Nat, -xs: List<&1, T.BG>, -acc: List<&1, T.BG>> is Type:
  b_CGR{hh: T.Halves<T.BG>, same: {hh == T.cut(T.BG, k, xs, acc) : T.Halves<T.BG>}, cat: {T.hcat(T.BG, hh) == List.reverse.go(&1, T.BG, acc, xs) : List<&1, T.BG>}}

def b_cg_base(-k: Nat, xs: List<&1, T.BG>, -acc: List<&1, T.BG>, e: {T.cut(T.BG, k, xs, acc) == T.Halves{List.reverse(&1, T.BG, acc), xs} : T.Halves<T.BG>}, r: b_GAR<acc, Nil{}, xs>) -> b_CGR<k, xs, acc>:
  match r:
    case b_GAR{ys, +same, fact}:
      b_CGR{T.Halves{List.reverse(&1, T.BG, ys), xs},
        Equal.trans(T.Halves<T.BG>, T.Halves{List.reverse(&1, T.BG, ys), xs}, T.Halves{List.reverse(&1, T.BG, acc), xs}, T.cut(T.BG, k, xs, acc), Equal.cong(List<&1, T.BG>, T.Halves<T.BG>, z => T.Halves{List.reverse(&1, T.BG, z), xs}, ys, acc, same), Equal.sym(T.Halves<T.BG>, T.cut(T.BG, k, xs, acc), T.Halves{List.reverse(&1, T.BG, acc), xs}, e)),
        Equal.trans(List<&1, T.BG>, List.append(&1, T.BG, List.reverse.go(&1, T.BG, ys, Nil{}), xs), List.append(&1, T.BG, List.reverse.go(&1, T.BG, acc, Nil{}), xs), List.reverse.go(&1, T.BG, acc, xs), Equal.cong(List<&1, T.BG>, List<&1, T.BG>, z => List.append(&1, T.BG, List.reverse.go(&1, T.BG, z, Nil{}), xs), ys, acc, same), fact)}

def b_cg_con(-m: Nat, -x: T.BG, -t: List<&1, T.BG>, -acc: List<&1, T.BG>, r: b_CGR<m, t, x <> acc>) -> b_CGR<1n+m, x <> t, acc>:
  match r:
    case b_CGR{hh, same, cat}:
      b_CGR{hh, same, cat}

def b_cg(k: Nat, xs: List<&1, T.BG>, acc: List<&1, T.BG>) -> b_CGR<k, xs, acc>:
  match k xs:
    case 1n+m Con{x, t}:
      b_cg_con(m, x, t, acc, b_cg(m, t, x <> acc))
    case 0n ys:
      b_cg_base(0n, ys, acc, {==}, b_go_app(acc, Nil{}, ys))
    case 1n+m Nil{}:
      b_cg_base(1n+m, Nil{}, acc, {==}, b_go_app(acc, Nil{}, Nil{}))

# ---- the b_tree: fpar at depth d on two halves is the map of the halves appended ----

type b_MR<-d: Nat, -gs: T.Halves<T.BG>, -n: Nat, -h: Nat, -dm: T.Dm> is Type:
  b_MR{ys: List<&1, T.BG>, same: {ys == T.hcat(T.BG, gs) : List<&1, T.BG>}, fact: {T.bpar(d, gs, n, h, dm) == b_fmap(h, dm, T.hcat(T.BG, gs)) : List<&1, T.DB>}}

# depth 0: the two leaves' loops, appended
def b_m0c(-l: List<&1, T.BG>, -r: List<&1, T.BG>, -n: Nat, +h: Nat, +dm: T.Dm, -l1y: List<&1, T.BG>, +sl: {l1y == l : List<&1, T.BG>}, fl: {T.bleaf(l, h, dm, Nil{}) == b_fmap(h, dm, l) : List<&1, T.DB>}, r1: List<&1, T.BG>, sr: {r1 == r : List<&1, T.BG>}, fr: {T.bleaf(r, h, dm, Nil{}) == b_fmap(h, dm, r) : List<&1, T.DB>}, c: b_MAR<h, dm, l1y, r>) -> b_MR<0n, T.Halves{l, r}, n, h, dm>:
  match c:
    case b_MAR{l2, s2, fa}:
      b_MR{List.append(&1, T.BG, l2, r1), app2(T.BG, l2, l, r1, r, Equal.trans(List<&1, T.BG>, l2, l1y, l, s2, sl), sr),
        Equal.trans(List<&1, T.DB>, List.append(&1, T.DB, T.bleaf(l, h, dm, Nil{}), T.bleaf(r, h, dm, Nil{})), List.append(&1, T.DB, b_fmap(h, dm, l), b_fmap(h, dm, r)), b_fmap(h, dm, List.append(&1, T.BG, l, r)), app2(T.DB, T.bleaf(l, h, dm, Nil{}), b_fmap(h, dm, l), T.bleaf(r, h, dm, Nil{}), b_fmap(h, dm, r), fl, fr),
          Equal.sym(List<&1, T.DB>, b_fmap(h, dm, List.append(&1, T.BG, l, r)), List.append(&1, T.DB, b_fmap(h, dm, l), b_fmap(h, dm, r)),
            Equal.trans(List<&1, T.DB>, b_fmap(h, dm, List.append(&1, T.BG, l, r)), b_fmap(h, dm, List.append(&1, T.BG, l1y, r)), List.append(&1, T.DB, b_fmap(h, dm, l), b_fmap(h, dm, r)), Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_fmap(h, dm, List.append(&1, T.BG, z, r)), l, l1y, Equal.sym(List<&1, T.BG>, l1y, l, sl)),
              Equal.trans(List<&1, T.DB>, b_fmap(h, dm, List.append(&1, T.BG, l1y, r)), List.append(&1, T.DB, b_fmap(h, dm, l1y), b_fmap(h, dm, r)), List.append(&1, T.DB, b_fmap(h, dm, l), b_fmap(h, dm, r)), fa, Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => List.append(&1, T.DB, b_fmap(h, dm, z), b_fmap(h, dm, r)), l1y, l, sl)))))}

def b_m0b(-l: List<&1, T.BG>, -r: List<&1, T.BG>, -n: Nat, +h: Nat, +dm: T.Dm, l1y: List<&1, T.BG>, +sl: {l1y == l : List<&1, T.BG>}, fl: {T.bleaf(l, h, dm, Nil{}) == b_fmap(h, dm, l) : List<&1, T.DB>}, b: b_L1R<h, dm, r, Nil{}>) -> b_MR<0n, T.Halves{l, r}, n, h, dm>:
  match b:
    case b_L1R{r1, sr, fr}:
      b_m0c(l, r, n, h, dm, l1y, sl, fl, r1, sr, fr, b_map_app(l1y, h, dm, r))

def b_m0a(-l: List<&1, T.BG>, r: List<&1, T.BG>, -n: Nat, +h: Nat, +dm: T.Dm, a: b_L1R<h, dm, l, Nil{}>) -> b_MR<0n, T.Halves{l, r}, n, h, dm>:
  match a:
    case b_L1R{l1y, sl, fl}:
      b_m0b(l, r, n, h, dm, l1y, sl, fl, b_l1(r, h, dm, Nil{}))

# depth 1 + e: each half cut in two and its b_tree (the closures run main at depth e), then the two maps appended
def b_m1c(-e: Nat, -l: List<&1, T.BG>, -r: List<&1, T.BG>, +n: Nat, +h: Nat, +dm: T.Dm, -hh1: T.Halves<T.BG>, s1: {hh1 == T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}) : T.Halves<T.BG>}, +cat1: {T.hcat(T.BG, hh1) == l : List<&1, T.BG>}, -hh2: T.Halves<T.BG>, s2: {hh2 == T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}) : T.Halves<T.BG>}, +cat2: {T.hcat(T.BG, hh2) == r : List<&1, T.BG>}, -y1: List<&1, T.BG>, sy1: {y1 == T.hcat(T.BG, hh1) : List<&1, T.BG>}, f1: {T.bpar(e, hh1, TA.half(n), h, dm) == b_fmap(h, dm, T.hcat(T.BG, hh1)) : List<&1, T.DB>}, y2: List<&1, T.BG>, sy2: {y2 == T.hcat(T.BG, hh2) : List<&1, T.BG>}, f2: {T.bpar(e, hh2, Nat.sub(n, TA.half(n)), h, dm) == b_fmap(h, dm, T.hcat(T.BG, hh2)) : List<&1, T.DB>}, ma: b_MAR<h, dm, y1, y2>) -> b_MR<1n+e, T.Halves{l, r}, n, h, dm>:
  match ma:
    case b_MAR{y1b, sb, fa}:
      +ly1 = Equal.trans(List<&1, T.BG>, y1, T.hcat(T.BG, hh1), l, sy1, cat1)
      +ly2 = Equal.trans(List<&1, T.BG>, y2, T.hcat(T.BG, hh2), r, sy2, cat2)
      +q1 = Equal.trans(List<&1, T.DB>, T.bpar(e, T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), T.bpar(e, hh1, TA.half(n), h, dm), b_fmap(h, dm, l), Equal.cong(T.Halves<T.BG>, List<&1, T.DB>, z => T.bpar(e, z, TA.half(n), h, dm), T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}), hh1, Equal.sym(T.Halves<T.BG>, hh1, T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}), s1)), Equal.trans(List<&1, T.DB>, T.bpar(e, hh1, TA.half(n), h, dm), b_fmap(h, dm, T.hcat(T.BG, hh1)), b_fmap(h, dm, l), f1, Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_fmap(h, dm, z), T.hcat(T.BG, hh1), l, cat1)))
      +q2 = Equal.trans(List<&1, T.DB>, T.bpar(e, T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm), T.bpar(e, hh2, Nat.sub(n, TA.half(n)), h, dm), b_fmap(h, dm, r), Equal.cong(T.Halves<T.BG>, List<&1, T.DB>, z => T.bpar(e, z, Nat.sub(n, TA.half(n)), h, dm), T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), hh2, Equal.sym(T.Halves<T.BG>, hh2, T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), s2)), Equal.trans(List<&1, T.DB>, T.bpar(e, hh2, Nat.sub(n, TA.half(n)), h, dm), b_fmap(h, dm, T.hcat(T.BG, hh2)), b_fmap(h, dm, r), f2, Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_fmap(h, dm, z), T.hcat(T.BG, hh2), r, cat2)))
      +bb = Equal.trans(List<&1, T.DB>, b_fmap(h, dm, List.append(&1, T.BG, l, r)), b_fmap(h, dm, List.append(&1, T.BG, y1, y2)), List.append(&1, T.DB, b_fmap(h, dm, l), b_fmap(h, dm, r)), Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_fmap(h, dm, z), List.append(&1, T.BG, l, r), List.append(&1, T.BG, y1, y2), app2(T.BG, l, y1, r, y2, Equal.sym(List<&1, T.BG>, y1, l, ly1), Equal.sym(List<&1, T.BG>, y2, r, ly2))), Equal.trans(List<&1, T.DB>, b_fmap(h, dm, List.append(&1, T.BG, y1, y2)), List.append(&1, T.DB, b_fmap(h, dm, y1), b_fmap(h, dm, y2)), List.append(&1, T.DB, b_fmap(h, dm, l), b_fmap(h, dm, r)), fa, app2(T.DB, b_fmap(h, dm, y1), b_fmap(h, dm, l), b_fmap(h, dm, y2), b_fmap(h, dm, r), Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_fmap(h, dm, z), y1, l, ly1), Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_fmap(h, dm, z), y2, r, ly2))))
      b_MR{List.append(&1, T.BG, y1b, y2), app2(T.BG, y1b, l, y2, r, Equal.trans(List<&1, T.BG>, y1b, y1, l, sb, ly1), ly2),
        Equal.trans(List<&1, T.DB>, List.append(&1, T.DB, T.bpar(e, T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), T.bpar(e, T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm)), List.append(&1, T.DB, b_fmap(h, dm, l), b_fmap(h, dm, r)), b_fmap(h, dm, List.append(&1, T.BG, l, r)), app2(T.DB, T.bpar(e, T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), b_fmap(h, dm, l), T.bpar(e, T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm), b_fmap(h, dm, r), q1, q2), Equal.sym(List<&1, T.DB>, b_fmap(h, dm, List.append(&1, T.BG, l, r)), List.append(&1, T.DB, b_fmap(h, dm, l), b_fmap(h, dm, r)), bb))}

def b_m1b(-e: Nat, -l: List<&1, T.BG>, -r: List<&1, T.BG>, +n: Nat, +h: Nat, +dm: T.Dm, -hh1: T.Halves<T.BG>, s1: {hh1 == T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}) : T.Halves<T.BG>}, cat1: {T.hcat(T.BG, hh1) == l : List<&1, T.BG>}, -hh2: T.Halves<T.BG>, s2: {hh2 == T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}) : T.Halves<T.BG>}, cat2: {T.hcat(T.BG, hh2) == r : List<&1, T.BG>}, r1: b_MR<e, hh1, TA.half(n), h, dm>, r2: b_MR<e, hh2, Nat.sub(n, TA.half(n)), h, dm>) -> b_MR<1n+e, T.Halves{l, r}, n, h, dm>:
  match r1 r2:
    case b_MR{y1, sy1, f1} b_MR{y2, sy2, f2}:
      b_m1c(e, l, r, n, h, dm, hh1, s1, cat1, hh2, s2, cat2, y1, sy1, f1, y2, sy2, f2, b_map_app(y1, h, dm, y2))

def b_m1a(-e: Nat, -l: List<&1, T.BG>, -r: List<&1, T.BG>, +n: Nat, +h: Nat, +dm: T.Dm, c1: b_CGR<TA.half(TA.half(n)), l, Nil{}>, c2: b_CGR<TA.half(Nat.sub(n, TA.half(n))), r, Nil{}>, k1: @g: T.Halves<T.BG> -> b_MR<e, g, TA.half(n), h, dm>, k2: @g: T.Halves<T.BG> -> b_MR<e, g, Nat.sub(n, TA.half(n)), h, dm>) -> b_MR<1n+e, T.Halves{l, r}, n, h, dm>:
  match c1 c2:
    case b_CGR{hh1, s1, cat1} b_CGR{hh2, s2, cat2}:
      b_m1b(e, l, r, n, h, dm, hh1, s1, cat1, hh2, s2, cat2, k1(hh1), k2(hh2))

def b_tree(d: Nat, gs: T.Halves<T.BG>, +n: Nat, +h: Nat, +dm: T.Dm) -> b_MR<d, gs, n, h, dm>:
  match d gs:
    case 0n T.Halves{l, r}:
      b_m0a(l, r, n, h, dm, b_l1(l, h, dm, Nil{}))
    case 1n++e T.Halves{l, r}:
      b_m1a(e, l, r, n, h, dm, b_cg(TA.half(TA.half(n)), l, Nil{}), b_cg(TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), g1 => b_tree(e, g1, TA.half(n), h, dm), g2 => b_tree(e, g2, Nat.sub(n, TA.half(n)), h, dm))

# the law: the b_tree gives what fleaf, the loop over the sequences one after another, gives
def b_par_fin(-d: Nat, -gs: T.Halves<T.BG>, -n: Nat, +h: Nat, +dm: T.Dm, -ys: List<&1, T.BG>, +sy: {ys == T.hcat(T.BG, gs) : List<&1, T.BG>}, f: {T.bpar(d, gs, n, h, dm) == b_fmap(h, dm, T.hcat(T.BG, gs)) : List<&1, T.DB>}, r: b_L1R<h, dm, ys, Nil{}>) -> {T.bpar(d, gs, n, h, dm) == T.bleaf(T.hcat(T.BG, gs), h, dm, Nil{}) : List<&1, T.DB>}:
  match r:
    case b_L1R{ys2, s2, fl}:
      Equal.trans(List<&1, T.DB>, T.bpar(d, gs, n, h, dm), b_fmap(h, dm, T.hcat(T.BG, gs)), T.bleaf(T.hcat(T.BG, gs), h, dm, Nil{}), f,
        Equal.sym(List<&1, T.DB>, T.bleaf(T.hcat(T.BG, gs), h, dm, Nil{}), b_fmap(h, dm, T.hcat(T.BG, gs)),
          Equal.trans(List<&1, T.DB>, T.bleaf(T.hcat(T.BG, gs), h, dm, Nil{}), T.bleaf(ys, h, dm, Nil{}), b_fmap(h, dm, T.hcat(T.BG, gs)), Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => T.bleaf(z, h, dm, Nil{}), T.hcat(T.BG, gs), ys, Equal.sym(List<&1, T.BG>, ys, T.hcat(T.BG, gs), sy)),
            Equal.trans(List<&1, T.DB>, T.bleaf(ys, h, dm, Nil{}), b_fmap(h, dm, ys), b_fmap(h, dm, T.hcat(T.BG, gs)), fl, Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_fmap(h, dm, z), ys, T.hcat(T.BG, gs), sy)))))

def b_par_mid(-d: Nat, -gs: T.Halves<T.BG>, -n: Nat, +h: Nat, +dm: T.Dm, r: b_MR<d, gs, n, h, dm>) -> {T.bpar(d, gs, n, h, dm) == T.bleaf(T.hcat(T.BG, gs), h, dm, Nil{}) : List<&1, T.DB>}:
  match r:
    case b_MR{ys, sy, f}:
      b_par_fin(d, gs, n, h, dm, ys, sy, f, b_l1(ys, h, dm, Nil{}))

def b_ffmap(+h: Nat, +dm: T.Dm, xs: List<&1, T.BG>) -> List<&1, T.DB>:
  match xs:
    case Nil{}:
      Nil{}
    case Con{x, t}:
      T.db_of(T.bgroups_full(h, 0n, dm, x)) <> b_ffmap(h, dm, t)

# ---- fleaf (the code's loop with an accumulator) is the map pushed onto the accumulator ----

type b_L1RF<-h: Nat, -dm: T.Dm, -xs: List<&1, T.BG>, -acc: List<&1, T.DB>> is Type:
  b_L1RF{ys: List<&1, T.BG>, same: {ys == xs : List<&1, T.BG>}, fact: {T.bleaf_full(xs, h, dm, acc) == List.reverse.go(&1, T.DB, acc, b_ffmap(h, dm, xs)) : List<&1, T.DB>}}

def b_lf_con(x: T.BG, -t: List<&1, T.BG>, +h: Nat, +dm: T.Dm, -acc: List<&1, T.DB>, r: b_L1RF<h, dm, t, T.db_of(T.bgroups_full(h, 0n, dm, x)) <> acc>) -> b_L1RF<h, dm, x <> t, acc>:
  match r:
    case b_L1RF{ys, same, fact}:
      b_L1RF{x <> ys, Equal.cong(List<&1, T.BG>, List<&1, T.BG>, z => x <> z, ys, t, same), fact}

def b_lf1(xs: List<&1, T.BG>, +h: Nat, +dm: T.Dm, -acc: List<&1, T.DB>) -> b_L1RF<h, dm, xs, acc>:
  match xs:
    case Nil{}:
      b_L1RF{Nil{}, {==}, {==}}
    case Con{x, t}:
      b_lf_con(x, t, h, dm, acc, b_lf1(t, h, dm, T.db_of(T.bgroups_full(h, 0n, dm, x)) <> acc))

# ---- the map of two lists appended is the two maps appended ----

type b_MARF<-h: Nat, -dm: T.Dm, -a: List<&1, T.BG>, -b: List<&1, T.BG>> is Type:
  b_MARF{ys: List<&1, T.BG>, same: {ys == a : List<&1, T.BG>}, fact: {b_ffmap(h, dm, List.append(&1, T.BG, a, b)) == List.append(&1, T.DB, b_ffmap(h, dm, a), b_ffmap(h, dm, b)) : List<&1, T.DB>}}

def b_ma_conf(x: T.BG, -t: List<&1, T.BG>, +h: Nat, +dm: T.Dm, -b: List<&1, T.BG>, r: b_MARF<h, dm, t, b>) -> b_MARF<h, dm, x <> t, b>:
  match r:
    case b_MARF{ys, same, fact}:
      b_MARF{x <> ys, Equal.cong(List<&1, T.BG>, List<&1, T.BG>, z => x <> z, ys, t, same), Equal.cong(List<&1, T.DB>, List<&1, T.DB>, z => T.db_of(T.bgroups_full(h, 0n, dm, x)) <> z, b_ffmap(h, dm, List.append(&1, T.BG, t, b)), List.append(&1, T.DB, b_ffmap(h, dm, t), b_ffmap(h, dm, b)), fact)}

def b_map_appf(a: List<&1, T.BG>, +h: Nat, +dm: T.Dm, -b: List<&1, T.BG>) -> b_MARF<h, dm, a, b>:
  match a:
    case Nil{}:
      b_MARF{Nil{}, {==}, {==}}
    case Con{x, t}:
      b_ma_conf(x, t, h, dm, b, b_map_appf(t, h, dm, b))

# ---- a reversed onto b, then c appended: a reversed onto b ++ c ----

type b_MRF<-d: Nat, -gs: T.Halves<T.BG>, -n: Nat, -h: Nat, -dm: T.Dm> is Type:
  b_MRF{ys: List<&1, T.BG>, same: {ys == T.hcat(T.BG, gs) : List<&1, T.BG>}, fact: {T.bpar_full(d, gs, n, h, dm) == b_ffmap(h, dm, T.hcat(T.BG, gs)) : List<&1, T.DB>}}

# depth 0: the two leaves' loops, appended
def b_fm0c(-l: List<&1, T.BG>, -r: List<&1, T.BG>, -n: Nat, +h: Nat, +dm: T.Dm, -l1y: List<&1, T.BG>, +sl: {l1y == l : List<&1, T.BG>}, fl: {T.bleaf_full(l, h, dm, Nil{}) == b_ffmap(h, dm, l) : List<&1, T.DB>}, r1: List<&1, T.BG>, sr: {r1 == r : List<&1, T.BG>}, fr: {T.bleaf_full(r, h, dm, Nil{}) == b_ffmap(h, dm, r) : List<&1, T.DB>}, c: b_MARF<h, dm, l1y, r>) -> b_MRF<0n, T.Halves{l, r}, n, h, dm>:
  match c:
    case b_MARF{l2, s2, fa}:
      b_MRF{List.append(&1, T.BG, l2, r1), app2(T.BG, l2, l, r1, r, Equal.trans(List<&1, T.BG>, l2, l1y, l, s2, sl), sr),
        Equal.trans(List<&1, T.DB>, List.append(&1, T.DB, T.bleaf_full(l, h, dm, Nil{}), T.bleaf_full(r, h, dm, Nil{})), List.append(&1, T.DB, b_ffmap(h, dm, l), b_ffmap(h, dm, r)), b_ffmap(h, dm, List.append(&1, T.BG, l, r)), app2(T.DB, T.bleaf_full(l, h, dm, Nil{}), b_ffmap(h, dm, l), T.bleaf_full(r, h, dm, Nil{}), b_ffmap(h, dm, r), fl, fr),
          Equal.sym(List<&1, T.DB>, b_ffmap(h, dm, List.append(&1, T.BG, l, r)), List.append(&1, T.DB, b_ffmap(h, dm, l), b_ffmap(h, dm, r)),
            Equal.trans(List<&1, T.DB>, b_ffmap(h, dm, List.append(&1, T.BG, l, r)), b_ffmap(h, dm, List.append(&1, T.BG, l1y, r)), List.append(&1, T.DB, b_ffmap(h, dm, l), b_ffmap(h, dm, r)), Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_ffmap(h, dm, List.append(&1, T.BG, z, r)), l, l1y, Equal.sym(List<&1, T.BG>, l1y, l, sl)),
              Equal.trans(List<&1, T.DB>, b_ffmap(h, dm, List.append(&1, T.BG, l1y, r)), List.append(&1, T.DB, b_ffmap(h, dm, l1y), b_ffmap(h, dm, r)), List.append(&1, T.DB, b_ffmap(h, dm, l), b_ffmap(h, dm, r)), fa, Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => List.append(&1, T.DB, b_ffmap(h, dm, z), b_ffmap(h, dm, r)), l1y, l, sl)))))}

def b_fm0b(-l: List<&1, T.BG>, -r: List<&1, T.BG>, -n: Nat, +h: Nat, +dm: T.Dm, l1y: List<&1, T.BG>, +sl: {l1y == l : List<&1, T.BG>}, fl: {T.bleaf_full(l, h, dm, Nil{}) == b_ffmap(h, dm, l) : List<&1, T.DB>}, b: b_L1RF<h, dm, r, Nil{}>) -> b_MRF<0n, T.Halves{l, r}, n, h, dm>:
  match b:
    case b_L1RF{r1, sr, fr}:
      b_fm0c(l, r, n, h, dm, l1y, sl, fl, r1, sr, fr, b_map_appf(l1y, h, dm, r))

def b_fm0a(-l: List<&1, T.BG>, r: List<&1, T.BG>, -n: Nat, +h: Nat, +dm: T.Dm, a: b_L1RF<h, dm, l, Nil{}>) -> b_MRF<0n, T.Halves{l, r}, n, h, dm>:
  match a:
    case b_L1RF{l1y, sl, fl}:
      b_fm0b(l, r, n, h, dm, l1y, sl, fl, b_lf1(r, h, dm, Nil{}))

# depth 1 + e: each half cut in two and its b_treef (the closures run main at depth e), then the two maps appended
def b_fm1c(-e: Nat, -l: List<&1, T.BG>, -r: List<&1, T.BG>, +n: Nat, +h: Nat, +dm: T.Dm, -hh1: T.Halves<T.BG>, s1: {hh1 == T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}) : T.Halves<T.BG>}, +cat1: {T.hcat(T.BG, hh1) == l : List<&1, T.BG>}, -hh2: T.Halves<T.BG>, s2: {hh2 == T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}) : T.Halves<T.BG>}, +cat2: {T.hcat(T.BG, hh2) == r : List<&1, T.BG>}, -y1: List<&1, T.BG>, sy1: {y1 == T.hcat(T.BG, hh1) : List<&1, T.BG>}, f1: {T.bpar_full(e, hh1, TA.half(n), h, dm) == b_ffmap(h, dm, T.hcat(T.BG, hh1)) : List<&1, T.DB>}, y2: List<&1, T.BG>, sy2: {y2 == T.hcat(T.BG, hh2) : List<&1, T.BG>}, f2: {T.bpar_full(e, hh2, Nat.sub(n, TA.half(n)), h, dm) == b_ffmap(h, dm, T.hcat(T.BG, hh2)) : List<&1, T.DB>}, ma: b_MARF<h, dm, y1, y2>) -> b_MRF<1n+e, T.Halves{l, r}, n, h, dm>:
  match ma:
    case b_MARF{y1b, sb, fa}:
      +ly1 = Equal.trans(List<&1, T.BG>, y1, T.hcat(T.BG, hh1), l, sy1, cat1)
      +ly2 = Equal.trans(List<&1, T.BG>, y2, T.hcat(T.BG, hh2), r, sy2, cat2)
      +q1 = Equal.trans(List<&1, T.DB>, T.bpar_full(e, T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), T.bpar_full(e, hh1, TA.half(n), h, dm), b_ffmap(h, dm, l), Equal.cong(T.Halves<T.BG>, List<&1, T.DB>, z => T.bpar_full(e, z, TA.half(n), h, dm), T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}), hh1, Equal.sym(T.Halves<T.BG>, hh1, T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}), s1)), Equal.trans(List<&1, T.DB>, T.bpar_full(e, hh1, TA.half(n), h, dm), b_ffmap(h, dm, T.hcat(T.BG, hh1)), b_ffmap(h, dm, l), f1, Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_ffmap(h, dm, z), T.hcat(T.BG, hh1), l, cat1)))
      +q2 = Equal.trans(List<&1, T.DB>, T.bpar_full(e, T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm), T.bpar_full(e, hh2, Nat.sub(n, TA.half(n)), h, dm), b_ffmap(h, dm, r), Equal.cong(T.Halves<T.BG>, List<&1, T.DB>, z => T.bpar_full(e, z, Nat.sub(n, TA.half(n)), h, dm), T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), hh2, Equal.sym(T.Halves<T.BG>, hh2, T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), s2)), Equal.trans(List<&1, T.DB>, T.bpar_full(e, hh2, Nat.sub(n, TA.half(n)), h, dm), b_ffmap(h, dm, T.hcat(T.BG, hh2)), b_ffmap(h, dm, r), f2, Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_ffmap(h, dm, z), T.hcat(T.BG, hh2), r, cat2)))
      +bb = Equal.trans(List<&1, T.DB>, b_ffmap(h, dm, List.append(&1, T.BG, l, r)), b_ffmap(h, dm, List.append(&1, T.BG, y1, y2)), List.append(&1, T.DB, b_ffmap(h, dm, l), b_ffmap(h, dm, r)), Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_ffmap(h, dm, z), List.append(&1, T.BG, l, r), List.append(&1, T.BG, y1, y2), app2(T.BG, l, y1, r, y2, Equal.sym(List<&1, T.BG>, y1, l, ly1), Equal.sym(List<&1, T.BG>, y2, r, ly2))), Equal.trans(List<&1, T.DB>, b_ffmap(h, dm, List.append(&1, T.BG, y1, y2)), List.append(&1, T.DB, b_ffmap(h, dm, y1), b_ffmap(h, dm, y2)), List.append(&1, T.DB, b_ffmap(h, dm, l), b_ffmap(h, dm, r)), fa, app2(T.DB, b_ffmap(h, dm, y1), b_ffmap(h, dm, l), b_ffmap(h, dm, y2), b_ffmap(h, dm, r), Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_ffmap(h, dm, z), y1, l, ly1), Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_ffmap(h, dm, z), y2, r, ly2))))
      b_MRF{List.append(&1, T.BG, y1b, y2), app2(T.BG, y1b, l, y2, r, Equal.trans(List<&1, T.BG>, y1b, y1, l, sb, ly1), ly2),
        Equal.trans(List<&1, T.DB>, List.append(&1, T.DB, T.bpar_full(e, T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), T.bpar_full(e, T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm)), List.append(&1, T.DB, b_ffmap(h, dm, l), b_ffmap(h, dm, r)), b_ffmap(h, dm, List.append(&1, T.BG, l, r)), app2(T.DB, T.bpar_full(e, T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}), TA.half(n), h, dm), b_ffmap(h, dm, l), T.bpar_full(e, T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), Nat.sub(n, TA.half(n)), h, dm), b_ffmap(h, dm, r), q1, q2), Equal.sym(List<&1, T.DB>, b_ffmap(h, dm, List.append(&1, T.BG, l, r)), List.append(&1, T.DB, b_ffmap(h, dm, l), b_ffmap(h, dm, r)), bb))}

def b_fm1b(-e: Nat, -l: List<&1, T.BG>, -r: List<&1, T.BG>, +n: Nat, +h: Nat, +dm: T.Dm, -hh1: T.Halves<T.BG>, s1: {hh1 == T.cut(T.BG, TA.half(TA.half(n)), l, Nil{}) : T.Halves<T.BG>}, cat1: {T.hcat(T.BG, hh1) == l : List<&1, T.BG>}, -hh2: T.Halves<T.BG>, s2: {hh2 == T.cut(T.BG, TA.half(Nat.sub(n, TA.half(n))), r, Nil{}) : T.Halves<T.BG>}, cat2: {T.hcat(T.BG, hh2) == r : List<&1, T.BG>}, r1: b_MRF<e, hh1, TA.half(n), h, dm>, r2: b_MRF<e, hh2, Nat.sub(n, TA.half(n)), h, dm>) -> b_MRF<1n+e, T.Halves{l, r}, n, h, dm>:
  match r1 r2:
    case b_MRF{y1, sy1, f1} b_MRF{y2, sy2, f2}:
      b_fm1c(e, l, r, n, h, dm, hh1, s1, cat1, hh2, s2, cat2, y1, sy1, f1, y2, sy2, f2, b_map_appf(y1, h, dm, y2))

def b_fm1a(-e: Nat, -l: List<&1, T.BG>, -r: List<&1, T.BG>, +n: Nat, +h: Nat, +dm: T.Dm, c1: b_CGR<TA.half(TA.half(n)), l, Nil{}>, c2: b_CGR<TA.half(Nat.sub(n, TA.half(n))), r, Nil{}>, k1: @g: T.Halves<T.BG> -> b_MRF<e, g, TA.half(n), h, dm>, k2: @g: T.Halves<T.BG> -> b_MRF<e, g, Nat.sub(n, TA.half(n)), h, dm>) -> b_MRF<1n+e, T.Halves{l, r}, n, h, dm>:
  match c1 c2:
    case b_CGR{hh1, s1, cat1} b_CGR{hh2, s2, cat2}:
      b_fm1b(e, l, r, n, h, dm, hh1, s1, cat1, hh2, s2, cat2, k1(hh1), k2(hh2))

def b_treef(d: Nat, gs: T.Halves<T.BG>, +n: Nat, +h: Nat, +dm: T.Dm) -> b_MRF<d, gs, n, h, dm>:
  match d gs:
    case 0n T.Halves{l, r}:
      b_fm0a(l, r, n, h, dm, b_lf1(l, h, dm, Nil{}))
    case 1n++e T.Halves{l, r}:
      b_fm1a(e, l, r, n, h, dm, b_cg(TA.half(TA.half(n)), l, Nil{}), b_cg(TA.half(Nat.sub(n, TA.half(n))), r, Nil{}), g1 => b_treef(e, g1, TA.half(n), h, dm), g2 => b_treef(e, g2, Nat.sub(n, TA.half(n)), h, dm))

# the law: the b_treef gives what fleaf, the loop over the sequences one after another, gives
def b_par_fin_f(-d: Nat, -gs: T.Halves<T.BG>, -n: Nat, +h: Nat, +dm: T.Dm, -ys: List<&1, T.BG>, +sy: {ys == T.hcat(T.BG, gs) : List<&1, T.BG>}, f: {T.bpar_full(d, gs, n, h, dm) == b_ffmap(h, dm, T.hcat(T.BG, gs)) : List<&1, T.DB>}, r: b_L1RF<h, dm, ys, Nil{}>) -> {T.bpar_full(d, gs, n, h, dm) == T.bleaf_full(T.hcat(T.BG, gs), h, dm, Nil{}) : List<&1, T.DB>}:
  match r:
    case b_L1RF{ys2, s2, fl}:
      Equal.trans(List<&1, T.DB>, T.bpar_full(d, gs, n, h, dm), b_ffmap(h, dm, T.hcat(T.BG, gs)), T.bleaf_full(T.hcat(T.BG, gs), h, dm, Nil{}), f,
        Equal.sym(List<&1, T.DB>, T.bleaf_full(T.hcat(T.BG, gs), h, dm, Nil{}), b_ffmap(h, dm, T.hcat(T.BG, gs)),
          Equal.trans(List<&1, T.DB>, T.bleaf_full(T.hcat(T.BG, gs), h, dm, Nil{}), T.bleaf_full(ys, h, dm, Nil{}), b_ffmap(h, dm, T.hcat(T.BG, gs)), Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => T.bleaf_full(z, h, dm, Nil{}), T.hcat(T.BG, gs), ys, Equal.sym(List<&1, T.BG>, ys, T.hcat(T.BG, gs), sy)),
            Equal.trans(List<&1, T.DB>, T.bleaf_full(ys, h, dm, Nil{}), b_ffmap(h, dm, ys), b_ffmap(h, dm, T.hcat(T.BG, gs)), fl, Equal.cong(List<&1, T.BG>, List<&1, T.DB>, z => b_ffmap(h, dm, z), ys, T.hcat(T.BG, gs), sy)))))

def b_par_mid_f(-d: Nat, -gs: T.Halves<T.BG>, -n: Nat, +h: Nat, +dm: T.Dm, r: b_MRF<d, gs, n, h, dm>) -> {T.bpar_full(d, gs, n, h, dm) == T.bleaf_full(T.hcat(T.BG, gs), h, dm, Nil{}) : List<&1, T.DB>}:
  match r:
    case b_MRF{ys, sy, f}:
      b_par_fin_f(d, gs, n, h, dm, ys, sy, f, b_lf1(ys, h, dm, Nil{}))

# PROOF (attn_par_bwd_full): attn_par_bwd's proof for the full-visible leaf; b_cg (cut and hcat, no leaf) is shared.
def Laws.attn_par_bwd_full(d, gs, n, h, dm):
  b_par_mid_f(d, gs, n, h, dm, b_treef(d, gs, n, h, dm))

# PROOF (attn_par_bwd): attn_par_fwd's proof, for BG and bleaf.
def Laws.attn_par_bwd(d, gs, n, h, dm):
  b_par_mid(d, gs, n, h, dm, b_tree(d, gs, n, h, dm))

# =====================================================================================================
# Grouped-query heads (llama.bend's proof)
# =====================================================================================================

# one block of 1 + m numbers adds 1 to the quotient (Nat.divmod.go counts down the remainder from m)
def div_block(+m: Nat, -n: Nat, -d: Nat, -r: Nat) -> {Nat.divmod.go(Nat.add(1n+m, n), m, d, r) == Nat.divmod.go(n, Nat.add(m, r), 1n+d, 0n) : Nat & Nat}:
  match m:
    case 0n:
      {==}
    case 1n+p:
      %Equal.sym(Nat, 1n+Nat.add(p, r), Nat.add(p, 1n+r), NL.add_succ(p, r)) : {Nat.divmod.go(Nat.add(1n+p, n), p, d, 1n+r) == Nat.divmod.go(n, _, 1n+d, 0n) : Nat & Nat}
      div_block(p, n, d, 1n+r)

# j whole blocks of 1 + s numbers add j to the quotient
def div_blocks(+j: Nat, +s: Nat, +n: Nat, +d: Nat) -> {Nat.divmod.go(Nat.add(Nat.mul(j, 1n+s), n), s, d, 0n) == Nat.divmod.go(n, s, Nat.add(j, d), 0n) : Nat & Nat}:
  match j:
    case 0n:
      {==}
    case 1n+jp:
      %NL.add_assoc(1n+s, Nat.mul(jp, 1n+s), n) : {Nat.divmod.go(_, s, d, 0n) == Nat.divmod.go(n, s, Nat.add(1n+jp, d), 0n) : Nat & Nat}
      %Equal.sym(Nat & Nat, Nat.divmod.go(Nat.add(1n+s, Nat.add(Nat.mul(jp, 1n+s), n)), s, d, 0n), Nat.divmod.go(Nat.add(Nat.mul(jp, 1n+s), n), Nat.add(s, 0n), 1n+d, 0n), div_block(s, Nat.add(Nat.mul(jp, 1n+s), n), d, 0n)) : {_ == Nat.divmod.go(n, s, Nat.add(1n+jp, d), 0n) : Nat & Nat}
      %Equal.sym(Nat, Nat.add(s, 0n), s, NL.add_zero(s)) : {Nat.divmod.go(Nat.add(Nat.mul(jp, 1n+s), n), _, 1n+d, 0n) == Nat.divmod.go(n, s, Nat.add(1n+jp, d), 0n) : Nat & Nat}
      %Equal.sym(Nat, 1n+Nat.add(jp, d), Nat.add(jp, 1n+d), NL.add_succ(jp, d)) : {Nat.divmod.go(Nat.add(Nat.mul(jp, 1n+s), n), s, 1n+d, 0n) == Nat.divmod.go(n, s, _, 0n) : Nat & Nat}
      div_blocks(jp, s, n, 1n+d)

# fewer than 1 + s numbers after the last whole block leave the quotient alone
def div_rest(+i: Nat, -k: Nat, -d: Nat, -r: Nat) -> {Pair.fst(Nat, Nat, Nat.divmod.go(i, Nat.add(i, k), d, r)) == d : Nat}:
  match i:
    case 0n:
      {==}
    case 1n+p:
      div_rest(p, k, d, 1n+r)

# PROOF (gqa_head): Nat.div counts how many whole blocks of g numbers fit. j·g is j whole blocks (div_blocks), and
# i < g numbers after them do not complete another one (div_rest).
def Laws.gqa_head(j, i, k):
  %Equal.sym(Nat & Nat, Nat.divmod.go(Nat.add(Nat.mul(j, 1n+Nat.add(i, k)), i), Nat.add(i, k), 0n, 0n), Nat.divmod.go(i, Nat.add(i, k), Nat.add(j, 0n), 0n), div_blocks(j, Nat.add(i, k), i, 0n)) : {Pair.fst(Nat, Nat, _) == j : Nat}
  %NL.add_zero(j) : {Pair.fst(Nat, Nat, Nat.divmod.go(i, Nat.add(i, k), Nat.add(j, 0n), 0n)) == _ : Nat}
  div_rest(i, k, Nat.add(j, 0n), 0n)

# PROOF (kv_of_group): kv_of is Nat.div, so this is gqa_head.
def Laws.kv_of_group(j, i, k):
  Laws.gqa_head(j, i, k)

# PROOF (kv_cols): head_cols' key column is kv_of(head, g)·hd; kv_of of a head of group j is j (kv_of_group).
def Laws.kv_cols(t, hd, w, kvw, sc, j, i, k):
  Equal.cong(Nat, U32, n => U32.from_nat(Nat.mul(n, hd)), T.kv_of(Nat.add(Nat.mul(j, 1n+Nat.add(i, k)), i), 1n+Nat.add(i, k)), j, Laws.kv_of_group(j, i, k))

# =====================================================================================================
# Tensors: shapes
# =====================================================================================================

# a || b == b || a, and a && b == b && a: every case computes
def or_comm(+a: Bool, +b: Bool) -> {Bool.or(a, b) == Bool.or(b, a) : Bool}:
  match a b:
    case True{} True{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      {==}

def and_comm(+a: Bool, +b: Bool) -> {Bool.and(a, b) == Bool.and(b, a) : Bool}:
  match a b:
    case True{} True{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case False{} False{}:
      {==}

# equal operands give equal conjunctions and disjunctions
def and_cong(+p: Bool, +p2: Bool, +q: Bool, +q2: Bool, e: {p == p2 : Bool}, f: {q == q2 : Bool}) -> {Bool.and(p, q) == Bool.and(p2, q2) : Bool}:
  Equal.trans(Bool, Bool.and(p, q), Bool.and(p2, q), Bool.and(p2, q2), Equal.cong(Bool, Bool, x => Bool.and(x, q), p, p2, e), Equal.cong(Bool, Bool, x => Bool.and(p2, x), q, q2, f))

def or_cong(+p: Bool, +p2: Bool, +q: Bool, +q2: Bool, e: {p == p2 : Bool}, f: {q == q2 : Bool}) -> {Bool.or(p, q) == Bool.or(p2, q2) : Bool}:
  Equal.trans(Bool, Bool.or(p, q), Bool.or(p2, q), Bool.or(p2, q2), Equal.cong(Bool, Bool, x => Bool.or(x, q), p, p2, e), Equal.cong(Bool, Bool, x => Bool.or(p2, x), q, q2, f))

# one axis: bc_dim is written as pair(x, y) || pair(y, x), so swapping x and y only swaps the two sides of the ||
def bc_dim_sym(+x: Nat, +y: Nat, +z: Nat) -> {TT.bc_dim(x, y, z) == TT.bc_dim(y, x, z) : Bool}:
  or_comm(TT.bc_pair(x, y, z), TT.bc_pair(y, x, z))

# axis by axis: the same on each axis (bc_dim_sym), and by induction on the rest; shapes of different ranks are False
# either way round
def bc_eq_sym(a: List<&2, Nat>, b: List<&2, Nat>, o: List<&2, Nat>) -> {TT.bc_eq(a, b, o) == TT.bc_eq(b, a, o) : Bool}:
  match a b o:
    case Nil{} Nil{} Nil{}:
      {==}
    case Nil{} Nil{} Con{z, ro}:
      {==}
    case Nil{} Con{y, rb} Nil{}:
      {==}
    case Nil{} Con{y, rb} Con{z, ro}:
      {==}
    case Con{x, ra} Nil{} Nil{}:
      {==}
    case Con{x, ra} Nil{} Con{z, ro}:
      {==}
    case Con{x, ra} Con{y, rb} Nil{}:
      {==}
    case Con{+x, +ra} Con{+y, +rb} Con{+z, +ro}:
      and_cong(TT.bc_dim(x, y, z), TT.bc_dim(y, x, z), TT.bc_eq(ra, rb, ro), TT.bc_eq(rb, ra, ro), bc_dim_sym(x, y, z), bc_eq_sym(ra, rb, ro))

# the ranks: the same two comparisons and the same two equalities, in the other order
def bc_rank_sym(+la: Nat, +lb: Nat, +lo: Nat) -> {TT.bc_rank(la, lb, lo) == TT.bc_rank(lb, la, lo) : Bool}:
  and_cong(Bool.and(Nat.is_le(la, lo), Nat.is_le(lb, lo)), Bool.and(Nat.is_le(lb, lo), Nat.is_le(la, lo)), Bool.or(Nat.is_eq(la, lo), Nat.is_eq(lb, lo)), Bool.or(Nat.is_eq(lb, lo), Nat.is_eq(la, lo)),
    and_comm(Nat.is_le(la, lo), Nat.is_le(lb, lo)), or_comm(Nat.is_eq(la, lo), Nat.is_eq(lb, lo)))

def Laws.bc_sym(a, b, o):
  and_cong(TT.bc_rank(List.length(&2, Nat, a), List.length(&2, Nat, b), List.length(&2, Nat, o)), TT.bc_rank(List.length(&2, Nat, b), List.length(&2, Nat, a), List.length(&2, Nat, o)),
    TT.bc_eq(TT.pad(a, List.length(&2, Nat, o)), TT.pad(b, List.length(&2, Nat, o)), o), TT.bc_eq(TT.pad(b, List.length(&2, Nat, o)), TT.pad(a, List.length(&2, Nat, o)), o),
    bc_rank_sym(List.length(&2, Nat, a), List.length(&2, Nat, b), List.length(&2, Nat, o)), bc_eq_sym(TT.pad(a, List.length(&2, Nat, o)), TT.pad(b, List.length(&2, Nat, o)), o))

# h * (a * r) == a * (h * r): associativity, then commutativity of the first two factors, then associativity back
def mul_swap(+h: Nat, +a: Nat, +r: Nat) -> {Nat.mul(h, Nat.mul(a, r)) == Nat.mul(a, Nat.mul(h, r)) : Nat}:
  Equal.trans(Nat, Nat.mul(h, Nat.mul(a, r)), Nat.mul(Nat.mul(h, a), r), Nat.mul(a, Nat.mul(h, r)), NL.mul_assoc(h, a, r),
    Equal.trans(Nat, Nat.mul(Nat.mul(h, a), r), Nat.mul(Nat.mul(a, h), r), Nat.mul(a, Nat.mul(h, r)),
      Equal.cong(Nat, Nat, x => Nat.mul(x, r), Nat.mul(h, a), Nat.mul(a, h), NL.mul_comm(h, a)),
      Equal.sym(Nat, Nat.mul(a, Nat.mul(h, r)), Nat.mul(Nat.mul(a, h), r), NL.mul_assoc(a, h, r))))

# by induction on the shape and the axis: axis 0 computes; past it, the first size h stays in front on both sides, and
# mul_swap moves it past size(k)
def Laws.sum_numel(s, k):
  match s k:
    case Nil{} _:
      {==}
    case Con{h, t} 0n:
      {==}
    case Con{+h, +t} 1n+p:
      Equal.trans(Nat, Nat.mul(h, NL.product(t)), Nat.mul(h, Nat.mul(TT.at1(t, p), NL.product(TT.remove(t, p)))), Nat.mul(TT.at1(t, p), Nat.mul(h, NL.product(TT.remove(t, p)))),
        Equal.cong(Nat, Nat, x => Nat.mul(h, x), NL.product(t), Nat.mul(TT.at1(t, p), NL.product(TT.remove(t, p))), Laws.sum_numel(t, p)),
        mul_swap(h, TT.at1(t, p), NL.product(TT.remove(t, p))))

# =====================================================================================================
# Tensors: narrow, cat, of_mat, permute
# =====================================================================================================

# by induction: axis 0 is replaced and then taken out; past it, the first size stays in front on both sides
def Laws.narrow_rest(s, d, l):
  match s d:
    case Nil{} _:
      {==}
    case Con{h, t} 0n:
      {==}
    case Con{+h, +t} 1n+p:
      # bend-lint: disable-next bend-lint-rules/performance/unused_result -- the binder of Equal.cong's motive, used in its body not-expected-because: a law, never run
      Equal.cong(List<&2, Nat>, List<&2, Nat>, x => h <> x, TT.remove(TT.setd(t, p, l), p), TT.remove(t, p), Laws.narrow_rest(t, p, l))

# a shape with no axis d contradicts the premise (d < rank is False); axis 0 is l; past it, the induction
def Laws.narrow_axis(s, d, l, e):
  match s d:
    case Nil{} 0n:
      Empty.absurd({TT.at1(TT.setd([], 0n, l), 0n) == l : Nat}, false_true(Equal.sym(Bool, True{}, False{}, e)))
    case Nil{} 1n+p:
      Empty.absurd({TT.at1(TT.setd([], 1n+p, l), 1n+p) == l : Nat}, false_true(Equal.sym(Bool, True{}, False{}, e)))
    case Con{h, t} 0n:
      {==}
    case Con{h, +t} 1n+p:
      Laws.narrow_axis(t, p, l, e)

# axis 0: (x + y)·n == x·n + y·n (distributivity); past it, the induction and k·(a + b) == k·a + k·b
def Laws.cat_numel(s, d, x, y, e):
  match s d:
    case Nil{} 0n:
      Empty.absurd({TT.numel(TT.setd([], 0n, Nat.add(x, y))) == Nat.add(TT.numel(TT.setd([], 0n, x)), TT.numel(TT.setd([], 0n, y))) : Nat}, false_true(Equal.sym(Bool, True{}, False{}, e)))
    case Nil{} 1n+p:
      Empty.absurd({TT.numel(TT.setd([], 1n+p, Nat.add(x, y))) == Nat.add(TT.numel(TT.setd([], 1n+p, x)), TT.numel(TT.setd([], 1n+p, y))) : Nat}, false_true(Equal.sym(Bool, True{}, False{}, e)))
    case Con{h, +t} 0n:
      Equal.sym(Nat, Nat.add(Nat.mul(x, NL.product(t)), Nat.mul(y, NL.product(t))), Nat.mul(Nat.add(x, y), NL.product(t)), NL.mul_dist(x, y, NL.product(t)))
    case Con{+h, +t} 1n+p:
      Equal.trans(Nat, Nat.mul(h, NL.product(TT.setd(t, p, Nat.add(x, y)))), Nat.mul(h, Nat.add(NL.product(TT.setd(t, p, x)), NL.product(TT.setd(t, p, y)))), Nat.add(Nat.mul(h, NL.product(TT.setd(t, p, x))), Nat.mul(h, NL.product(TT.setd(t, p, y)))),
        Equal.cong(Nat, Nat, v => Nat.mul(h, v), NL.product(TT.setd(t, p, Nat.add(x, y))), Nat.add(NL.product(TT.setd(t, p, x)), NL.product(TT.setd(t, p, y))), Laws.cat_numel(t, p, x, y, e)),
        NL.mul_dist_l(h, NL.product(TT.setd(t, p, x)), NL.product(TT.setd(t, p, y))))

# r·(c·1) == r·c: c·1 == c
def Laws.mat_numel(r, c):
  Equal.cong(Nat, Nat, v => Nat.mul(r, v), Nat.mul(c, 1n), c, NL.mul_one_r(c))

# one axis of the result per entry of p
def Laws.permute_rank(s, p):
  match p:
    case Nil{}:
      {==}
    case Con{k, r}:
      Equal.cong(Nat, Nat, v => 1n+v, TT.rank(TT.permuted(s, r)), List.length(&2, Nat, r), Laws.permute_rank(s, r))

# =====================================================================================================
# The order of a row's additions (block_sum)
# =====================================================================================================

# one pass over 2k blocks of 2^p cells gives the k blocks of 2^(p+1) cells: the pass adds blocks 2j and 2j+1, the two
# halves bal puts under one node. Induction on k; add_succ turns k + (k + 1) into 2 + (k + k), and add_assoc moves the
# next pair's start from (lo + 2^p) + 2^p to lo + 2^(p+1)
def pass_pair(+p: Nat, +k: Nat, +lo: Nat) -> {Spec.spass(Spec.blocks(p, Nat.add(k, k), lo)) == Spec.blocks(1n+p, k, lo) : List<&2, Spec.Sum>}:
  match k:
    case 0n:
      {==}
    case 1n+j:
      +a = Spec.pw(p)
      +nx = Nat.add(Nat.add(lo, a), a)
      %NL.add_succ(j, j) : {Spec.spass(Spec.blocks(p, 1n+_, lo)) == Spec.blocks(1n+p, 1n+j, lo) : List<&2, Spec.Sum>}
      %Equal.sym(Nat, Nat.add(lo, Nat.add(a, a)), nx, NL.add_assoc(lo, a, a)) : {Spec.spass(Spec.blocks(p, 1n+1n+Nat.add(j, j), lo)) == Spec.SAdd{Spec.bal(p, lo), Spec.bal(p, Nat.add(lo, a))} <> Spec.blocks(1n+p, j, _) : List<&2, Spec.Sum>}
      %pass_pair(p, j, nx) : {Spec.spass(Spec.blocks(p, 1n+1n+Nat.add(j, j), lo)) == Spec.SAdd{Spec.bal(p, lo), Spec.bal(p, Nat.add(lo, a))} <> _ : List<&2, Spec.Sum>}
      {==}

# 2^(p+1) · k cells are 2^p · 2k: (a + a)·k == a·k + a·k == a·(k + k)
def cnt2(+p: Nat, +k: Nat) -> {Nat.mul(Spec.pw(1n+p), k) == Nat.mul(Spec.pw(p), Nat.add(k, k)) : Nat}:
  +a = Spec.pw(p)
  Equal.trans(Nat, Nat.mul(Nat.add(a, a), k), Nat.add(Nat.mul(a, k), Nat.mul(a, k)), Nat.mul(a, Nat.add(k, k)),
    Equal.sym(Nat, Nat.add(Nat.mul(a, k), Nat.mul(a, k)), Nat.mul(Nat.add(a, a), k), NL.mul_dist(a, a, k)),
    Equal.sym(Nat, Nat.mul(a, Nat.add(k, k)), Nat.add(Nat.mul(a, k), Nat.mul(a, k)), NL.mul_dist_l(a, k, k)))

# the first p passes over a row of 2^p · k cells leave its k blocks, each summed as bal sums it. Induction on p: p
# passes over 2^(p+1)·k cells (= 2^p·2k, cnt2) leave 2k blocks of 2^p, and one more pass pairs them (pass_pair)
def blocks_passes(+p: Nat, +k: Nat, +lo: Nat) -> {Spec.passes(p, Spec.blocks(0n, Nat.mul(Spec.pw(p), k), lo)) == Spec.blocks(p, k, lo) : List<&2, Spec.Sum>}:
  match p:
    case 0n:
      %NL.mul_one_l(k) : {Spec.blocks(0n, Nat.mul(1n, k), lo) == Spec.blocks(0n, _, lo) : List<&2, Spec.Sum>}
      {==}
    case 1n+q:
      +kk = Nat.add(k, k)
      %Equal.sym(Nat, Nat.mul(Spec.pw(1n+q), k), Nat.mul(Spec.pw(q), kk), cnt2(q, k)) : {Spec.spass(Spec.passes(q, Spec.blocks(0n, _, lo))) == Spec.blocks(1n+q, k, lo) : List<&2, Spec.Sum>}
      %Equal.sym(List<&2, Spec.Sum>, Spec.passes(q, Spec.blocks(0n, Nat.mul(Spec.pw(q), kk), lo)), Spec.blocks(q, kk, lo), blocks_passes(q, kk, lo)) : {Spec.spass(_) == Spec.blocks(1n+q, k, lo) : List<&2, Spec.Sum>}
      pass_pair(q, k, lo)

# r + p passes are p passes, then r more
def passes_add(r: Nat, +p: Nat, +xs: List<&2, Spec.Sum>) -> {Spec.passes(Nat.add(r, p), xs) == Spec.passes(r, Spec.passes(p, xs)) : List<&2, Spec.Sum>}:
  match r:
    case 0n:
      {==}
    case 1n+q:
      # bend-lint: disable-next bend-lint-rules/performance/unused_result -- the binder of Equal.cong's motive, used in its body not-expected-because: a law, never run
      Equal.cong(List<&2, Spec.Sum>, List<&2, Spec.Sum>, z => Spec.spass(z), Spec.passes(Nat.add(q, p), xs), Spec.passes(q, Spec.passes(p, xs)), passes_add(q, p, xs))

# block_sum: r + p passes over the row are r passes over what its first p passes leave (passes_add), which is its k
# blocks summed as bal sums them (blocks_passes)
def Laws.block_sum(p, k, r):
  +row = Spec.blocks(0n, Nat.mul(Spec.pw(p), k), 0n)
  Equal.trans(List<&2, Spec.Sum>, Spec.passes(Nat.add(r, p), row), Spec.passes(r, Spec.passes(p, row)), Spec.passes(r, Spec.blocks(p, k, 0n)),
    passes_add(r, p, row),
    Equal.cong(List<&2, Spec.Sum>, List<&2, Spec.Sum>, z => Spec.passes(r, z), Spec.passes(p, row), Spec.blocks(p, k, 0n), blocks_passes(p, k, 0n)))

# =====================================================================================================
# The step's guard (BendTorch #24)
# =====================================================================================================

# PROOF (guard_nomom .. guard_packed): case by case on the configuration, both sides compute. Where the kinds agree,
# U32.is_eq gives True, Bool.and(True, ok) is ok, and Opt.guard's own case is that same Opt.when; where they differ,
# Bool.and(False, ok) is False without reading ok, and Opt.when(False, ..) is the refused Opt Opt.guard's last cases give.
def Laws.guard_nomom(cfg, q1, q2):
  match cfg:
    case T.CSGD{lr}: {==}
    case T.CMomentum{lr, mu}: {==}
    case T.CAdam{lr, b1, b2, eps, wd, c1, c2}: {==}
    case T.CAdamW{lr, b1, b2, eps, wd, c1, c2}: {==}
    case T.CAdamWBF16{lr, b1, b2, eps, wd, c1, c2, v16}: {==}

def Laws.guard_onemom(P, cfg, q1, q2, m):
  match cfg:
    case T.CSGD{lr}: {==}
    case T.CMomentum{lr, mu}: {==}
    case T.CAdam{lr, b1, b2, eps, wd, c1, c2}: {==}
    case T.CAdamW{lr, b1, b2, eps, wd, c1, c2}: {==}
    case T.CAdamWBF16{lr, b1, b2, eps, wd, c1, c2, v16}: {==}

def Laws.guard_twomom(P, cfg, q1, q2, m, v):
  match cfg:
    case T.CSGD{lr}: {==}
    case T.CMomentum{lr, mu}: {==}
    case T.CAdam{lr, b1, b2, eps, wd, c1, c2}: {==}
    case T.CAdamW{lr, b1, b2, eps, wd, c1, c2}: {==}
    case T.CAdamWBF16{lr, b1, b2, eps, wd, c1, c2, v16}: {==}

def Laws.guard_packed(P, cfg, q1, q2, t):
  match cfg:
    case T.CSGD{lr}: {==}
    case T.CMomentum{lr, mu}: {==}
    case T.CAdam{lr, b1, b2, eps, wd, c1, c2}: {==}
    case T.CAdamW{lr, b1, b2, eps, wd, c1, c2}: {==}
    case T.CAdamWBF16{lr, b1, b2, eps, wd, c1, c2, v16}: {==}

def main() -> Unit:
  Unit{}

# =====================================================================================================
# Convolution's gather: the length of what im2col_n returns
# =====================================================================================================

# reverse.go keeps every cell: the accumulator is handed forward, so the two lengths add
def rev_go_len(xs: List<&2, F32>, +acc: List<&2, F32>) -> {List.length(&2, F32, List.reverse.go(&2, F32, xs, acc)) == Nat.add(List.length(&2, F32, xs), List.length(&2, F32, acc)) : Nat}:
  match xs:
    case Nil{}:
      {==}
    case Con{x, +xt}:
      Equal.trans(Nat, List.length(&2, F32, List.reverse.go(&2, F32, Con{x, xt}, acc)), Nat.add(List.length(&2, F32, xt), Nat.add(1n, List.length(&2, F32, acc))), Nat.add(Nat.add(1n, List.length(&2, F32, xt)), List.length(&2, F32, acc)),
        rev_go_len(xt, Con{x, acc}),
        Equal.trans(Nat, Nat.add(List.length(&2, F32, xt), Nat.add(1n, List.length(&2, F32, acc))), Nat.add(1n, Nat.add(List.length(&2, F32, xt), List.length(&2, F32, acc))), Nat.add(Nat.add(1n, List.length(&2, F32, xt)), List.length(&2, F32, acc)),
          Equal.sym(Nat, Nat.add(1n, Nat.add(List.length(&2, F32, xt), List.length(&2, F32, acc))), Nat.add(List.length(&2, F32, xt), Nat.add(1n, List.length(&2, F32, acc))), NL.add_succ(List.length(&2, F32, xt), List.length(&2, F32, acc))),
          Equal.sym(Nat, Nat.add(Nat.add(1n, List.length(&2, F32, xt)), List.length(&2, F32, acc)), Nat.add(1n, Nat.add(List.length(&2, F32, xt), List.length(&2, F32, acc))), NL.add_assoc(1n, List.length(&2, F32, xt), List.length(&2, F32, acc)))))

# reverse keeps the length
def rev_len(+xs: List<&2, F32>) -> {List.length(&2, F32, List.reverse(&2, F32, xs)) == List.length(&2, F32, xs) : Nat}:
  Equal.trans(Nat, List.length(&2, F32, List.reverse.go(&2, F32, xs, Nil{})), Nat.add(List.length(&2, F32, xs), 0n), List.length(&2, F32, xs),
    rev_go_len(xs, Nil{}),
    NL.add_zero(List.length(&2, F32, xs)))

# gather conses one number per step of its fuel, onto the accumulator it carries. The fuel is split as 0, 1 and 2 + rest:
# gather's own cases are 0, 1 and 1 + rest, and a symbolic 1 + rest does not tell 1 from 1 + rest, so the step is taken
# from 2 + rest, where the 1 + rest case is the only one that can match.
def gather_len(+left: Nat, +j: Nat, +n: Nat, +h: Nat, +w: Nat, +c: Nat, +k: Nat, +p: Nat, +s: Nat, +oh: Nat, +ow: Nat, +ckk: Nat, rc: Array<F32> & F32, +acc: List<&2, F32>) -> {List.length(&2, F32, T.gl_out(T.gather(left, j, n, h, w, c, k, p, s, oh, ow, ckk, rc, acc))) == Nat.add(left, List.length(&2, F32, acc)) : Nat}:
  match left rc:
    case 0n Tuple{d, v}:
      rev_len(acc)
    case 1n Tuple{d, v}:
      rev_len(Con{v, acc})
    case 2n+rest Tuple{d, +v}:
      Equal.trans(Nat, List.length(&2, F32, T.gl_out(T.gather(1n+rest, (j + 1n : Nat), n, h, w, c, k, p, s, oh, ow, ckk, T.p_rc(Bool.and(Nat.is_lt(Nat.div((j + 1n : Nat), ckk), Nat.mul(n, Nat.mul(oh, ow))), T.p_ok(Nat.mod((j + 1n : Nat), ckk), Nat.div(Nat.mod(Nat.div((j + 1n : Nat), ckk), Nat.mul(oh, ow)), ow), Nat.mod(Nat.mod(Nat.div((j + 1n : Nat), ckk), Nat.mul(oh, ow)), ow), h, w, k, p, s)), d, T.p_src(Nat.mod((j + 1n : Nat), ckk), Nat.div(Nat.div((j + 1n : Nat), ckk), Nat.mul(oh, ow)), Nat.div(Nat.mod(Nat.div((j + 1n : Nat), ckk), Nat.mul(oh, ow)), ow), Nat.mod(Nat.mod(Nat.div((j + 1n : Nat), ckk), Nat.mul(oh, ow)), ow), h, w, c, k, p, s)), Con{v, acc}))), Nat.add(1n+rest, Nat.add(1n, List.length(&2, F32, acc))), Nat.add(2n+rest, List.length(&2, F32, acc)),
        gather_len(1n+rest, (j + 1n : Nat), n, h, w, c, k, p, s, oh, ow, ckk, T.p_rc(Bool.and(Nat.is_lt(Nat.div((j + 1n : Nat), ckk), Nat.mul(n, Nat.mul(oh, ow))), T.p_ok(Nat.mod((j + 1n : Nat), ckk), Nat.div(Nat.mod(Nat.div((j + 1n : Nat), ckk), Nat.mul(oh, ow)), ow), Nat.mod(Nat.mod(Nat.div((j + 1n : Nat), ckk), Nat.mul(oh, ow)), ow), h, w, k, p, s)), d, T.p_src(Nat.mod((j + 1n : Nat), ckk), Nat.div(Nat.div((j + 1n : Nat), ckk), Nat.mul(oh, ow)), Nat.div(Nat.mod(Nat.div((j + 1n : Nat), ckk), Nat.mul(oh, ow)), ow), Nat.mod(Nat.mod(Nat.div((j + 1n : Nat), ckk), Nat.mul(oh, ow)), ow), h, w, c, k, p, s)), Con{v, acc}),
        Equal.trans(Nat, Nat.add(1n+rest, Nat.add(1n, List.length(&2, F32, acc))), Nat.add(1n, Nat.add(1n+rest, List.length(&2, F32, acc))), Nat.add(Nat.add(1n, 1n+rest), List.length(&2, F32, acc)),
          Equal.sym(Nat, Nat.add(1n, Nat.add(1n+rest, List.length(&2, F32, acc))), Nat.add(1n+rest, Nat.add(1n, List.length(&2, F32, acc))), NL.add_succ(1n+rest, List.length(&2, F32, acc))),
          Equal.sym(Nat, Nat.add(Nat.add(1n, 1n+rest), List.length(&2, F32, acc)), Nat.add(1n, Nat.add(1n+rest, List.length(&2, F32, acc))), NL.add_assoc(1n, 1n+rest, List.length(&2, F32, acc)))))

# PROOF (im2col_rows): im2col_n gathers one number per step, over the whole flat count n·oh·ow·c·k·k.
def Laws.im2col_rows(n, h, w, c, k, p, s, d):
  Equal.trans(Nat, List.length(&2, F32, T.im2col_n(n, h, w, c, k, p, s, d)), Nat.add(Nat.mul(Nat.mul(n, Nat.mul(T.ocount(h, p, k, s), T.ocount(w, p, k, s))), Nat.mul(c, Nat.mul(k, k))), 0n), Nat.mul(Nat.mul(n, Nat.mul(T.ocount(h, p, k, s), T.ocount(w, p, k, s))), Nat.mul(c, Nat.mul(k, k))),
    gather_len(Nat.mul(Nat.mul(n, Nat.mul(T.ocount(h, p, k, s), T.ocount(w, p, k, s))), Nat.mul(c, Nat.mul(k, k))), 0n, n, h, w, c, k, p, s, T.ocount(h, p, k, s), T.ocount(w, p, k, s), Nat.mul(c, Nat.mul(k, k)), T.p_rc(T.p_ok(0n, 0n, 0n, h, w, k, p, s), d, T.p_src(0n, 0n, 0n, 0n, h, w, c, k, p, s)), Nil{}),
    NL.add_zero(Nat.mul(Nat.mul(n, Nat.mul(T.ocount(h, p, k, s), T.ocount(w, p, k, s))), Nat.mul(c, Nat.mul(k, k)))))

# =====================================================================================================
# The gather's round trip at a 1 x 1 kernel
# =====================================================================================================

# i div 1 is i and i mod 1 is 0: Nat.divmod.go(i, 0, d, 0) counts i whole blocks and carries nothing over
def divmod_one(+i: Nat, +d: Nat) -> {Nat.divmod.go(i, 0n, d, 0n) == (Nat.add(d, i), 0n) : Nat & Nat}:
  match i:
    case 0n:
      Equal.sym(Nat & Nat, (Nat.add(d, 0n), 0n), (d, 0n), Equal.cong(Nat, Nat & Nat, s => (s, 0n), Nat.add(d, 0n), d, NL.add_zero(d)))
    case 1n+p:
      Equal.trans(Nat & Nat, Nat.divmod.go(1n+p, 0n, d, 0n), (Nat.add(1n+d, p), 0n), (Nat.add(d, 1n+p), 0n),
        divmod_one(p, 1n+d),
        Equal.cong(Nat, Nat & Nat, s => (s, 0n), Nat.add(1n+d, p), Nat.add(d, 1n+p),
          Equal.trans(Nat, Nat.add(1n+d, p), Nat.add(Nat.add(d, 1n), p), Nat.add(d, 1n+p),
            Equal.cong(Nat, Nat, s => Nat.add(s, p), Nat.add(1n, d), Nat.add(d, 1n), NL.add_comm(1n, d)),
            Equal.sym(Nat, Nat.add(d, 1n+p), Nat.add(Nat.add(d, 1n), p), NL.add_assoc(d, 1n, p)))))

def mod_one(+i: Nat) -> {Nat.mod(i, 1n) == 0n : Nat}:
  Equal.cong(Nat & Nat, Nat, s => Pair.snd(Nat, Nat, s), Nat.divmod.go(i, 0n, 0n, 0n), (Nat.add(0n, i), 0n), divmod_one(i, 0n))

def div_one(+i: Nat) -> {Nat.div(i, 1n) == i : Nat}:
  Equal.trans(Nat, Nat.div(i, 1n), Nat.add(0n, i), i,
    Equal.cong(Nat & Nat, Nat, s => Pair.fst(Nat, Nat, s), Nat.divmod.go(i, 0n, 0n, 0n), (Nat.add(0n, i), 0n), divmod_one(i, 0n)),
    {==})

# p_ch(i, 1) = i, p_ky(i, 1) = 0 and p_kx(i, 1) = 0: a 1 x 1 patch is one cell
def p_ch1(+i: Nat) -> {T.p_ch(i, 1n) == i : Nat}:
  div_one(i)

def p_ky1(+i: Nat) -> {T.p_ky(i, 1n) == 0n : Nat}:
  Equal.trans(Nat, T.p_ky(i, 1n), Nat.div(0n, 1n), 0n,
    Equal.cong(Nat, Nat, s => Nat.div(s, 1n), Nat.mod(i, Nat.mul(1n, 1n)), 0n, mod_one(i)),
    div_one(0n))

def p_kx1(+i: Nat) -> {T.p_kx(i, 1n) == 0n : Nat}:
  Equal.trans(Nat, T.p_kx(i, 1n), Nat.mod(i, 1n), 0n, {==}, mod_one(i))

# with no padding, p_iy and p_ix are the patch's own coordinates
def p_iy1(+ch: Nat, +iy: Nat) -> {T.p_iy(ch, iy, 1n, 0n, 1n) == iy : Nat}:
  Equal.trans(Nat, T.p_iy(ch, iy, 1n, 0n, 1n), Nat.sub(Nat.add(iy, 0n), 0n), iy,
    Equal.cong(Nat, Nat, s => Nat.sub(s, 0n), Nat.add(Nat.mul(iy, 1n), T.p_ky(ch, 1n)), Nat.add(iy, 0n),
      Equal.trans(Nat, Nat.add(Nat.mul(iy, 1n), T.p_ky(ch, 1n)), Nat.add(iy, T.p_ky(ch, 1n)), Nat.add(iy, 0n),
        Equal.cong(Nat, Nat, s => Nat.add(s, T.p_ky(ch, 1n)), Nat.mul(iy, 1n), iy, NL.mul_one_r(iy)),
        Equal.cong(Nat, Nat, s => Nat.add(iy, s), T.p_ky(ch, 1n), 0n, p_ky1(ch)))),
    Equal.trans(Nat, Nat.sub(Nat.add(iy, 0n), 0n), Nat.sub(iy, 0n), iy,
      Equal.cong(Nat, Nat, s => Nat.sub(s, 0n), Nat.add(iy, 0n), iy, NL.add_zero(iy)),
      sub0(iy)))

def p_ix1(+ch: Nat, +ix: Nat) -> {T.p_ix(ch, ix, 1n, 0n, 1n) == ix : Nat}:
  Equal.trans(Nat, T.p_ix(ch, ix, 1n, 0n, 1n), Nat.sub(Nat.add(ix, 0n), 0n), ix,
    Equal.cong(Nat, Nat, s => Nat.sub(s, 0n), Nat.add(Nat.mul(ix, 1n), T.p_kx(ch, 1n)), Nat.add(ix, 0n),
      Equal.trans(Nat, Nat.add(Nat.mul(ix, 1n), T.p_kx(ch, 1n)), Nat.add(ix, T.p_kx(ch, 1n)), Nat.add(ix, 0n),
        Equal.cong(Nat, Nat, s => Nat.add(s, T.p_kx(ch, 1n)), Nat.mul(ix, 1n), ix, NL.mul_one_r(ix)),
        Equal.cong(Nat, Nat, s => Nat.add(ix, s), T.p_kx(ch, 1n), 0n, p_kx1(ch)))),
    Equal.trans(Nat, Nat.sub(Nat.add(ix, 0n), 0n), Nat.sub(ix, 0n), ix,
      Equal.cong(Nat, Nat, s => Nat.sub(s, 0n), Nat.add(ix, 0n), ix, NL.add_zero(ix)),
      sub0(ix)))

# PROOF (conv_roundtrip): the three components of the slot are the channel, row 0, column 0 of a 1 x 1 patch, and
# p_iy / p_ix are the patch's own (iy, ix), so p_src is the image cell (b, iy, ix, ch) itself.
def Laws.conv_roundtrip(b, iy, ix, ch, h, w, c):
  +py = T.p_iy(ch, iy, 1n, 0n, 1n)
  +px = T.p_ix(ch, ix, 1n, 0n, 1n)
  +pch = T.p_ch(ch, 1n)
  +m0 = Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(b, h), py), w), px), c)
  +m1 = Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(b, h), py), w), ix), c)
  +m2 = Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(b, h), iy), w), ix), c)
  Equal.cong(Nat, U32, s => U32.from_nat(s), Nat.add(m0, pch), Nat.add(m2, ch),
    Equal.trans(Nat, Nat.add(m0, pch), Nat.add(m0, ch), Nat.add(m2, ch),
      Equal.cong(Nat, Nat, s => Nat.add(m0, s), pch, ch, p_ch1(ch)),
      Equal.trans(Nat, Nat.add(m0, ch), Nat.add(m1, ch), Nat.add(m2, ch),
        Equal.cong(Nat, Nat, s => Nat.add(s, ch), m0, m1,
          Equal.cong(Nat, Nat, s => Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(b, h), py), w), s), c), px, ix, p_ix1(ch, ix))),
        Equal.cong(Nat, Nat, s => Nat.add(s, ch), m1, m2,
          Equal.cong(Nat, Nat, s => Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(b, h), s), w), ix), c), py, iy, p_iy1(ch, iy))))))

# =====================================================================================================
# The general mixed-radix decode (BendTorch#29)
# =====================================================================================================
#
# `im2col`'s slot index decomposes as p_ch(i,k)*k*k + p_ky(i,k)*k + p_kx(i,k)
# with p_ch = i/k^2, p_ky = (i mod k^2)/k, p_kx = i mod k. That rests on Bend's
# unary division (`Nat.divmod.go`, repeated subtraction) meeting its spec, and
# the induction that proves it carries the invariant, instrumented and checked on
# 41 (a,b) pairs over 860 steps, 0 failures (2026-11-04):
#
#   with b the original divisor, at every step   a = n + d*b + r   and   b = m + r + 1
#
# so at n = 0 the returned (d, r) satisfies a = d*b + r.

def dg_fst(+n: Nat, +m: Nat, +d: Nat, +r: Nat) -> Nat:
  Pair.fst(Nat, Nat, Nat.divmod.go(n, m, d, r))

def dg_snd(+n: Nat, +m: Nat, +d: Nat, +r: Nat) -> Nat:
  Pair.snd(Nat, Nat, Nat.divmod.go(n, m, d, r))
# PROOF (divmod_go_spec), the m = 0 case: the invariant forces b = r + 1, so the
# quotient step lands on (1+d)*b with nothing carried.
def dg_m0(+np: Nat, +d: Nat, +r: Nat, +b: Nat, +a: Nat,
  +e: {a == Nat.add(1n+np, Nat.add(Nat.mul(d, b), r)) : Nat},
  +f: {b == Nat.add(0n, Nat.add(r, 1n)) : Nat}) ->
  {a == Nat.add(np, Nat.add(Nat.mul(Nat.add(1n, d), b), 0n)) : Nat}:
  +z = Nat.add(Nat.mul(d, b), r)
  +x1 = Nat.add(1n+np, z)
  +x2 = Nat.add(np, Nat.add(1n, z))
  +x3 = Nat.add(np, Nat.add(z, 1n))
  +x4 = Nat.add(np, Nat.add(Nat.mul(d, b), b))
  +x5 = Nat.add(np, Nat.mul(Nat.add(1n, d), b))
  +x6 = Nat.add(np, Nat.add(Nat.mul(Nat.add(1n, d), b), 0n))
  +s1 = Equal.trans(Nat, a, x1, x2, e, NL.add_succ(np, z))
  +s2 = Equal.trans(Nat, a, x2, x3, s1,
    Equal.cong(Nat, Nat, s => Nat.add(np, s), Nat.add(1n, z), Nat.add(z, 1n), NL.add_comm(1n, z)))
  +s3 = Equal.trans(Nat, a, x3, Nat.add(np, Nat.add(Nat.add(Nat.mul(d, b), r), 1n)), s2, {==})
  +s4 = Equal.trans(Nat, a, Nat.add(np, Nat.add(Nat.add(Nat.mul(d, b), r), 1n)), x4, s3,
    Equal.cong(Nat, Nat, s => Nat.add(np, s), Nat.add(Nat.add(Nat.mul(d, b), r), 1n), Nat.add(Nat.mul(d, b), b),
      Equal.trans(Nat, Nat.add(Nat.add(Nat.mul(d, b), r), 1n), Nat.add(Nat.mul(d, b), Nat.add(r, 1n)),
        Nat.add(Nat.mul(d, b), b),
        Equal.sym(Nat, Nat.add(Nat.mul(d, b), Nat.add(r, 1n)), Nat.add(Nat.add(Nat.mul(d, b), r), 1n), NL.add_assoc(Nat.mul(d, b), r, 1n)),
        Equal.cong(Nat, Nat, s => Nat.add(Nat.mul(d, b), s), Nat.add(r, 1n), b,
          Equal.sym(Nat, b, Nat.add(r, 1n), f)))))
  Equal.trans(Nat, a, x4, x6, s4,
    Equal.trans(Nat, x4, x5, x6,
      Equal.cong(Nat, Nat, s => Nat.add(np, s), Nat.add(Nat.mul(d, b), b), Nat.mul(Nat.add(1n, d), b),
        NL.add_comm(Nat.mul(d, b), b)),
      Equal.sym(Nat, x6, x5,
        Equal.cong(Nat, Nat, s => Nat.add(np, s),
          Nat.add(Nat.mul(Nat.add(1n, d), b), 0n), Nat.mul(Nat.add(1n, d), b),
          NL.add_zero(Nat.mul(Nat.add(1n, d), b))))))

# PROOF (divmod_go_spec), the m > 0 case: the countdown carries one more into r.
def dg_e_mp(+np: Nat, +d: Nat, +r: Nat, +b: Nat, +a: Nat,
  e: {a == Nat.add(1n+np, Nat.add(Nat.mul(d, b), r)) : Nat}) ->
  {a == Nat.add(np, Nat.add(Nat.mul(d, b), Nat.add(1n, r))) : Nat}:
  +z = Nat.add(Nat.mul(d, b), r)
  +x1 = Nat.add(np, Nat.add(1n, z))
  +x2 = Nat.add(np, Nat.add(z, 1n))
  +x3 = Nat.add(np, Nat.add(Nat.mul(d, b), Nat.add(r, 1n)))
  +x4 = Nat.add(np, Nat.add(Nat.mul(d, b), Nat.add(1n, r)))
  +s1 = Equal.trans(Nat, a, Nat.add(1n+np, z), x1, e, NL.add_succ(np, z))
  +s2 = Equal.trans(Nat, a, x1, x2, s1,
    Equal.cong(Nat, Nat, s => Nat.add(np, s), Nat.add(1n, z), Nat.add(z, 1n), NL.add_comm(1n, z)))
  +s3 = Equal.trans(Nat, a, x2, x3, s2,
    Equal.cong(Nat, Nat, s => Nat.add(np, s), Nat.add(z, 1n), Nat.add(Nat.mul(d, b), Nat.add(r, 1n)),
      Equal.sym(Nat, Nat.add(Nat.mul(d, b), Nat.add(r, 1n)), Nat.add(Nat.add(Nat.mul(d, b), r), 1n),
        NL.add_assoc(Nat.mul(d, b), r, 1n))))
  Equal.trans(Nat, a, x3, x4, s3,
    Equal.cong(Nat, Nat, s => Nat.add(np, s), Nat.add(Nat.mul(d, b), Nat.add(r, 1n)),
      Nat.add(Nat.mul(d, b), Nat.add(1n, r)),
      Equal.cong(Nat, Nat, s => Nat.add(Nat.mul(d, b), s), Nat.add(r, 1n), Nat.add(1n, r), NL.add_comm(r, 1n))))

def dg_f_mp(+mp: Nat, +r: Nat, +b: Nat,
  f: {b == Nat.add(1n+mp, Nat.add(r, 1n)) : Nat}) ->
  {b == Nat.add(mp, Nat.add(Nat.add(1n, r), 1n)) : Nat}:
  +y = Nat.add(r, 1n)
  +y1 = Nat.add(1n, r)
  +z = Nat.add(1n, y)
  +x1 = Nat.add(mp, z)
  +s1 = Equal.trans(Nat, b, Nat.add(1n+mp, y), x1, f, NL.add_succ(mp, y))
  Equal.trans(Nat, b, x1, Nat.add(mp, Nat.add(y1, 1n)), s1,
    Equal.cong(Nat, Nat, s => Nat.add(mp, s), z, Nat.add(y1, 1n), NL.add_assoc(1n, r, 1n)))

# PROOF (divmod_go_spec): the invariant survives a step, so it holds at the end.
def divmod_go_spec(+n: Nat, +m: Nat, +d: Nat, +r: Nat, +b: Nat, +a: Nat,
  +e: {a == Nat.add(n, Nat.add(Nat.mul(d, b), r)) : Nat},
  +f: {b == Nat.add(m, Nat.add(r, 1n)) : Nat}) ->
  {a == Nat.add(Nat.mul(dg_fst(n, m, d, r), b), dg_snd(n, m, d, r)) : Nat}:
  match n m:
    case 0n _:
      e
    case 1n+np 0n:
      divmod_go_spec(np, r, Nat.add(1n, d), 0n, b, a, dg_m0(np, d, r, b, a, e, f), f)
    case 1n+np 1n+mp:
      divmod_go_spec(np, mp, d, Nat.add(1n, r), b, a, dg_e_mp(np, d, r, b, a, e), dg_f_mp(mp, r, b, f))

# PROOF (divmod_spec): Nat.divmod(a, b) at b = 1 + bp is divmod.go(a, bp, 0, 0),
# and the invariant's start is a = a + (0*b + 0), b = bp + (0 + 1).
def divmod_spec(+a: Nat, +bp: Nat) ->
  {a == Nat.add(Nat.mul(Pair.fst(Nat, Nat, Nat.divmod(a, 1n+bp)), 1n+bp),
       Pair.snd(Nat, Nat, Nat.divmod(a, 1n+bp))) : Nat}:
  +b = Nat.add(1n, bp)
  +e = Equal.sym(Nat, Nat.add(a, 0n), a, NL.add_zero(a))
  +f = NL.add_comm(1n, bp)
  divmod_go_spec(a, bp, 0n, 0n, b, a, e, f)

# =====================================================================================================
# The mixed-radix decode: im2col's slot index (BendTorch#29)
# =====================================================================================================
#
# `im2col` writes cell i of a patch row at the slot whose channel is i/k^2, whose ky is (i mod k^2)/k and
# whose kx is i mod k, so the round trip needs i = (p_ch*k + p_ky)*k + p_kx. That is two levels of the same
# division, so each level is a block count plus a rest, in the idiom of div_blocks/gqa_head.

# n numbers consumed by the countdown leave the quotient alone and add n to the remainder
def go_count(+n: Nat, +t: Nat, +d: Nat, +r: Nat) ->
  {Nat.divmod.go(n, Nat.add(n, t), d, r) == (d, Nat.add(r, n)) : Nat & Nat}:
  match n:
    case 0n:
      Equal.sym(Nat & Nat, (d, Nat.add(r, 0n)), (d, r),
        Equal.cong(Nat, Nat & Nat, s => (d, s), Nat.add(r, 0n), r, NL.add_zero(r)))
    case 1n+np:
      Equal.trans(Nat & Nat,
        Nat.divmod.go(1n+np, Nat.add(1n+np, t), d, r),
        (d, Nat.add(Nat.add(1n, r), np)),
        (d, Nat.add(r, 1n+np)),
        go_count(np, t, d, Nat.add(1n, r)),
        Equal.cong(Nat, Nat & Nat, s => (d, s), Nat.add(Nat.add(1n, r), np), Nat.add(r, 1n+np), NL.add_succ(r, np)))

# j whole blocks of 1 + (n + t) numbers, then n numbers that do not complete a block: quotient d + j, remainder n
def go_blocks(+j: Nat, +n: Nat, +t: Nat, +d: Nat) ->
  {Nat.divmod.go(Nat.add(Nat.mul(j, Nat.add(1n, Nat.add(n, t))), n), Nat.add(n, t), d, 0n) == (Nat.add(d, j), n) : Nat & Nat}:
  Equal.trans(Nat & Nat,
    Nat.divmod.go(Nat.add(Nat.mul(j, Nat.add(1n, Nat.add(n, t))), n), Nat.add(n, t), d, 0n),
    Nat.divmod.go(n, Nat.add(n, t), Nat.add(j, d), 0n),
    (Nat.add(d, j), n),
    div_blocks(j, Nat.add(n, t), n, d),
    Equal.trans(Nat & Nat,
      Nat.divmod.go(n, Nat.add(n, t), Nat.add(j, d), 0n),
      (Nat.add(j, d), n),
      (Nat.add(d, j), n),
      go_count(n, t, Nat.add(j, d), 0n),
      Equal.cong(Nat, Nat & Nat, s => (s, n), Nat.add(j, d), Nat.add(d, j), NL.add_comm(j, d))))

# the two halves of go_blocks
def go_blocks_fst(+j: Nat, +n: Nat, +t: Nat, +d: Nat) ->
  {Pair.fst(Nat, Nat, Nat.divmod.go(Nat.add(Nat.mul(j, Nat.add(1n, Nat.add(n, t))), n), Nat.add(n, t), d, 0n)) == Nat.add(d, j) : Nat}:
  Equal.cong(Nat & Nat, Nat, p => Pair.fst(Nat, Nat, p),
    Nat.divmod.go(Nat.add(Nat.mul(j, Nat.add(1n, Nat.add(n, t))), n), Nat.add(n, t), d, 0n),
    (Nat.add(d, j), n), go_blocks(j, n, t, d))

def go_blocks_snd(+j: Nat, +n: Nat, +t: Nat, +d: Nat) ->
  {Pair.snd(Nat, Nat, Nat.divmod.go(Nat.add(Nat.mul(j, Nat.add(1n, Nat.add(n, t))), n), Nat.add(n, t), d, 0n)) == n : Nat}:
  Equal.cong(Nat & Nat, Nat, p => Pair.snd(Nat, Nat, p),
    Nat.divmod.go(Nat.add(Nat.mul(j, Nat.add(1n, Nat.add(n, t))), n), Nat.add(n, t), d, 0n),
    (Nat.add(d, j), n), go_blocks(j, n, t, d))

# -----------------------------------------------------------------------------------------------------
# the mixed-radix decode, one level per lemma (BendTorch#29)
# -----------------------------------------------------------------------------------------------------
#
# `im2col` reads the cell at slot i of a patch row: channel i/k^2, ky (i mod k^2)/k, kx i mod k. Both
# levels are "whole blocks, then a rest" (div_blocks/go_blocks), so the decode is three facts:
#
#   k*k == 1 + ((ky*k + kx) + (k*a + b))     with k = 1 + ky + a and k = 1 + kx + b   [the outer bound]
#   (ch*k + ky)*k + kx == ch*(k*k) + (ky*k + kx)                                     [the index splits]
#
# and then each of p_ch, p_ky, p_kx is one block count plus its rest.

# the slot index splits into whole k*k blocks and the inner cell's own index
def split_idx(+ch: Nat, +ky: Nat, +kx: Nat, +k: Nat) ->
  {Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx) == Nat.add(Nat.mul(ch, Nat.mul(k, k)), Nat.add(Nat.mul(ky, k), kx)) : Nat}:
  Equal.trans(Nat,
    Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx),
    Nat.add(Nat.add(Nat.mul(Nat.mul(ch, k), k), Nat.mul(ky, k)), kx),
    Nat.add(Nat.mul(ch, Nat.mul(k, k)), Nat.add(Nat.mul(ky, k), kx)),
    Equal.cong(Nat, Nat, s => Nat.add(s, kx), Nat.mul(Nat.add(Nat.mul(ch, k), ky), k),
      Nat.add(Nat.mul(Nat.mul(ch, k), k), Nat.mul(ky, k)),
      Equal.sym(Nat, Nat.add(Nat.mul(Nat.mul(ch, k), k), Nat.mul(ky, k)),
        Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), NL.mul_dist(Nat.mul(ch, k), ky, k))),
    Equal.trans(Nat,
      Nat.add(Nat.add(Nat.mul(Nat.mul(ch, k), k), Nat.mul(ky, k)), kx),
      Nat.add(Nat.mul(Nat.mul(ch, k), k), Nat.add(Nat.mul(ky, k), kx)),
      Nat.add(Nat.mul(ch, Nat.mul(k, k)), Nat.add(Nat.mul(ky, k), kx)),
      Equal.sym(Nat, Nat.add(Nat.mul(Nat.mul(ch, k), k), Nat.add(Nat.mul(ky, k), kx)),
        Nat.add(Nat.add(Nat.mul(Nat.mul(ch, k), k), Nat.mul(ky, k)), kx),
        NL.add_assoc(Nat.mul(Nat.mul(ch, k), k), Nat.mul(ky, k), kx)),
      Equal.cong(Nat, Nat, s => Nat.add(s, Nat.add(Nat.mul(ky, k), kx)), Nat.mul(Nat.mul(ch, k), k),
        Nat.mul(ch, Nat.mul(k, k)), Equal.sym(Nat, Nat.mul(ch, Nat.mul(k, k)), Nat.mul(Nat.mul(ch, k), k), NL.mul_assoc(ch, k, k)))))


# PROOF (radix_bound): k*k is one more than the inner cell's index plus room for the rest.
# k*k = k*(1 + ky + a) = k + k*ky + k*a = (1 + kx + b) + ky*k + k*a
#     = 1 + ((ky*k + kx) + (k*a + b))
def radix_bound(+ky: Nat, +kx: Nat, +a: Nat, +b: Nat, +k: Nat,
  +e1: {k == Nat.add(1n, Nat.add(ky, a)) : Nat},
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat}) ->
  {Nat.mul(k, k) == Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))) : Nat}:
  Equal.trans(Nat, Nat.mul(k, k), Nat.mul(k, Nat.add(1n, Nat.add(ky, a))), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))),
    Equal.cong(Nat, Nat, s => Nat.mul(k, s), k, Nat.add(1n, Nat.add(ky, a)), e1),
    Equal.trans(Nat, Nat.mul(k, Nat.add(1n, Nat.add(ky, a))),
      Nat.add(Nat.mul(k, 1n), Nat.mul(k, Nat.add(ky, a))), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))),
      NL.mul_dist_l(k, 1n, Nat.add(ky, a)),
      Equal.trans(Nat, Nat.add(Nat.mul(k, 1n), Nat.mul(k, Nat.add(ky, a))),
        Nat.add(k, Nat.mul(k, Nat.add(ky, a))), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))),
        Equal.cong(Nat, Nat, s => Nat.add(s, Nat.mul(k, Nat.add(ky, a))), Nat.mul(k, 1n), k, NL.mul_one_r(k)),
        Equal.trans(Nat, Nat.add(k, Nat.mul(k, Nat.add(ky, a))),
          Nat.add(k, Nat.add(Nat.mul(ky, k), Nat.mul(k, a))), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))),
          Equal.cong(Nat, Nat, s => Nat.add(k, s), Nat.mul(k, Nat.add(ky, a)), Nat.add(Nat.mul(ky, k), Nat.mul(k, a)),
            Equal.trans(Nat, Nat.mul(k, Nat.add(ky, a)), Nat.add(Nat.mul(k, ky), Nat.mul(k, a)), Nat.add(Nat.mul(ky, k), Nat.mul(k, a)),
              NL.mul_dist_l(k, ky, a),
              Equal.cong(Nat, Nat, s => Nat.add(s, Nat.mul(k, a)), Nat.mul(k, ky), Nat.mul(ky, k), NL.mul_comm(k, ky)))),
          Equal.trans(Nat, Nat.add(k, Nat.add(Nat.mul(ky, k), Nat.mul(k, a))),
            Nat.add(Nat.add(1n, Nat.add(kx, b)), Nat.add(Nat.mul(ky, k), Nat.mul(k, a))), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))),
            Equal.cong(Nat, Nat, s => Nat.add(s, Nat.add(Nat.mul(ky, k), Nat.mul(k, a))), k, Nat.add(1n, Nat.add(kx, b)), e2),
            Equal.trans(Nat, Nat.add(Nat.add(1n, Nat.add(kx, b)), Nat.add(Nat.mul(ky, k), Nat.mul(k, a))),
              Nat.add(1n, Nat.add(Nat.add(kx, b), Nat.add(Nat.mul(ky, k), Nat.mul(k, a)))), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))),
              Equal.sym(Nat, Nat.add(1n, Nat.add(Nat.add(kx, b), Nat.add(Nat.mul(ky, k), Nat.mul(k, a)))),
                Nat.add(Nat.add(1n, Nat.add(kx, b)), Nat.add(Nat.mul(ky, k), Nat.mul(k, a))),
                NL.add_assoc(1n, Nat.add(kx, b), Nat.add(Nat.mul(ky, k), Nat.mul(k, a)))),
              Equal.trans(Nat, Nat.add(1n, Nat.add(Nat.add(kx, b), Nat.add(Nat.mul(ky, k), Nat.mul(k, a)))),
                Nat.add(1n, Nat.add(Nat.add(kx, Nat.mul(ky, k)), Nat.add(b, Nat.mul(k, a)))), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))),
                Equal.cong(Nat, Nat, s => Nat.add(1n, s),
                  Nat.add(Nat.add(kx, b), Nat.add(Nat.mul(ky, k), Nat.mul(k, a))),
                  Nat.add(Nat.add(kx, Nat.mul(ky, k)), Nat.add(b, Nat.mul(k, a))),
                  NL.add4(kx, b, Nat.mul(ky, k), Nat.mul(k, a))),
                Equal.trans(Nat, Nat.add(1n, Nat.add(Nat.add(kx, Nat.mul(ky, k)), Nat.add(b, Nat.mul(k, a)))),
                  Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(b, Nat.mul(k, a)))), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))),
                  Equal.cong(Nat, Nat, s => Nat.add(1n, s),
                    Nat.add(Nat.add(kx, Nat.mul(ky, k)), Nat.add(b, Nat.mul(k, a))),
                    Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(b, Nat.mul(k, a))),
                    Equal.cong(Nat, Nat, s => Nat.add(s, Nat.add(b, Nat.mul(k, a))),
                      Nat.add(kx, Nat.mul(ky, k)), Nat.add(Nat.mul(ky, k), kx), NL.add_comm(kx, Nat.mul(ky, k)))),
                  Equal.cong(Nat, Nat, s => Nat.add(1n, s),
                    Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(b, Nat.mul(k, a))), Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)),
                    Equal.cong(Nat, Nat, s => Nat.add(Nat.add(Nat.mul(ky, k), kx), s),
                      Nat.add(b, Nat.mul(k, a)), Nat.add(Nat.mul(k, a), b), NL.add_comm(b, Nat.mul(k, a))))))))))))

# the slot index, written as ch whole blocks of the outer divisor plus the inner index
def idx_blocks(+ch: Nat, +ky: Nat, +kx: Nat, +a: Nat, +b: Nat, +k: Nat,
  +e1: {k == Nat.add(1n, Nat.add(ky, a)) : Nat},
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat}) ->
  {Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx) == Nat.add(Nat.mul(ch, Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.add(Nat.mul(ky, k), kx)) : Nat}:
  Equal.trans(Nat, Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.add(Nat.mul(ch, Nat.mul(k, k)), Nat.add(Nat.mul(ky, k), kx)), Nat.add(Nat.mul(ch, Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.add(Nat.mul(ky, k), kx)),
    split_idx(ch, ky, kx, k),
    Equal.cong(Nat, Nat, s => Nat.add(Nat.mul(ch, s), Nat.add(Nat.mul(ky, k), kx)), Nat.mul(k, k), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))), radix_bound(ky, kx, a, b, k, e1, e2)))

# PROOF (inner_div / inner_mod): with k = 1 + kx + b, one more number kx after j whole blocks of k numbers
# leaves the quotient j and the remainder kx.
def inner_div(+j: Nat, +kx: Nat, +b: Nat, +k: Nat,
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat}) ->
  {Nat.div(Nat.add(Nat.mul(j, k), kx), k) == j : Nat}:
  Equal.trans(Nat, Nat.div(Nat.add(Nat.mul(j, k), kx), k), Nat.div(Nat.add(Nat.mul(j, k), kx), Nat.add(1n, Nat.add(kx, b))), j,
    Equal.cong(Nat, Nat, s => Nat.div(Nat.add(Nat.mul(j, k), kx), s), k, Nat.add(1n, Nat.add(kx, b)), e2),
    Equal.trans(Nat, Nat.div(Nat.add(Nat.mul(j, k), kx), Nat.add(1n, Nat.add(kx, b))),
      Nat.div(Nat.add(Nat.mul(j, Nat.add(1n, Nat.add(kx, b))), kx), Nat.add(1n, Nat.add(kx, b))), j,
      Equal.cong(Nat, Nat, s => Nat.div(s, Nat.add(1n, Nat.add(kx, b))), Nat.add(Nat.mul(j, k), kx), Nat.add(Nat.mul(j, Nat.add(1n, Nat.add(kx, b))), kx),
        Equal.cong(Nat, Nat, s => Nat.add(Nat.mul(j, s), kx), k, Nat.add(1n, Nat.add(kx, b)), e2)),
      go_blocks_fst(j, kx, b, 0n)))

def inner_mod(+j: Nat, +kx: Nat, +b: Nat, +k: Nat,
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat}) ->
  {Nat.mod(Nat.add(Nat.mul(j, k), kx), k) == kx : Nat}:
  Equal.trans(Nat, Nat.mod(Nat.add(Nat.mul(j, k), kx), k), Nat.mod(Nat.add(Nat.mul(j, k), kx), Nat.add(1n, Nat.add(kx, b))), kx,
    Equal.cong(Nat, Nat, s => Nat.mod(Nat.add(Nat.mul(j, k), kx), s), k, Nat.add(1n, Nat.add(kx, b)), e2),
    Equal.trans(Nat, Nat.mod(Nat.add(Nat.mul(j, k), kx), Nat.add(1n, Nat.add(kx, b))),
      Nat.mod(Nat.add(Nat.mul(j, Nat.add(1n, Nat.add(kx, b))), kx), Nat.add(1n, Nat.add(kx, b))), kx,
      Equal.cong(Nat, Nat, s => Nat.mod(s, Nat.add(1n, Nat.add(kx, b))), Nat.add(Nat.mul(j, k), kx), Nat.add(Nat.mul(j, Nat.add(1n, Nat.add(kx, b))), kx),
        Equal.cong(Nat, Nat, s => Nat.add(Nat.mul(j, s), kx), k, Nat.add(1n, Nat.add(kx, b)), e2)),
      go_blocks_snd(j, kx, b, 0n)))

# p_ch is the outer quotient: how many whole k*k blocks fit before the inner index
def p_ch_ks(+ch: Nat, +ky: Nat, +kx: Nat, +a: Nat, +b: Nat, +k: Nat,
  +e1: {k == Nat.add(1n, Nat.add(ky, a)) : Nat},
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat}) ->
  {T.p_ch(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k) == ch : Nat}:
  Equal.trans(Nat, Nat.div(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.mul(k, k)), Nat.div(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), ch,
    Equal.cong(Nat, Nat, s => Nat.div(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), s), Nat.mul(k, k), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))), radix_bound(ky, kx, a, b, k, e1, e2)),
    Equal.trans(Nat, Nat.div(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.div(Nat.add(Nat.mul(ch, Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.add(Nat.mul(ky, k), kx)), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), ch,
      Equal.cong(Nat, Nat, s => Nat.div(s, Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.add(Nat.mul(ch, Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.add(Nat.mul(ky, k), kx)), idx_blocks(ch, ky, kx, a, b, k, e1, e2)),
      go_blocks_fst(ch, Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b), 0n)))

# the outer remainder: the inner index
def p_ky_mod(+ch: Nat, +ky: Nat, +kx: Nat, +a: Nat, +b: Nat, +k: Nat,
  +e1: {k == Nat.add(1n, Nat.add(ky, a)) : Nat},
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat}) ->
  {Nat.mod(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.mul(k, k)) == Nat.add(Nat.mul(ky, k), kx) : Nat}:
  Equal.trans(Nat, Nat.mod(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.mul(k, k)), Nat.mod(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.add(Nat.mul(ky, k), kx),
    Equal.cong(Nat, Nat, s => Nat.mod(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), s), Nat.mul(k, k), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b))), radix_bound(ky, kx, a, b, k, e1, e2)),
    Equal.trans(Nat, Nat.mod(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.mod(Nat.add(Nat.mul(ch, Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.add(Nat.mul(ky, k), kx)), Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.add(Nat.mul(ky, k), kx),
      Equal.cong(Nat, Nat, s => Nat.mod(s, Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.add(Nat.mul(ch, Nat.add(1n, Nat.add(Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b)))), Nat.add(Nat.mul(ky, k), kx)), idx_blocks(ch, ky, kx, a, b, k, e1, e2)),
      go_blocks_snd(ch, Nat.add(Nat.mul(ky, k), kx), Nat.add(Nat.mul(k, a), b), 0n)))

# p_ky is the inner quotient
def p_ky_ks(+ch: Nat, +ky: Nat, +kx: Nat, +a: Nat, +b: Nat, +k: Nat,
  +e1: {k == Nat.add(1n, Nat.add(ky, a)) : Nat},
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat}) ->
  {T.p_ky(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k) == ky : Nat}:
  Equal.trans(Nat, Nat.div(Nat.mod(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.mul(k, k)), k), Nat.div(Nat.add(Nat.mul(ky, k), kx), k), ky,
    Equal.cong(Nat, Nat, s => Nat.div(s, k), Nat.mod(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), Nat.mul(k, k)), Nat.add(Nat.mul(ky, k), kx), p_ky_mod(ch, ky, kx, a, b, k, e1, e2)),
    inner_div(ky, kx, b, k, e2))

# p_kx is the inner remainder
def p_kx_ks(+ch: Nat, +ky: Nat, +kx: Nat, +a: Nat, +b: Nat, +k: Nat,
  +e1: {k == Nat.add(1n, Nat.add(ky, a)) : Nat},
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat}) ->
  {T.p_kx(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k) == kx : Nat}:
  inner_mod(Nat.add(Nat.mul(ch, k), ky), kx, b, k, e2)


# PROOF (p_iy / p_ix): with no padding the source row is oy*k + ky and the source column is ox*k + kx
def p_iy_ks(+ch: Nat, +ky: Nat, +kx: Nat, +a: Nat, +b: Nat, +k: Nat, +oy: Nat,
  +e1: {k == Nat.add(1n, Nat.add(ky, a)) : Nat},
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat}) ->
  {T.p_iy(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), oy, k, 0n, k) == Nat.add(Nat.mul(oy, k), ky) : Nat}:
  Equal.trans(Nat, Nat.sub(Nat.add(Nat.mul(oy, k), T.p_ky(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)), 0n), Nat.sub(Nat.add(Nat.mul(oy, k), ky), 0n), Nat.add(Nat.mul(oy, k), ky),
    Equal.cong(Nat, Nat, s => Nat.sub(Nat.add(Nat.mul(oy, k), s), 0n), T.p_ky(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k), ky,
      p_ky_ks(ch, ky, kx, a, b, k, e1, e2)),
    sub0(Nat.add(Nat.mul(oy, k), ky)))

def p_ix_ks(+ch: Nat, +ky: Nat, +kx: Nat, +a: Nat, +b: Nat, +k: Nat, +ox: Nat,
  +e1: {k == Nat.add(1n, Nat.add(ky, a)) : Nat},
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat}) ->
  {T.p_ix(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), ox, k, 0n, k) == Nat.add(Nat.mul(ox, k), kx) : Nat}:
  Equal.trans(Nat, Nat.sub(Nat.add(Nat.mul(ox, k), T.p_kx(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)), 0n), Nat.sub(Nat.add(Nat.mul(ox, k), kx), 0n), Nat.add(Nat.mul(ox, k), kx),
    Equal.cong(Nat, Nat, s => Nat.sub(Nat.add(Nat.mul(ox, k), s), 0n), T.p_kx(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k), kx,
      p_kx_ks(ch, ky, kx, a, b, k, e1, e2)),
    sub0(Nat.add(Nat.mul(ox, k), kx)))

# PROOF (conv_roundtrip_ks): read (handed to p_src) and write (p_src itself) address the same image cell: the
# channel is the outer quotient, the two window offsets are the inner quotient and remainder, and with s = k and
# p = 0 the row and column follow.
# -----------------------------------------------------------------------------------------------------
# the round trip with any stride and padding: the decode does not care about s or p (BendTorch#29)
# -----------------------------------------------------------------------------------------------------
#
# p_ky and p_kx are the slot's own offsets inside the k x k window, so they do not depend on the stride or the
# padding at all; only the source coordinate does, and it is (oy*s + ky) - p. What is needed is that the subtraction
# does not truncate, which the window hypothesis writes as oy*s + ky = p + ty, and one subtraction lemma.

# (p + t) - p == t: the window's coordinate minus the padding is the image coordinate
def sub_self_add(+p: Nat, +t: Nat) -> {Nat.sub(Nat.add(p, t), p) == t : Nat}:
  match p:
    case 0n:
      sub0(t)
    case 1n+pp:
      sub_self_add(pp, t)

# PROOF (p_iy_win): the source row is oy*s + ky - p, which the window hypothesis makes ty
def p_iy_win(+ch: Nat, +ky: Nat, +kx: Nat, +a: Nat, +b: Nat, +k: Nat, +oy: Nat, +s: Nat, +p: Nat, +ty: Nat,
  +e1: {k == Nat.add(1n, Nat.add(ky, a)) : Nat},
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat},
  +ey: {Nat.add(Nat.mul(oy, s), ky) == Nat.add(p, ty) : Nat}) ->
  {T.p_iy(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), oy, k, p, s) == ty : Nat}:
  Equal.trans(Nat, Nat.sub(Nat.add(Nat.mul(oy, s), T.p_ky(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)), p), Nat.sub(Nat.add(Nat.mul(oy, s), ky), p), ty,
    Equal.cong(Nat, Nat, z => Nat.sub(Nat.add(Nat.mul(oy, s), z), p), T.p_ky(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k), ky,
      p_ky_ks(ch, ky, kx, a, b, k, e1, e2)),
    Equal.trans(Nat, Nat.sub(Nat.add(Nat.mul(oy, s), ky), p), Nat.sub(Nat.add(p, ty), p), ty,
      Equal.cong(Nat, Nat, z => Nat.sub(z, p), Nat.add(Nat.mul(oy, s), ky), Nat.add(p, ty), ey),
      sub_self_add(p, ty)))

# PROOF (p_ix_win): the same for the source column
def p_ix_win(+ch: Nat, +ky: Nat, +kx: Nat, +a: Nat, +b: Nat, +k: Nat, +ox: Nat, +s: Nat, +p: Nat, +tx: Nat,
  +e1: {k == Nat.add(1n, Nat.add(ky, a)) : Nat},
  +e2: {k == Nat.add(1n, Nat.add(kx, b)) : Nat},
  +ex: {Nat.add(Nat.mul(ox, s), kx) == Nat.add(p, tx) : Nat}) ->
  {T.p_ix(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), ox, k, p, s) == tx : Nat}:
  Equal.trans(Nat, Nat.sub(Nat.add(Nat.mul(ox, s), T.p_kx(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)), p), Nat.sub(Nat.add(Nat.mul(ox, s), kx), p), tx,
    Equal.cong(Nat, Nat, z => Nat.sub(Nat.add(Nat.mul(ox, s), z), p), T.p_kx(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k), kx,
      p_kx_ks(ch, ky, kx, a, b, k, e1, e2)),
    Equal.trans(Nat, Nat.sub(Nat.add(Nat.mul(ox, s), kx), p), Nat.sub(Nat.add(p, tx), p), tx,
      Equal.cong(Nat, Nat, z => Nat.sub(z, p), Nat.add(Nat.mul(ox, s), kx), Nat.add(p, tx), ex),
      sub_self_add(p, tx)))

# PROOF (conv_roundtrip_window): p_ch, p_ky and p_kx are the slot's, and p_iy/p_ix are the window's coordinate
# minus the padding: the source cell is the one the output position covers, channel and all.
def Laws.conv_roundtrip_window(n, oy, ox, ch, ky, kx, h, w, c, k, p, s, a, b, ty, tx, e1, e2, ey, ex):
  Equal.cong(Nat, U32, z => U32.from_nat(z),
    Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), T.p_iy(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), oy, k, p, s)), w), T.p_ix(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), ox, k, p, s)), c), T.p_ch(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)),
    Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), ty), w), tx), c), ch),
    Equal.trans(Nat,
      Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), T.p_iy(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), oy, k, p, s)), w), T.p_ix(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), ox, k, p, s)), c), T.p_ch(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)),
      Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), ty), w), T.p_ix(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), ox, k, p, s)), c), T.p_ch(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)),
      Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), ty), w), tx), c), ch),
      Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), z), w), T.p_ix(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), ox, k, p, s)), c), T.p_ch(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)), T.p_iy(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), oy, k, p, s), ty, p_iy_win(ch, ky, kx, a, b, k, oy, s, p, ty, e1, e2, ey)),
      Equal.trans(Nat,
        Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), ty), w), T.p_ix(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), ox, k, p, s)), c), T.p_ch(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)),
        Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), ty), w), tx), c), T.p_ch(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)),
        Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), ty), w), tx), c), ch),
        Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), ty), w), z), c), T.p_ch(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k)), T.p_ix(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), ox, k, p, s), tx, p_ix_win(ch, ky, kx, a, b, k, ox, s, p, tx, e1, e2, ex)),
        Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(Nat.add(Nat.mul(Nat.add(Nat.mul(n, h), ty), w), tx), c), z), T.p_ch(Nat.add(Nat.mul(Nat.add(Nat.mul(ch, k), ky), k), kx), k), ch, p_ch_ks(ch, ky, kx, a, b, k, e1, e2)))))

# PROOF (conv_roundtrip_ks): the window law at s = k and p = 0, where the source row is oy*k + ky (0 + x = x), so
# the narrower law is an instance of the general one, not a second proof.
def Laws.conv_roundtrip_ks(n, oy, ox, ch, ky, kx, h, w, c, k, a, b, e1, e2):
  Laws.conv_roundtrip_window(n, oy, ox, ch, ky, kx, h, w, c, k, 0n, k, a, b,
    Nat.add(Nat.mul(oy, k), ky), Nat.add(Nat.mul(ox, k), kx), e1, e2, {==}, {==})

# Tile's laws (BendTorch#19): the row broadcast, and the backward as the sum of the tile's rows
# =====================================================================================================

# PROOF (tile_row): Nat.div(a, 1+s) is fst(go(a, s, 0, 0)); the i whole blocks of 1+s leave go(j, s, i, 0), and with
# s = j + a a remainder j does not complete another block.
def Laws.tile_row(i, s, j, a, es):
  Equal.trans(Nat,
    T.tile_row_of(Nat.add(1n, s), Nat.add(Nat.mul(i, Nat.add(1n, s)), j)),
    Pair.fst(Nat, Nat, Nat.divmod.go(j, s, Nat.add(i, 0n), 0n)),
    i,
    Equal.cong(Nat & Nat, Nat, p => Pair.fst(Nat, Nat, p),
      Nat.divmod.go(Nat.add(Nat.mul(i, Nat.add(1n, s)), j), s, 0n, 0n),
      Nat.divmod.go(j, s, Nat.add(i, 0n), 0n), div_blocks(i, s, j, 0n)),
    Equal.trans(Nat, Pair.fst(Nat, Nat, Nat.divmod.go(j, s, Nat.add(i, 0n), 0n)),
      Pair.fst(Nat, Nat, Nat.divmod.go(j, Nat.add(j, a), Nat.add(i, 0n), 0n)), i,
      Equal.cong(Nat, Nat, z => Pair.fst(Nat, Nat, Nat.divmod.go(j, z, Nat.add(i, 0n), 0n)), s, Nat.add(j, a), es),
      Equal.trans(Nat, Pair.fst(Nat, Nat, Nat.divmod.go(j, Nat.add(j, a), Nat.add(i, 0n), 0n)), Nat.add(i, 0n), i,
        div_rest(j, a, Nat.add(i, 0n), 0n),
        NL.add_zero(i))))

# PROOF (tile_sum): the cell is (input row)*c + k, and tile_row says the input row of every row of the tile is i
def Laws.tile_sum(c, i, s, j, a, k, es):
  Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(z, c), k),
    T.tile_row_of(Nat.add(1n, s), Nat.add(Nat.mul(i, Nat.add(1n, s)), j)), i,
    Laws.tile_row(i, s, j, a, es))

# RoPE2d's laws (BendTorch#18): the tiling of a head, and RoPE as the tw = 1 case
# =====================================================================================================

# a*2 == a + a: mul counts 2 as 1 + 1, and one more mul peels 1 into a + 0
def mul2(+a: Nat) -> {Nat.mul(a, 2n) == Nat.add(a, a) : Nat}:
  Equal.trans(Nat, Nat.mul(a, 2n), Nat.add(a, Nat.mul(a, 1n)), Nat.add(a, a),
    NL.mul_succ(a, 1n),
    Equal.trans(Nat, Nat.add(a, Nat.mul(a, 1n)), Nat.add(a, Nat.add(a, 0n)), Nat.add(a, a),
      Equal.cong(Nat, Nat, z => Nat.add(a, z), Nat.mul(a, 1n), Nat.add(a, 0n),
        Equal.trans(Nat, Nat.mul(a, 1n), Nat.add(a, Nat.mul(a, 0n)), Nat.add(a, 0n),
          NL.mul_succ(a, 0n),
          Equal.cong(Nat, Nat, z => Nat.add(a, z), Nat.mul(a, 0n), 0n, NL.mul_zero(a)))),
      Equal.cong(Nat, Nat, z => Nat.add(a, z), Nat.add(a, 0n), a, NL.add_zero(a))))

# PROOF (rope2_partition): (B + 2*hy) + j = (B + (hy + j)) + hy, with 2*hy unfolded and the two sides regrouped
def Laws.rope2_partition(w, hy, hx, r, head, j):
  Equal.trans(Nat,
    Nat.add(Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.mul(hy, 2n)), j),
    Nat.add(Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(hy, hy)), j),
    Nat.add(Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(hy, j)), hy),
    Equal.cong(Nat, Nat,
      z => Nat.add(Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), z), j),
      Nat.mul(hy, 2n), Nat.add(hy, hy), mul2(hy)),
    Equal.trans(Nat,
      Nat.add(Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(hy, hy)), j),
      Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(Nat.add(hy, hy), j)),
      Nat.add(Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(hy, j)), hy),
      Equal.sym(Nat,
        Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(Nat.add(hy, hy), j)),
        Nat.add(Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(hy, hy)), j),
        NL.add_assoc(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(hy, hy), j)),
      Equal.trans(Nat,
        Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(Nat.add(hy, hy), j)),
        Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(Nat.add(hy, j), hy)),
        Nat.add(Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(hy, j)), hy),
        Equal.cong(Nat, Nat, z => Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), z),
          Nat.add(Nat.add(hy, hy), j), Nat.add(Nat.add(hy, j), hy),
          Equal.trans(Nat, Nat.add(Nat.add(hy, hy), j), Nat.add(hy, Nat.add(hy, j)), Nat.add(Nat.add(hy, j), hy),
            Equal.sym(Nat, Nat.add(hy, Nat.add(hy, j)), Nat.add(Nat.add(hy, hy), j), NL.add_assoc(hy, hy, j)),
            Equal.trans(Nat, Nat.add(hy, Nat.add(hy, j)), Nat.add(hy, Nat.add(j, hy)), Nat.add(Nat.add(hy, j), hy),
              Equal.cong(Nat, Nat, z => Nat.add(hy, z), Nat.add(hy, j), Nat.add(j, hy), NL.add_comm(hy, j)),
              NL.add_assoc(hy, j, hy)))),
        NL.add_assoc(Nat.add(Nat.mul(r, w), Nat.mul(head, T.rope2_ht(hy, hx))), Nat.add(hy, j), hy))))

# PROOF (rope2_is_rope): half_x = 0 leaves the head at 2*half numbers, and 2*half = half + half
def Laws.rope2_is_rope(w, half, r, head, j):
  Equal.cong(Nat, Nat,
    z => Nat.add(Nat.add(Nat.mul(r, w), Nat.mul(head, z)), j),
    Nat.add(Nat.mul(half, 2n), 0n), Nat.add(half, half),
    Equal.trans(Nat, Nat.add(Nat.mul(half, 2n), 0n), Nat.mul(half, 2n), Nat.add(half, half),
      NL.add_zero(Nat.mul(half, 2n)), mul2(half)))

# PROOF (rope2_is_rope_tab): divide by 1 and multiply by 1 disappear, so both entries are (r mod th)*half + j
def Laws.rope2_is_rope_tab(half, r, j, th):
  Equal.trans(Nat,
    Nat.add(Nat.mul(Nat.div(Nat.mod(r, Nat.mul(th, 1n)), 1n), half), j),
    Nat.add(Nat.mul(Nat.mod(r, Nat.mul(th, 1n)), half), j),
    Nat.add(Nat.mul(Nat.mod(r, th), half), j),
    Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(z, half), j),
      Nat.div(Nat.mod(r, Nat.mul(th, 1n)), 1n), Nat.mod(r, Nat.mul(th, 1n)),
      div_one(Nat.mod(r, Nat.mul(th, 1n)))),
    Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(z, half), j),
      Nat.mod(r, Nat.mul(th, 1n)), Nat.mod(r, th),
      Equal.cong(Nat, Nat, z => Nat.mod(r, z), Nat.mul(th, 1n), th, NL.mul_one_r(th))))

# MaxPool2d's count (BendTorch#39): q whole blocks of s = 1 + r + a numbers (div_blocks) and the r
# left over do not complete another one (div_rest); the +1 is the window at the block's start.
def Laws.mp_count(q, r, a, s, sr):
  +sp = Nat.add(r, a)
  Equal.cong(Nat, Nat, z => Nat.add(z, 1n),
    Nat.div(Nat.add(Nat.mul(q, s), r), s), q,
    Equal.trans(Nat,
      Nat.div(Nat.add(Nat.mul(q, s), r), s),
      Nat.div(Nat.add(Nat.mul(q, 1n+sp), r), 1n+sp),
      q,
      Equal.cong(Nat, Nat, z => Nat.div(Nat.add(Nat.mul(q, z), r), z), s, Nat.add(1n, sp), sr),
      Equal.trans(Nat,
        Nat.div(Nat.add(Nat.mul(q, 1n+sp), r), 1n+sp),
        Pair.fst(Nat, Nat, Nat.divmod.go(r, sp, Nat.add(q, 0n), 0n)),
        q,
        Equal.cong(Nat & Nat, Nat, z => Pair.fst(Nat, Nat, z),
          Nat.divmod.go(Nat.add(Nat.mul(q, 1n+sp), r), sp, 0n, 0n),
          Nat.divmod.go(r, sp, Nat.add(q, 0n), 0n),
          div_blocks(q, sp, r, 0n)),
        Equal.trans(Nat,
          Pair.fst(Nat, Nat, Nat.divmod.go(r, sp, Nat.add(q, 0n), 0n)),
          Nat.add(q, 0n),
          q,
          div_rest(r, a, Nat.add(q, 0n), 0n),
          NL.add_zero(q)))))

# MaxPool2d's scatter (BendTorch#39): the write cell is base + plane·c with base = image·h·w·c + ch,
# which is mp_flat's (image·h·w + plane)·c + ch once the product is distributed and regrouped.
def Laws.mp_scatter(c, h, w, ch, image, row, col, ky, kx):
  +A = Nat.mul(Nat.mul(image, h), w)
  +B = Nat.add(Nat.mul(Nat.add(row, ky), w), Nat.add(col, kx))
  +AC = Nat.mul(A, c)
  +BC = Nat.mul(B, c)
  Equal.trans(Nat,
    Nat.add(Nat.mul(Nat.add(Nat.mul(image, Nat.mul(h, w)), B), c), ch),
    Nat.add(Nat.mul(Nat.add(A, B), c), ch),
    Nat.add(Nat.add(AC, ch), BC),
    Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(Nat.add(z, B), c), ch),
      Nat.mul(image, Nat.mul(h, w)), A,
      NL.mul_assoc(image, h, w)),
    Equal.trans(Nat,
      Nat.add(Nat.mul(Nat.add(A, B), c), ch),
      Nat.add(Nat.add(AC, BC), ch),
      Nat.add(Nat.add(AC, ch), BC),
      Equal.cong(Nat, Nat, z => Nat.add(z, ch), Nat.mul(Nat.add(A, B), c), Nat.add(AC, BC),
        Equal.sym(Nat, Nat.add(AC, BC), Nat.mul(Nat.add(A, B), c), NL.mul_dist(A, B, c))),
      Equal.trans(Nat,
        Nat.add(Nat.add(AC, BC), ch),
        Nat.add(AC, Nat.add(BC, ch)),
        Nat.add(Nat.add(AC, ch), BC),
        Equal.sym(Nat, Nat.add(AC, Nat.add(BC, ch)), Nat.add(Nat.add(AC, BC), ch),
          NL.add_assoc(AC, BC, ch)),
        Equal.trans(Nat,
          Nat.add(AC, Nat.add(BC, ch)),
          Nat.add(AC, Nat.add(ch, BC)),
          Nat.add(Nat.add(AC, ch), BC),
          Equal.cong(Nat, Nat, z => Nat.add(AC, z), Nat.add(BC, ch), Nat.add(ch, BC),
            NL.add_comm(BC, ch)),
          NL.add_assoc(AC, ch, BC)))))

# =====================================================================================================
# Conv1d's laws (BendTorch#43): gathered element count and window round trip with groups and dilation
# =====================================================================================================

def gather1d_len(+left: Nat, +j: Nat, +n: Nat, +t: Nat, +g: Nat, +cg: Nat, +k: Nat, +p: Nat, +s: Nat, +d: Nat, +ot: Nat, +cgk: Nat, rc: Array<F32> & F32, +acc: List<&2, F32>) -> {List.length(&2, F32, T.gl_out(T.gather1d(left, j, n, t, g, cg, k, p, s, d, ot, cgk, rc, acc))) == Nat.add(left, List.length(&2, F32, acc)) : Nat}:
  match left rc:
    case 0n Tuple{arr, v}:
      rev_len(acc)
    case 1n Tuple{arr, v}:
      rev_len(Con{v, acc})
    case 2n+rest Tuple{arr, +v}:
      +j2 = Nat.add(j, 1n)
      +row = Nat.div(j2, cgk)
      +i = Nat.mod(j2, cgk)
      +m = Nat.mul(n, ot)
      +gr = Nat.div(row, m)
      +pos = Nat.mod(row, m)
      +b = Nat.div(pos, ot)
      +ox = Nat.mod(pos, ot)
      Equal.trans(Nat,
        List.length(&2, F32, T.gl_out(T.gather1d(1n+rest, j2, n, t, g, cg, k, p, s, d, ot, cgk,
          T.p_rc(Bool.and(Nat.is_lt(gr, g), T.p1_ok(i, ox, t, k, p, s, d)), arr, T.p1_src(i, gr, b, ox, t, g, cg, k, p, s, d)), Con{v, acc}))),
        Nat.add(1n+rest, Nat.add(1n, List.length(&2, F32, acc))),
        Nat.add(2n+rest, List.length(&2, F32, acc)),
        gather1d_len(1n+rest, j2, n, t, g, cg, k, p, s, d, ot, cgk,
          T.p_rc(Bool.and(Nat.is_lt(gr, g), T.p1_ok(i, ox, t, k, p, s, d)), arr, T.p1_src(i, gr, b, ox, t, g, cg, k, p, s, d)), Con{v, acc}),
        Equal.trans(Nat,
          Nat.add(1n+rest, Nat.add(1n, List.length(&2, F32, acc))),
          Nat.add(1n, Nat.add(1n+rest, List.length(&2, F32, acc))),
          Nat.add(Nat.add(1n, 1n+rest), List.length(&2, F32, acc)),
          Equal.sym(Nat, Nat.add(1n, Nat.add(1n+rest, List.length(&2, F32, acc))), Nat.add(1n+rest, Nat.add(1n, List.length(&2, F32, acc))), NL.add_succ(1n+rest, List.length(&2, F32, acc))),
          Equal.sym(Nat, Nat.add(Nat.add(1n, 1n+rest), List.length(&2, F32, acc)), Nat.add(1n, Nat.add(1n+rest, List.length(&2, F32, acc))), NL.add_assoc(1n, 1n+rest, List.length(&2, F32, acc)))))

# PROOF (im2col1d_rows): im2col1d_n gathers one number per step over the flat count g·n·ot·cg·k.
def Laws.im2col1d_rows(n, t, g, cg, k1, p, s, d1, arr):
  +k = Nat.add(1n, k1)
  +d = Nat.add(1n, d1)
  +ot = T.ocount(t, p, T.c1eff(k1, d1), s)
  +cgk = Nat.mul(cg, k)
  +tot = Nat.mul(Nat.mul(g, Nat.mul(n, ot)), cgk)
  Equal.trans(Nat, List.length(&2, F32, T.im2col1d_n(n, t, g, cg, k1, p, s, d1, arr)), Nat.add(tot, 0n), tot,
    gather1d_len(tot, 0n, n, t, g, cg, k, p, s, d, ot, cgk,
      T.p_rc(Bool.and(Nat.is_lt(0n, g), T.p1_ok(0n, 0n, t, k, p, s, d)), arr, T.p1_src(0n, 0n, 0n, 0n, t, g, cg, k, p, s, d)), Nil{}),
    NL.add_zero(tot))

def p1_ix_win(+lc: Nat, +kt: Nat, +a: Nat, +k: Nat, +ox: Nat, +s: Nat, +d: Nat, +p: Nat, +tx: Nat,
  +e1: {k == Nat.add(1n, Nat.add(kt, a)) : Nat},
  +ex: {Nat.add(Nat.mul(ox, s), Nat.mul(kt, d)) == Nat.add(p, tx) : Nat}) ->
  {T.p1_ix(Nat.add(Nat.mul(lc, k), kt), ox, k, p, s, d) == tx : Nat}:
  Equal.trans(Nat,
    Nat.sub(Nat.add(Nat.mul(ox, s), Nat.mul(T.p1_kt(Nat.add(Nat.mul(lc, k), kt), k), d)), p),
    Nat.sub(Nat.add(Nat.mul(ox, s), Nat.mul(kt, d)), p),
    tx,
    Equal.cong(Nat, Nat, z => Nat.sub(Nat.add(Nat.mul(ox, s), Nat.mul(z, d)), p),
      T.p1_kt(Nat.add(Nat.mul(lc, k), kt), k), kt, inner_mod(lc, kt, a, k, e1)),
    Equal.trans(Nat,
      Nat.sub(Nat.add(Nat.mul(ox, s), Nat.mul(kt, d)), p),
      Nat.sub(Nat.add(p, tx), p),
      tx,
      Equal.cong(Nat, Nat, z => Nat.sub(z, p), Nat.add(Nat.mul(ox, s), Nat.mul(kt, d)), Nat.add(p, tx), ex),
      sub_self_add(p, tx)))

# PROOF (conv1d_roundtrip_window): p1_lc and p1_kt decode lc·k + kt back to lc and kt, and p1_ix subtracts p from ox·s + kt·d.
def Laws.conv1d_roundtrip_window(gr, b, ox, lc, kt, t, g, cg, k, p, s, d, a, tx, kt_lt, pos_in):
  +slot = Nat.add(Nat.mul(lc, k), kt)
  Equal.cong(Nat, U32, z => U32.from_nat(z),
    Nat.add(Nat.mul(Nat.add(Nat.mul(b, t), T.p1_ix(slot, ox, k, p, s, d)), Nat.mul(g, cg)), Nat.add(Nat.mul(gr, cg), T.p1_lc(slot, k))),
    Nat.add(Nat.mul(Nat.add(Nat.mul(b, t), tx), Nat.mul(g, cg)), Nat.add(Nat.mul(gr, cg), lc)),
    Equal.trans(Nat,
      Nat.add(Nat.mul(Nat.add(Nat.mul(b, t), T.p1_ix(slot, ox, k, p, s, d)), Nat.mul(g, cg)), Nat.add(Nat.mul(gr, cg), T.p1_lc(slot, k))),
      Nat.add(Nat.mul(Nat.add(Nat.mul(b, t), tx), Nat.mul(g, cg)), Nat.add(Nat.mul(gr, cg), T.p1_lc(slot, k))),
      Nat.add(Nat.mul(Nat.add(Nat.mul(b, t), tx), Nat.mul(g, cg)), Nat.add(Nat.mul(gr, cg), lc)),
      Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(Nat.add(Nat.mul(b, t), z), Nat.mul(g, cg)), Nat.add(Nat.mul(gr, cg), T.p1_lc(slot, k))),
        T.p1_ix(slot, ox, k, p, s, d), tx, p1_ix_win(lc, kt, a, k, ox, s, d, p, tx, kt_lt, pos_in)),
      Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(Nat.add(Nat.mul(b, t), tx), Nat.mul(g, cg)), Nat.add(Nat.mul(gr, cg), z)),
        T.p1_lc(slot, k), lc, inner_div(lc, kt, a, k, kt_lt))))

# ---- Conv1d geometry guard and runtime-mask witness bridges ----

def c1_lt_sub_add(+a: Nat, +b: Nat, e: {True{} == Nat.is_lt(a, b) : Bool}) -> {Nat.add(Nat.sub(b, a), a) == b : Nat}:
  match a b:
    case 0n 0n:
      Empty.absurd({Nat.add(Nat.sub(0n, 0n), 0n) == 0n : Nat}, false_true(Equal.sym(Bool, True{}, False{}, e)))
    case 0n 1n+bp:
      NL.add_zero(1n+bp)
    case 1n+ap 0n:
      Empty.absurd({Nat.add(Nat.sub(0n, 1n+ap), 1n+ap) == 0n : Nat}, false_true(Equal.sym(Bool, True{}, False{}, e)))
    case 1n+ap 1n+bp:
      +d = Nat.sub(bp, ap)
      Equal.trans(Nat, Nat.add(d, 1n+ap), 1n+Nat.add(d, ap), 1n+bp,
        Equal.sym(Nat, 1n+Nat.add(d, ap), Nat.add(d, 1n+ap), NL.add_succ(d, ap)),
        Equal.cong(Nat, Nat, z => 1n+z, Nat.add(d, ap), bp, c1_lt_sub_add(ap, bp, e)))

def c1_lt_sub_pos(+a: Nat, +b: Nat, e: {True{} == Nat.is_lt(a, b) : Bool}) -> {Nat.is_lt(0n, Nat.sub(b, a)) == True{} : Bool}:
  match a b:
    case 0n 0n:
      Empty.absurd({Nat.is_lt(0n, Nat.sub(0n, 0n)) == True{} : Bool}, false_true(Equal.sym(Bool, True{}, False{}, e)))
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      Empty.absurd({Nat.is_lt(0n, Nat.sub(0n, 1n+ap)) == True{} : Bool}, false_true(Equal.sym(Bool, True{}, False{}, e)))
    case 1n+ap 1n+bp:
      c1_lt_sub_pos(ap, bp, e)

# PROOF (conv1d_c1len_exact): a < b implies (b - a) + a == b, so c1len + 2p == eff_k + ts.
def Laws.conv1d_c1len_exact(k1, d1, ts, p, e):
  c1_lt_sub_add(Nat.mul(2n, p), Nat.add(T.c1eff(k1, d1), ts), e)

# PROOF (conv1d_c1len_pos): a < b implies 0 < b - a, so c1len >= 1.
def Laws.conv1d_c1len_pos(k1, d1, ts, p, e):
  c1_lt_sub_pos(Nat.mul(2n, p), Nat.add(T.c1eff(k1, d1), ts), e)

# PROOF (conv1d_c1out_exact): substituting c1len + 2p == eff_k + ts into ocount cancels eff_k by sub_self_add.
def Laws.conv1d_c1out_exact(k1, d1, ts, p, s1, e):
  +ek = T.c1eff(k1, d1)
  +s = Nat.add(1n, s1)
  Equal.cong(Nat, Nat, z => Nat.add(Nat.div(z, s), 1n),
    Nat.sub(Nat.add(T.c1len(k1, d1, ts, p), Nat.mul(2n, p)), ek), ts,
    Equal.trans(Nat,
      Nat.sub(Nat.add(T.c1len(k1, d1, ts, p), Nat.mul(2n, p)), ek),
      Nat.sub(Nat.add(ek, ts), ek), ts,
      Equal.cong(Nat, Nat, z => Nat.sub(z, ek),
        Nat.add(T.c1len(k1, d1, ts, p), Nat.mul(2n, p)), Nat.add(ek, ts),
        Laws.conv1d_c1len_exact(k1, d1, ts, p, e)),
      sub_self_add(ek, ts)))

# Slack left in Nat.divmod.go's current block at the end of the scan.
def c1_slack(+n: Nat, +m: Nat, +r: Nat) -> Nat:
  match n:
    case 0n: m
    case 1n+np:
      match m:
        case 0n: c1_slack(np, r, 0n)
        case 1n+mp: c1_slack(np, mp, 1n+r)

def c1_divmod_inv(+n: Nat, +m: Nat, +d: Nat, +r: Nat) ->
  {Nat.add(r, m) == Nat.add(Pair.snd(Nat, Nat, Nat.divmod.go(n, m, d, r)), c1_slack(n, m, r)) : Nat}:
  match n:
    case 0n: {==}
    case 1n+np:
      match m:
        case 0n:
          Equal.trans(Nat, Nat.add(r, 0n), r,
            Nat.add(Pair.snd(Nat, Nat, Nat.divmod.go(np, r, 1n+d, 0n)), c1_slack(np, r, 0n)),
            NL.add_zero(r), c1_divmod_inv(np, r, 1n+d, 0n))
        case 1n+mp:
          Equal.trans(Nat, Nat.add(r, 1n+mp), Nat.add(1n+r, mp),
            Nat.add(Pair.snd(Nat, Nat, Nat.divmod.go(np, mp, d, 1n+r)), c1_slack(np, mp, 1n+r)),
            Equal.sym(Nat, Nat.add(1n+r, mp), Nat.add(r, 1n+mp), NL.add_succ(r, mp)),
            c1_divmod_inv(np, mp, d, 1n+r))

# Exact kt_lt witness for conv1d_roundtrip_window: 1 + k1 == 1 + (p1_kt(i, 1+k1) + slack).
def c1_kt_lt(+i: Nat, +k1: Nat) ->
  {1n+k1 == Nat.add(1n, Nat.add(T.p1_kt(i, 1n+k1), c1_slack(i, k1, 0n))) : Nat}:
  Equal.cong(Nat, Nat, z => 1n+z, k1, Nat.add(T.p1_kt(i, 1n+k1), c1_slack(i, k1, 0n)),
    c1_divmod_inv(i, k1, 0n, 0n))

def c1_lt_add_succ(+x: Nat, +y: Nat) -> {Nat.is_lt(x, 1n+Nat.add(x, y)) == True{} : Bool}:
  match x:
    case 0n: {==}
    case 1n+xp: c1_lt_add_succ(xp, y)

# PROOF (conv1d_kt_lt): c1_kt_lt supplies slack with 1 + k1 == 1 + (p1_kt + slack), so p1_kt < 1 + k1.
def Laws.conv1d_kt_lt(i, k1):
  Equal.trans(Bool,
    Nat.is_lt(T.p1_kt(i, 1n+k1), 1n+k1),
    Nat.is_lt(T.p1_kt(i, 1n+k1), 1n+Nat.add(T.p1_kt(i, 1n+k1), c1_slack(i, k1, 0n))),
    True{},
    Equal.cong(Nat, Bool, z => Nat.is_lt(T.p1_kt(i, 1n+k1), z),
      1n+k1, 1n+Nat.add(T.p1_kt(i, 1n+k1), c1_slack(i, k1, 0n)), c1_kt_lt(i, k1)),
    c1_lt_add_succ(T.p1_kt(i, 1n+k1), c1_slack(i, k1, 0n)))

# Block rollover step for Nat.divmod.go conservation: v + (r + (1 + n)) == (k + v) + n when k == 1 + r.
def c1_rollover(+v: Nat, +r: Nat, +n: Nat, +k: Nat, kr: {k == 1n+r : Nat}) ->
  {Nat.add(v, Nat.add(r, 1n+n)) == Nat.add(Nat.add(k, v), n) : Nat}:
  Equal.trans(Nat, Nat.add(v, Nat.add(r, 1n+n)), Nat.add(v, Nat.add(1n+r, n)), Nat.add(Nat.add(k, v), n),
    Equal.cong(Nat, Nat, z => Nat.add(v, z), Nat.add(r, 1n+n), Nat.add(1n+r, n),
      Equal.sym(Nat, Nat.add(1n+r, n), Nat.add(r, 1n+n), NL.add_succ(r, n))),
    Equal.trans(Nat, Nat.add(v, Nat.add(1n+r, n)), Nat.add(Nat.add(v, 1n+r), n), Nat.add(Nat.add(k, v), n),
      NL.add_assoc(v, 1n+r, n),
      Equal.cong(Nat, Nat, z => Nat.add(z, n), Nat.add(v, 1n+r), Nat.add(k, v),
        Equal.trans(Nat, Nat.add(v, 1n+r), Nat.add(1n+r, v), Nat.add(k, v),
          NL.add_comm(v, 1n+r), Equal.cong(Nat, Nat, z => Nat.add(z, v), 1n+r, k, Equal.sym(Nat, k, 1n+r, kr))))))

def c1_combine(+k: Nat, dm: Nat & Nat) -> Nat:
  match dm:
    case Tuple{q, r}: Nat.add(Nat.mul(q, k), r)

def c1_conserve(+n: Nat, +m: Nat, +d: Nat, +r: Nat, +k1: Nat, +e: {k1 == Nat.add(r, m) : Nat}) ->
  {Nat.add(Nat.mul(d, 1n+k1), Nat.add(r, n)) == c1_combine(1n+k1, Nat.divmod.go(n, m, d, r)) : Nat}:
  match n:
    case 0n:
      Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(d, 1n+k1), z), Nat.add(r, 0n), r, NL.add_zero(r))
    case 1n+np:
      match m:
        case 0n:
          +kr = Equal.trans(Nat, k1, Nat.add(r, 0n), r, e, NL.add_zero(r))
          Equal.trans(Nat, Nat.add(Nat.mul(d, 1n+k1), Nat.add(r, 1n+np)), Nat.add(Nat.mul(1n+d, 1n+k1), np),
            c1_combine(1n+k1, Nat.divmod.go(np, r, 1n+d, 0n)),
            c1_rollover(Nat.mul(d, 1n+k1), r, np, 1n+k1, Equal.cong(Nat, Nat, z => 1n+z, k1, r, kr)),
            c1_conserve(np, r, 1n+d, 0n, k1, kr))
        case 1n+mp:
          Equal.trans(Nat, Nat.add(Nat.mul(d, 1n+k1), Nat.add(r, 1n+np)), Nat.add(Nat.mul(d, 1n+k1), Nat.add(1n+r, np)),
            c1_combine(1n+k1, Nat.divmod.go(np, mp, d, 1n+r)),
            Equal.cong(Nat, Nat, z => Nat.add(Nat.mul(d, 1n+k1), z), Nat.add(r, 1n+np), Nat.add(1n+r, np),
              Equal.sym(Nat, Nat.add(1n+r, np), Nat.add(r, 1n+np), NL.add_succ(r, np))),
            c1_conserve(np, mp, d, 1n+r, k1, Equal.trans(Nat, k1, Nat.add(r, 1n+mp), Nat.add(1n+r, mp), e,
              Equal.sym(Nat, Nat.add(1n+r, mp), Nat.add(r, 1n+mp), NL.add_succ(r, mp)))))

def c1_components(+k: Nat, dm: Nat & Nat) ->
  {c1_combine(k, dm) == Nat.add(Nat.mul(Pair.fst(Nat, Nat, dm), k), Pair.snd(Nat, Nat, dm)) : Nat}:
  match dm:
    case Tuple{q, r}: {==}

# PROOF (conv1d_slot_decode): Nat.divmod.go conserves d·k + r + n, so i == p1_lc(i, 1+k1)·(1+k1) + p1_kt(i, 1+k1).
def Laws.conv1d_slot_decode(i, k1):
  +k = Nat.add(1n, k1)
  Equal.trans(Nat, i, c1_combine(k, Nat.divmod.go(i, k1, 0n, 0n)),
    Nat.add(Nat.mul(T.p1_lc(i, k), k), T.p1_kt(i, k)),
    c1_conserve(i, k1, 0n, 0n, k1, {==}), c1_components(k, Nat.divmod.go(i, k1, 0n, 0n)))

def c1_and_l(+a: Bool, +b: Bool, e: {Bool.and(a, b) == True{} : Bool}) -> {a == True{} : Bool}:
  match a:
    case False{}: e
    case True{}: {==}

def c1_and_r(+a: Bool, +b: Bool, e: {Bool.and(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case False{}: Empty.absurd({b == True{} : Bool}, false_true(e))
    case True{}: e

def c1_undo_sub(+p: Nat, +x: Nat, e: {Nat.is_le(p, x) == True{} : Bool}) -> {x == Nat.add(p, Nat.sub(x, p)) : Nat}:
  match p x:
    case 0n 0n: {==}
    case 0n 1n+xp: {==}
    case 1n+pp 0n: Empty.absurd({0n == Nat.add(1n+pp, Nat.sub(0n, 1n+pp)) : Nat}, false_true(e))
    case 1n+pp 1n+xp:
      Equal.cong(Nat, Nat, z => 1n+z, xp, Nat.add(pp, Nat.sub(xp, pp)), c1_undo_sub(pp, xp, e))

def c1_pos(+i: Nat, +ox: Nat, +k: Nat, +s: Nat, +d: Nat) -> Nat:
  Nat.add(Nat.mul(ox, s), Nat.mul(T.p1_kt(i, k), d))

# PROOF (conv1d_ok_pos_in): the left conjunct of p1_ok gives p <= ox·s + p1_kt·d, so subtraction cancels cleanly.
def Laws.conv1d_ok_pos_in(i, ox, t, k, p, s, d, ok):
  +x = c1_pos(i, ox, k, s, d)
  c1_undo_sub(p, x, c1_and_l(Nat.is_le(p, x), Nat.is_lt(T.p1_ix(i, ox, k, p, s, d), t), ok))

# PROOF (conv1d_ok_tx_in): the right conjunct of p1_ok is directly p1_ix < t.
def Laws.conv1d_ok_tx_in(i, ox, t, k, p, s, d, ok):
  c1_and_r(Nat.is_le(p, c1_pos(i, ox, k, s, d)), Nat.is_lt(T.p1_ix(i, ox, k, p, s, d), t), ok)

# Type-checked witness-composition check: conv1d_slot_decode, c1_kt_lt and conv1d_ok_pos_in supply the exact
# hypotheses conv1d_roundtrip_window asks for from any slot i, positive k = 1 + k1 and true mask p1_ok.
def c1_window_from_ok(+i: Nat, +gr: Nat, +b: Nat, +ox: Nat, +t: Nat, +g: Nat, +cg: Nat, +k1: Nat, +p: Nat, +s: Nat, +d: Nat,
  ok: {T.p1_ok(i, ox, t, 1n+k1, p, s, d) == True{} : Bool}) ->
  {T.p1_src(i, gr, b, ox, t, g, cg, 1n+k1, p, s, d) ==
    U32.from_nat(Nat.add(Nat.mul(Nat.add(Nat.mul(b, t), T.p1_ix(i, ox, 1n+k1, p, s, d)), Nat.mul(g, cg)),
      Nat.add(Nat.mul(gr, cg), T.p1_lc(i, 1n+k1)))) : U32}:
  +k = Nat.add(1n, k1)
  +kt = T.p1_kt(i, k)
  +lc = T.p1_lc(i, k)
  +tx = T.p1_ix(i, ox, k, p, s, d)
  %Equal.sym(Nat, i, Nat.add(Nat.mul(lc, k), kt), Laws.conv1d_slot_decode(i, k1)) :
    {T.p1_src(_, gr, b, ox, t, g, cg, k, p, s, d) ==
      U32.from_nat(Nat.add(Nat.mul(Nat.add(Nat.mul(b, t), tx), Nat.mul(g, cg)), Nat.add(Nat.mul(gr, cg), lc))) : U32}
  Laws.conv1d_roundtrip_window(gr, b, ox, lc, kt, t, g, cg, k, p, s, d, c1_slack(i, k1, 0n), tx,
    c1_kt_lt(i, k1), Laws.conv1d_ok_pos_in(i, ox, t, k, p, s, d, ok))

# PROOF (conv2d_cimg_h_exact): a < b implies (b - a) + a == b, so cimg + 2p == k + hs.
def Laws.conv2d_cimg_h_exact(k, hs, p, eh):
  c1_lt_sub_add(Nat.mul(2n, p), Nat.add(k, hs), eh)

# PROOF (conv2d_cimg_h_pos): a < b implies 0 < b - a, so cimg >= 1.
def Laws.conv2d_cimg_h_pos(k, hs, p, eh):
  c1_lt_sub_pos(Nat.mul(2n, p), Nat.add(k, hs), eh)


# Extract 2p < span from the constructor guard. Subtracting this smaller number and adding it back is exact.
def Laws.convtranspose1d_length(n, cig, cog, t1, k1, p, s1, d1, op, e):
  +span = T.ct1span(t1, k1, s1, d1, op)
  +lt = Nat.is_lt(Nat.mul(2n, p), span)
  +dims = T.ct1dims(n, cig, cog, s1, d1, op)
  c1_lt_sub_add(Nat.mul(2n, p), span, Equal.sym(Bool, lt, True{},
    c1_and_l(lt, dims, Equal.sym(Bool, True{}, Bool.and(lt, dims), e))))
