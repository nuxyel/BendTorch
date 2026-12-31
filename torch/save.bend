# A safetensors writer: 8 bytes of little-endian header length, the JSON header padded with
# spaces to a multiple of 8, then every tensor's raw F32 data in header order.
#
#   S.save("model.safetensors", [S.TE{"w", "[3,2]", 6n, T.ml_list(3n, 2n, w)}, ...])
#
# Plain Bend over Base's File.write_bytes, so nothing here is foreign and no file that holds laws
# needs to be kept away from it. The cost is one list cell per byte (bendlang/bend#2381), which is
# fine for a small model; the format is exact and PyTorch reads it.
#
# The tensors are written in the order given. The names and shapes in the header are the only
# description PyTorch gets. Use distinct ASCII names without quotes, backslashes or control
# characters, and JSON arrays of nonnegative decimal dimensions for the shapes. This keeps
# String.length equal to the header's UTF-8 byte length without a JSON escaping pass.
import Base
import ./main.bend as T

# one tensor: its state-dict name, its shape as the JSON array ("[3,2]"), its number of cells
# (rows * cols, given so that no pass over the cells is needed to size it), and its cells row-major
type TE is Type:
  TE{name: String, shape: String, n: Nat, xs: List<&2, F32>}

# Prepend one word's bytes in reverse order so the entire payload needs one reversal.
def rev_word(+w: U32, acc: List<&2, U32>) -> List<&2, U32>:
  Con{U32.shrn(w, 24n),
    Con{U32.and(U32.shrn(w, 16n), 255),
      Con{U32.and(U32.shrn(w, 8n), 255), Con{U32.and(w, 255), acc}}}}

# eight little-endian bytes of a length below 2^32
def len8(+l: Nat) -> List<&2, U32>:
  List.reverse(&2, U32, Con{0, Con{0, Con{0, Con{0, rev_word(U32.from_nat(l), Nil{})}}}})

# the cells of xs prepended to the reversed payload
def data_of(xs: List<&2, F32>, +acc: List<&2, U32>) -> List<&2, U32>:
  match xs:
    case Nil{}:
      acc
    case Con{+x, t}:
      data_of(t, rev_word(T.bits(x), acc))

def cat(xs: List<String>, +acc: String) -> String:
  match xs:
    case Nil{}:
      acc
    case Con{+h, t}:
      cat(t, String.append(acc, h))

# "name":{"dtype":"F32","shape":[...],"data_offsets":[off,off+bytes]}
def entry(+name: String, +shape: String, +bytes: Nat, +off: Nat) -> String:
  cat(["\"", name, "\":{\"dtype\":\"F32\",\"shape\":", shape,
    ",\"data_offsets\":[", Nat.show(off), ",", Nat.show(Nat.add(off, bytes)), "]}"], "")

type PK is Type:
  PK{js: String, bs: List<&2, U32>, off: Nat}

# one tensor into the header body and the data, both carried in the accumulator
def pk_one(e: TE, +first: Bool, p: PK) -> PK:
  match e p:
    case TE{+name, +shape, +n, +xs} PK{+js, +bs, +off}:
      +sep = Bool.pick(String, first, "", ",")
      +bytes = Nat.mul(n, 4n)
      PK{String.append(String.append(js, sep), entry(name, shape, bytes, off)),
        data_of(xs, bs), Nat.add(off, bytes)}

def pack(es: List<TE>, +first: Bool, p: PK) -> PK:
  match es:
    case Nil{}:
      p
    case Con{h, t}:
      pack(t, False{}, pk_one(h, first, p))

def spaces(+k: Nat, +acc: String) -> String:
  match k:
    case 0n:
      acc
    case 1n+q:
      spaces(q, String.append(acc, " "))

def pad(+h: String) -> String:
  spaces(Nat.mod(Nat.sub(8n, Nat.mod(String.length(h), 8n)), 8n), h)

def open_w2(po: Result<&1, &1, U32 & String, File>) -> IO(File):
  match po:
    case Done{f}:
      IO.pure(File, f)
    case Fail{e}:
      IO.die(File, 1, "save: cannot open the file")

def open_w(path: String) -> IO(File):
  do IO<File>:
    po : Result<&1, &1, U32 & String, File> <- File.open(path, "w")
    open_w2(po)

def wr3(file: File, r: Result<&1, &1, U32 & String, Unit>) -> IO(File):
  match r:
    case Done{u}:
      IO.pure(File, file)
    case Fail{e}:
      IO.die(File, 1, "save: write failed")

def wr2(p: File & Result<&1, &1, U32 & String, Unit>) -> IO(File):
  match p:
    case Tuple{f, r}:
      wr3(f, r)

def wr(file: File, xs: List<&2, U32>) -> IO(File):
  do IO<File>:
    p : File & Result<&1, &1, U32 & String, Unit> <- File.write_bytes(file, xs)
    wr2(p)

def ws(file: File, text: String) -> IO(File):
  do IO<File>:
    p : File & Result<&1, &1, U32 & String, Unit> <- File.write(file, text)
    wr2(p)

def save3(path: String, +h: String, +n: Nat, bs: List<&2, U32>) -> IO(Unit):
  do IO<Unit>:
    f0 : File <- open_w(path)
    f1 : File <- wr(f0, len8(n))
    f2 : File <- ws(f1, h)
    f3 : File <- wr(f2, bs)
    File.close(f3)

def save2(path: String, p: PK) -> IO(Unit):
  match p:
    case PK{+js, +bs, +off}:
      +h = pad(String.append("{", String.append(js, "}")))
      save3(path, h, String.length(h), List.reverse(&2, U32, bs))

def save(path: String, es: List<TE>) -> IO(Unit):
  do IO<Unit>:
    p : PK <- IO.pure(PK, pack(es, True{}, PK{"", Nil{}, 0n}))
    save2(path, p)
