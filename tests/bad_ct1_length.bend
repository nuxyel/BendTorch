# Must not compile: Cropping both borders of a two-tap kernel at t=1 leaves no output cells.
# expect: - observed : False{}
import Base
import ../torch/main.bend as T

def bad() -> T.CT1NB(1n, 0n, 1n, 1n, 2n):
  T.ConvTranspose1dNB(1n, 0n, 1n, 1n, 1n, 0n, 1n, 0n, 0n, 0n, {==})

def main() -> Unit:
  Unit{}
