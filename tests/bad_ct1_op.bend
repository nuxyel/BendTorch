# Must not compile: output_padding=2 is neither below stride=2 nor below dilation=1.
# expect: - observed : False{}
import Base
import ../torch/main.bend as T

def bad() -> T.CT1NB(1n, 3n, 1n, 1n, 1n):
  T.ConvTranspose1dNB(1n, 0n, 1n, 1n, 0n, 0n, 0n, 1n, 0n, 2n, {==})

def main() -> Unit:
  Unit{}
