# Must not compile: Zero input channels per group cannot form a trainable convolution.
# expect: - observed : False{}
import Base
import ../torch/main.bend as T

def bad() -> T.CT1NB(1n, 1n, 0n, 1n, 1n):
  T.ConvTranspose1dNB(1n, 0n, 0n, 1n, 0n, 0n, 0n, 0n, 0n, 0n, {==})

def main() -> Unit:
  Unit{}
