"""Causal predictors and residual symbol mapping."""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray

def paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p-a), abs(p-b), abs(p-c)
    return a if pa <= pb and pa <= pc else (b if pb <= pc else c)

def predictor(kind: int, left: int, up: int, upper_left: int) -> int:
    if kind == 0: return left
    if kind == 1: return up
    if kind == 2: return (left + up) // 2
    if kind == 3: return paeth(left, up, upper_left)
    raise ValueError("unknown predictor")

def signed_to_unsigned(value: int) -> int:
    return 2 * value if value >= 0 else -2 * value - 1

def unsigned_to_signed(value: int) -> int:
    return value // 2 if value % 2 == 0 else -(value // 2) - 1

def build_residuals(samples: NDArray[np.int32]) -> tuple[NDArray[np.int64], NDArray[np.uint8]]:
    h, w, channels = samples.shape
    residuals = np.empty((h, w, channels), dtype=np.int64)
    modes = np.empty((h, w, channels), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            for ch in range(channels):
                left = int(samples[y, x-1, ch]) if x else 0
                up = int(samples[y-1, x, ch]) if y else 0
                ul = int(samples[y-1, x-1, ch]) if x and y else 0
                actual = int(samples[y, x, ch])
                candidates = [predictor(k, left, up, ul) for k in range(4)]
                k = min(range(4), key=lambda i: (abs(actual-candidates[i]), i))
                residuals[y, x, ch] = signed_to_unsigned(actual-candidates[k])
                modes[y, x, ch] = k
    return residuals, modes

def reconstruct(residuals: NDArray[np.int64], modes: NDArray[np.uint8]) -> NDArray[np.int32]:
    h, w, channels = residuals.shape
    samples = np.empty((h, w, channels), dtype=np.int32)
    for y in range(h):
        for x in range(w):
            for ch in range(channels):
                left = int(samples[y, x-1, ch]) if x else 0
                up = int(samples[y-1, x, ch]) if y else 0
                ul = int(samples[y-1, x-1, ch]) if x and y else 0
                pred = predictor(int(modes[y, x, ch]), left, up, ul)
                samples[y, x, ch] = pred + unsigned_to_signed(int(residuals[y, x, ch]))
    return samples
