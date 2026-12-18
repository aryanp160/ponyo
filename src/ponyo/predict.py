"""Causal predictors and reversible residual mapping."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .learned import LearnedPredictor


def paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else (b if pb <= pc else c)


def predictor(kind: int, left: int, up: int, upper_left: int) -> int:
    if kind == 0:
        return left
    if kind == 1:
        return up
    if kind == 2:
        return (left + up) // 2
    if kind == 3:
        return paeth(left, up, upper_left)
    raise ValueError("unknown predictor")


def signed_to_unsigned(value: int) -> int:
    return 2 * value if value >= 0 else -2 * value - 1


def unsigned_to_signed(value: int) -> int:
    return value // 2 if value % 2 == 0 else -(value // 2) - 1


def _base_choice(sample: int, left: int, up: int, upper_left: int) -> tuple[int, int]:
    candidates = [predictor(k, left, up, upper_left) for k in range(4)]
    kind = min(range(4), key=lambda index: (abs(sample - candidates[index]), index))
    return kind, candidates[kind]


def build_residuals(
    samples: NDArray[np.int32], model: LearnedPredictor | None = None
) -> tuple[NDArray[np.int64], NDArray[np.uint8]]:
    height, width, channels = samples.shape
    residuals = np.empty((height, width, channels), dtype=np.int64)
    modes = np.empty((height, width, channels), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            if model is not None and y > 0 and x > 0:
                prediction = model.predict_triplet(
                    samples[y, x - 1, :3], samples[y - 1, x, :3], samples[y - 1, x - 1, :3]
                )
            else:
                prediction = None
            for channel in range(channels):
                left = int(samples[y, x - 1, channel]) if x else 0
                up = int(samples[y - 1, x, channel]) if y else 0
                upper_left = int(samples[y - 1, x - 1, channel]) if x and y else 0
                if prediction is not None and channel < 3:
                    kind, estimate = 4, prediction[channel]
                else:
                    kind, estimate = _base_choice(
                        int(samples[y, x, channel]), left, up, upper_left
                    )
                residuals[y, x, channel] = signed_to_unsigned(
                    int(samples[y, x, channel]) - estimate
                )
                modes[y, x, channel] = kind
    return residuals, modes


def reconstruct(
    residuals: NDArray[np.int64],
    modes: NDArray[np.uint8],
    model: LearnedPredictor | None = None,
) -> NDArray[np.int32]:
    height, width, channels = residuals.shape
    samples = np.empty((height, width, channels), dtype=np.int32)
    for y in range(height):
        for x in range(width):
            if model is not None and y > 0 and x > 0:
                prediction = model.predict_triplet(
                    samples[y, x - 1, :3], samples[y - 1, x, :3], samples[y - 1, x - 1, :3]
                )
            else:
                prediction = None
            for channel in range(channels):
                kind = int(modes[y, x, channel])
                left = int(samples[y, x - 1, channel]) if x else 0
                up = int(samples[y - 1, x, channel]) if y else 0
                upper_left = int(samples[y - 1, x - 1, channel]) if x and y else 0
                if kind == 4:
                    if prediction is None or channel >= 3:
                        raise ValueError("learned predictor marker without valid model/context")
                    estimate = prediction[channel]
                else:
                    estimate = predictor(kind, left, up, upper_left)
                samples[y, x, channel] = estimate + unsigned_to_signed(
                    int(residuals[y, x, channel])
                )
    return samples
