"""Checkerboard scan contexts for deterministic lossless prediction."""
from __future__ import annotations

import numpy as np

# v1 preserved for decoding files written by earlier Ponyo v4 builds.
LEGACY_SEED_CONTEXT_OFFSETS = ((-1, -1), (-1, 1), (-2, 0), (0, -2))
# v2 uses only previous rows, making all seed-pixel predictions batchable per row.
SEED_CONTEXT_OFFSETS = ((-1, -1), (-1, 1), (-2, 0), (-2, 2))
FOUR_NEIGHBOR_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))
NEUTRAL_CONTEXT = (128, 0, 0)
LEGACY_CONTEXT_FORMAT = "ponyo-single-image-4n-mlp-q8.8-v1"


def context_offsets(parity: int, model_format: str | None = None):
    if parity == 0:
        return (
            LEGACY_SEED_CONTEXT_OFFSETS
            if model_format == LEGACY_CONTEXT_FORMAT
            else SEED_CONTEXT_OFFSETS
        )
    if parity == 1:
        return FOUR_NEIGHBOR_OFFSETS
    raise ValueError("checkerboard parity must be zero or one")


def get_four_neighbor_context(
    pixels: np.ndarray, y: int, x: int, parity: int,
    model_format: str | None = None,
) -> np.ndarray:
    """Return four reconstructed context pixels for one checkerboard position."""
    height, width, channels = pixels.shape
    neutral = np.zeros(channels, dtype=np.int32)
    neutral[:3] = NEUTRAL_CONTEXT
    contexts = np.empty((4, channels), dtype=np.int32)
    for index, (dy, dx) in enumerate(context_offsets(parity, model_format)):
        source_y, source_x = y + dy, x + dx
        if 0 <= source_y < height and 0 <= source_x < width:
            contexts[index] = pixels[source_y, source_x]
        else:
            contexts[index] = neutral
    return contexts


def get_four_neighbor_contexts(
    pixels: np.ndarray, ys: np.ndarray, xs: np.ndarray, parity: int,
    model_format: str | None = None,
) -> np.ndarray:
    """Vectorized context gather for positions whose references are already decoded."""
    height, width, channels = pixels.shape
    ys = np.asarray(ys, dtype=np.int64)
    xs = np.asarray(xs, dtype=np.int64)
    contexts = np.empty((len(ys), 4, channels), dtype=np.int32)
    neutral = np.zeros(channels, dtype=np.int32)
    neutral[:3] = NEUTRAL_CONTEXT
    offsets = context_offsets(parity, model_format)
    for index, (dy, dx) in enumerate(offsets):
        source_y = ys + dy
        source_x = xs + dx
        valid = (
            (source_y >= 0) & (source_y < height)
            & (source_x >= 0) & (source_x < width)
        )
        contexts[:, index, :] = neutral
        contexts[valid, index, :] = pixels[source_y[valid], source_x[valid]]
    return contexts
