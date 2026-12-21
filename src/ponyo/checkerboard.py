"""Checkerboard scan contexts for lossless four-neighbour prediction."""
from __future__ import annotations

import numpy as np

# Even-parity seed pixels are scanned in raster order. Every context offset
# below points to an earlier even-parity pixel in that scan.
SEED_CONTEXT_OFFSETS = ((-1, -1), (-1, 1), (-2, 0), (0, -2))

# Odd-parity pixels are encoded after every even-parity pixel. All four
# cardinal neighbours therefore exist in the reconstructed buffer.
FOUR_NEIGHBOR_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))

# Neutral YCoCg-R context used at image boundaries: zero-normalized luma/chroma.
NEUTRAL_CONTEXT = (128, 0, 0)


def context_offsets(parity: int) -> tuple[tuple[int, int], ...]:
    if parity == 0:
        return SEED_CONTEXT_OFFSETS
    if parity == 1:
        return FOUR_NEIGHBOR_OFFSETS
    raise ValueError("checkerboard parity must be zero or one")


def get_four_neighbor_context(
    pixels: np.ndarray, y: int, x: int, parity: int
) -> np.ndarray:
    """Return four reconstructed YCoCg-R context pixels for one checkerboard pass."""
    height, width, channels = pixels.shape
    neutral = np.zeros(channels, dtype=np.int32)
    neutral[:3] = NEUTRAL_CONTEXT
    contexts = np.empty((4, channels), dtype=np.int32)
    for index, (dy, dx) in enumerate(context_offsets(parity)):
        source_y, source_x = y + dy, x + dx
        if 0 <= source_y < height and 0 <= source_x < width:
            contexts[index] = pixels[source_y, source_x]
        else:
            contexts[index] = neutral
    return contexts
