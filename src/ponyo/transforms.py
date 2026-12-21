"""Integer reversible color transforms."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def ycocg_r_forward(rgb: NDArray[np.int32]) -> NDArray[np.int32]:
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    co = r - b
    t = b + (co >> 1)
    cg = g - t
    y = t + (cg >> 1)
    return np.stack((y, co, cg), axis=-1).astype(np.int32)

def ycocg_r_inverse(ycc: NDArray[np.int32]) -> NDArray[np.int32]:
    y, co, cg = (ycc[..., i].astype(np.int32) for i in range(3))
    t = y - (cg >> 1)
    g = cg + t
    b = t - (co >> 1)
    r = b + co
    return np.stack((r, g, b), axis=-1).astype(np.int32)

def transform_pixels(pixels: NDArray[np.uint8]) -> tuple[NDArray[np.int32], str]:
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
        raise ValueError("Ponyo supports RGB and RGBA images only")
    rgb = pixels[..., :3].astype(np.int32)
    transformed = ycocg_r_forward(rgb)
    if pixels.shape[2] == 4:
        transformed = np.concatenate((transformed, pixels[..., 3:4].astype(np.int32)), axis=2)
    return transformed, "ycocg-r"

def inverse_pixels(values: NDArray[np.int32], mode: str) -> NDArray[np.uint8]:
    if mode != "ycocg-r":
        raise ValueError(f"Unsupported transform: {mode}")
    rgb = ycocg_r_inverse(values[..., :3])
    out = np.concatenate((rgb, values[..., 3:4]), axis=2) if values.shape[2] == 4 else rgb
    if np.any(out < 0) or np.any(out > 255):
        raise ValueError("Decoded sample outside uint8 range")
    return out.astype(np.uint8)
