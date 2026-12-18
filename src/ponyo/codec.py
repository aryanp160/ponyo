"""High-level Ponyo encoder and decoder."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .entropy import decode_bytes, encode_bytes
from .errors import FormatError, IntegrityError
from .learned import LearnedPredictor, load_default_model
from .predict import build_residuals, reconstruct
from .transforms import inverse_pixels, transform_pixels

MAGIC = b"PONY"
VERSION = 2
SUPPORTED_VERSIONS = {1, 2}
PREFIX = struct.Struct(">4sBI")
MAX_HEADER = 1 << 20
MAX_PIXELS = 100_000_000


def _canonical(path: Path) -> tuple[NDArray[np.uint8], str]:
    with Image.open(path) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("animated images are not supported; use a single-frame image")
        has_alpha = "A" in image.getbands() or image.info.get("transparency") is not None
        if image.mode not in ("RGB", "RGBA") or has_alpha != (image.mode == "RGBA"):
            image = image.convert("RGBA" if has_alpha else "RGB")
        return np.asarray(image, dtype=np.uint8).copy(), image.mode


def _varint(value: int) -> bytes:
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _decode_varints(data: bytes, count: int) -> list[int]:
    out: list[int] = []
    value = shift = 0
    for byte in data:
        value |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
            if shift > 63:
                raise FormatError("varint overflow")
        else:
            out.append(value)
            value = shift = 0
            if len(out) == count:
                break
    if len(out) != count:
        raise FormatError("truncated residual values")
    return out


def _resolve_model(model_path: str | Path | None) -> LearnedPredictor | None:
    if model_path is not None:
        return LearnedPredictor.from_json(model_path)
    return load_default_model()


def encode_image(
    source: str | Path,
    destination: str | Path,
    model_path: str | Path | None = None,
) -> dict[str, object]:
    src, dst = Path(source), Path(destination)
    pixels, mode = _canonical(src)
    height, width, channels = pixels.shape
    if height * width > MAX_PIXELS:
        raise ValueError("image exceeds pixel limit")

    model = _resolve_model(model_path)
    transformed, transform = transform_pixels(pixels)
    residuals, modes = build_residuals(transformed, model=model)
    raw_values = b"".join(_varint(int(value)) for value in residuals.ravel())
    stream = raw_values + modes.tobytes()
    payload = encode_bytes(stream)
    digest = hashlib.sha256(pixels.tobytes()).hexdigest()
    header: dict[str, object] = {
        "width": width,
        "height": height,
        "mode": mode,
        "channels": channels,
        "transform": transform,
        "predictor": "learned-causal-mlp-v2" if model is not None else "adaptive-causal-v2",
        "samples": height * width * channels,
        "value_bytes": len(raw_values),
        "raw_bytes": len(stream),
        "pixel_sha256": digest,
        "entropy": "adaptive-arithmetic-32-v1",
        "learned_model": model.to_dict() if model is not None else None,
    }
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(header_bytes) > MAX_HEADER:
        raise ValueError("header too large")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(PREFIX.pack(MAGIC, VERSION, len(header_bytes)) + header_bytes + payload)
    return {
        "width": width,
        "height": height,
        "input_bytes": src.stat().st_size,
        "output_bytes": dst.stat().st_size,
        "bits_per_pixel": dst.stat().st_size * 8 / (width * height),
        "sha256": digest,
        "learned_model": model is not None,
    }


def _load(source: str | Path) -> tuple[dict[str, object], bytes, int]:
    data = Path(source).read_bytes()
    if len(data) < PREFIX.size:
        raise FormatError("truncated file prefix")
    magic, version, header_length = PREFIX.unpack_from(data)
    if magic != MAGIC:
        raise FormatError("invalid Ponyo magic")
    if version not in SUPPORTED_VERSIONS:
        raise FormatError(f"unsupported version {version}")
    if header_length > MAX_HEADER or len(data) < PREFIX.size + header_length:
        raise FormatError("invalid header length")
    try:
        header = json.loads(data[PREFIX.size : PREFIX.size + header_length])
    except (ValueError, UnicodeDecodeError) as exc:
        raise FormatError("invalid JSON header") from exc
    if not isinstance(header, dict):
        raise FormatError("header must be a JSON object")
    return header, data[PREFIX.size + header_length :], version


def decode_image(source: str | Path, destination: str | Path) -> dict[str, object]:
    header, payload, file_version = _load(source)
    try:
        width = int(header["width"])
        height = int(header["height"])
        channels = int(header["channels"])
        count = int(header["samples"])
        value_bytes = int(header["value_bytes"])
        raw_bytes = int(header["raw_bytes"])
        if (
            width <= 0
            or height <= 0
            or width * height > MAX_PIXELS
            or channels not in (3, 4)
            or count != width * height * channels
        ):
            raise ValueError
        if not 0 <= value_bytes <= raw_bytes <= count * 11:
            raise ValueError
        if header["mode"] != ("RGB" if channels == 3 else "RGBA"):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise FormatError("invalid dimensions or lengths") from exc

    model_data = header.get("learned_model")
    try:
        model = LearnedPredictor.from_dict(model_data) if model_data is not None else None
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise FormatError("invalid embedded learned model") from exc

    try:
        stream = decode_bytes(payload, raw_bytes)
    except Exception as exc:
        raise FormatError("entropy decoding failed") from exc
    if len(stream) != raw_bytes:
        raise FormatError("stream length mismatch")
    values = _decode_varints(stream[:value_bytes], count)
    mode_bytes = stream[value_bytes:]
    if len(mode_bytes) != count or any(value > (4 if file_version >= 2 else 3) for value in mode_bytes):
        raise FormatError("bad predictor stream")
    if any(value == 4 for value in mode_bytes) and model is None:
        raise FormatError("learned predictor marker without embedded model")
    if file_version == 1 and model is not None:
        raise FormatError("legacy container cannot include a learned model")

    residuals = np.asarray(values, dtype=np.int64).reshape((height, width, channels))
    modes = np.frombuffer(mode_bytes, dtype=np.uint8).reshape((height, width, channels))
    try:
        samples = reconstruct(residuals, modes, model=model)
        pixels = inverse_pixels(samples, str(header["transform"]))
    except Exception as exc:
        raise FormatError("invalid reconstructed samples") from exc

    digest = hashlib.sha256(pixels.tobytes()).hexdigest()
    if digest != header.get("pixel_sha256"):
        raise IntegrityError("pixel SHA-256 mismatch")
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(destination_path)
    return {
        "width": width,
        "height": height,
        "sha256": digest,
        "output": str(destination_path),
        "learned_model": model is not None,
    }


def inspect_file(source: str | Path) -> dict[str, object]:
    header, payload, file_version = _load(source)
    return {
        "version": file_version,
        "file_bytes": Path(source).stat().st_size,
        "payload_bytes": len(payload),
        "header": header,
    }
