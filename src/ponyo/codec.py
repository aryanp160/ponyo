"""High-level Ponyo encoder and decoder."""
from __future__ import annotations

import base64
import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .entropy import decode_bytes, encode_bytes
from .errors import FormatError, IntegrityError
from .checkerboard import get_four_neighbor_context
from .learned import FourNeighborPredictor, LearnedPredictor, load_default_model, load_model
from .predict import build_residuals, reconstruct, signed_to_unsigned, unsigned_to_signed
from .transforms import inverse_pixels, transform_pixels

MAGIC = b"PONY"
VERSION = 4
SUPPORTED_VERSIONS = {1, 2, 3, 4}
PREFIX = struct.Struct(">4sBI")
MAX_HEADER = 1 << 20
MAX_PIXELS = 100_000_000
PALETTE_MAX_PIXELS = 1_000_000
ARITHMETIC_MAX_BYTES = 256_000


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


def _resolve_model(
    model_path: str | Path | None,
) -> LearnedPredictor | FourNeighborPredictor | None:
    if model_path is not None:
        return load_model(model_path)
    return load_default_model()


def _encode_stream(stream: bytes) -> tuple[bytes, str]:
    """Choose between Ponyo arithmetic coding and DEFLATE.

    DEFLATE combines LZ77-style backward references and Huffman coding.
    For larger streams, skip the pure-Python arithmetic candidate to avoid
    a severe runtime penalty; zlib's implementation is native.
    """
    best_payload = zlib.compress(stream, level=9)
    best_name = "zlib-deflate-v1"
    if len(stream) <= ARITHMETIC_MAX_BYTES:
        arithmetic_payload = encode_bytes(stream)
        if len(arithmetic_payload) < len(best_payload):
            best_payload = arithmetic_payload
            best_name = "adaptive-arithmetic-32-v1"
    return best_payload, best_name


def _decode_stream(payload: bytes, expected_size: int, entropy: str) -> bytes:
    if expected_size < 0:
        raise FormatError("invalid decoded stream length")
    if entropy == "adaptive-arithmetic-32-v1":
        try:
            return decode_bytes(payload, expected_size)
        except Exception as exc:
            raise FormatError("arithmetic decoding failed") from exc
    if entropy == "zlib-deflate-v1":
        try:
            decoder = zlib.decompressobj()
            stream = decoder.decompress(payload, expected_size + 1)
            if len(stream) > expected_size or decoder.unconsumed_tail:
                raise FormatError("DEFLATE stream expands beyond its declared size")
            stream += decoder.flush()
        except zlib.error as exc:
            raise FormatError("DEFLATE decoding failed") from exc
        if len(stream) != expected_size or not decoder.eof or decoder.unused_data:
            raise FormatError("DEFLATE stream length or termination mismatch")
        return stream
    raise FormatError("unsupported entropy coding method")


def _serialise_header(header: dict[str, object]) -> bytes:
    header_bytes = json.dumps(
        header, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    if len(header_bytes) > MAX_HEADER:
        raise ValueError("header too large")
    return header_bytes


def _save_pixels(
    pixels: NDArray[np.uint8], digest_expected: str, destination: Path
) -> str:
    digest = hashlib.sha256(pixels.tobytes()).hexdigest()
    if digest != digest_expected:
        raise IntegrityError("pixel SHA-256 mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(destination)
    return digest


def _checkerboard_prediction(
    contexts: NDArray[np.int32],
    model: FourNeighborPredictor,
    channels: int,
) -> tuple[int, ...]:
    prediction = model.predict_four(contexts[:, :3])
    if channels == 3:
        return prediction
    alpha_values = sorted(int(value) for value in contexts[:, 3])
    alpha = (alpha_values[1] + alpha_values[2]) // 2
    return (*prediction, alpha)


def _encode_checkerboard(
    transformed: NDArray[np.int32], model: FourNeighborPredictor
) -> bytes:
    """Encode even pixels causally, then odd pixels with all four even neighbours."""
    height, width, channels = transformed.shape
    reconstructed = np.zeros_like(transformed, dtype=np.int32)
    encoded_values = bytearray()

    for parity in (0, 1):
        for y in range(height):
            first_x = (parity - y) & 1
            for x in range(first_x, width, 2):
                contexts = get_four_neighbor_context(reconstructed, y, x, parity)
                prediction = _checkerboard_prediction(contexts, model, channels)
                for channel in range(channels):
                    actual = int(transformed[y, x, channel])
                    residual = actual - prediction[channel]
                    encoded_values.extend(_varint(signed_to_unsigned(residual)))
                    reconstructed[y, x, channel] = actual

    return bytes(encoded_values)


def _decode_checkerboard(
    stream: bytes,
    width: int,
    height: int,
    channels: int,
    model: FourNeighborPredictor,
) -> NDArray[np.int32]:
    """Reconstruct the same two checkerboard passes used by the encoder."""
    count = width * height * channels
    values = _decode_varints(stream, count)
    reconstructed = np.zeros((height, width, channels), dtype=np.int32)
    value_index = 0

    for parity in (0, 1):
        for y in range(height):
            first_x = (parity - y) & 1
            for x in range(first_x, width, 2):
                contexts = get_four_neighbor_context(reconstructed, y, x, parity)
                prediction = _checkerboard_prediction(contexts, model, channels)
                for channel in range(channels):
                    reconstructed[y, x, channel] = (
                        prediction[channel] + unsigned_to_signed(values[value_index])
                    )
                    value_index += 1

    if value_index != count:
        raise FormatError("checkerboard residual count mismatch")
    return reconstructed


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

    digest = hashlib.sha256(pixels.tobytes()).hexdigest()
    model = _resolve_model(model_path)
    transformed, transform = transform_pixels(pixels)

    # Candidate A: established Ponyo causal predictor (legacy learned model optional).
    legacy_model = model if isinstance(model, LearnedPredictor) else None
    residuals, modes = build_residuals(transformed, model=legacy_model)
    raw_values = b"".join(_varint(int(value)) for value in residuals.ravel())
    predictive_stream = raw_values + modes.tobytes()
    predictive_payload, predictive_entropy = _encode_stream(predictive_stream)
    predictive_header: dict[str, object] = {
        "width": width,
        "height": height,
        "mode": mode,
        "channels": channels,
        "transform": transform,
        "coding_mode": "predictive",
        "predictor": "learned-causal-mlp-v2" if legacy_model is not None else "adaptive-causal-v2",
        "samples": height * width * channels,
        "value_bytes": len(raw_values),
        "raw_bytes": len(predictive_stream),
        "pixel_sha256": digest,
        "entropy": predictive_entropy,
        "learned_model": legacy_model.to_dict() if legacy_model is not None else None,
    }
    predictive_size = (
        PREFIX.size
        + len(_serialise_header(predictive_header))
        + len(predictive_payload)
    )

    best_header = predictive_header
    best_payload = predictive_payload
    best_size = predictive_size
    coding_mode = "predictive"

    # Candidate B: one-image-trained four-neighbour ML predictor in checkerboard passes.
    if isinstance(model, FourNeighborPredictor):
        checkerboard_stream = _encode_checkerboard(transformed, model)
        checkerboard_payload, checkerboard_entropy = _encode_stream(checkerboard_stream)
        checkerboard_header: dict[str, object] = {
            "width": width,
            "height": height,
            "mode": mode,
            "channels": channels,
            "transform": transform,
            "coding_mode": "checkerboard-4n",
            "predictor": "single-image-four-neighbour-mlp-v1",
            "samples": height * width * channels,
            "raw_bytes": len(checkerboard_stream),
            "pixel_sha256": digest,
            "entropy": checkerboard_entropy,
            "learned_model": model.to_dict(),
        }
        checkerboard_size = (
            PREFIX.size
            + len(_serialise_header(checkerboard_header))
            + len(checkerboard_payload)
        )
        # An explicitly supplied model must be used; a default model is selected
        # only when its complete encoded file is smaller than the baseline.
        if model_path is not None or checkerboard_size < best_size:
            best_header = checkerboard_header
            best_payload = checkerboard_payload
            best_size = checkerboard_size
            coding_mode = "checkerboard-4n"

    # Candidate C: exact palette indexing for images with at most 256 colours.
    if model_path is None and height * width <= PALETTE_MAX_PIXELS:
        flat_pixels = pixels.reshape(-1, channels)
        palette, inverse = np.unique(flat_pixels, axis=0, return_inverse=True)
        if 1 <= len(palette) <= 256:
            index_stream = inverse.astype(np.uint8, copy=False).tobytes()
            palette_payload, palette_entropy = _encode_stream(index_stream)
            palette_header: dict[str, object] = {
                "width": width,
                "height": height,
                "mode": mode,
                "channels": channels,
                "coding_mode": "palette",
                "raw_bytes": len(index_stream),
                "pixel_sha256": digest,
                "entropy": palette_entropy,
                "palette_b64": base64.b64encode(
                    palette.astype(np.uint8).tobytes()
                ).decode("ascii"),
            }
            palette_size = (
                PREFIX.size
                + len(_serialise_header(palette_header))
                + len(palette_payload)
            )
            if palette_size < best_size:
                best_header = palette_header
                best_payload = palette_payload
                best_size = palette_size
                coding_mode = "palette"

    dst.parent.mkdir(parents=True, exist_ok=True)
    header_bytes = _serialise_header(best_header)
    dst.write_bytes(
        PREFIX.pack(MAGIC, VERSION, len(header_bytes))
        + header_bytes
        + best_payload
    )
    return {
        "width": width,
        "height": height,
        "input_bytes": src.stat().st_size,
        "output_bytes": best_size,
        "bits_per_pixel": best_size * 8 / (width * height),
        "sha256": digest,
        "learned_model": (
            coding_mode == "checkerboard-4n"
            or (legacy_model is not None and coding_mode == "predictive")
        ),
        "coding_mode": coding_mode,
        "entropy": best_header["entropy"],
        "training_image_sha256": (
            model.training_image_sha256
            if isinstance(model, FourNeighborPredictor) and coding_mode == "checkerboard-4n"
            else None
        ),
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
        if (
            width <= 0
            or height <= 0
            or width * height > MAX_PIXELS
            or channels not in (3, 4)
            or header["mode"] != ("RGB" if channels == 3 else "RGBA")
        ):
            raise ValueError
        raw_bytes = int(header["raw_bytes"])
        if raw_bytes < 0:
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise FormatError("invalid dimensions or lengths") from exc

    coding_mode = str(header.get("coding_mode", "predictive"))
    sample_count = width * height * channels
    if coding_mode == "palette":
        if file_version < 3 or raw_bytes != width * height:
            raise FormatError("invalid palette stream length or file version")
    elif coding_mode == "predictive":
        if not 0 <= raw_bytes <= min(sample_count * 11, 1_000_000_000):
            raise FormatError("invalid predictive stream length")
    elif coding_mode == "checkerboard-4n":
        if file_version < 4 or not 0 <= raw_bytes <= min(sample_count * 11, 1_000_000_000):
            raise FormatError("invalid checkerboard stream length or file version")
    else:
        raise FormatError("unsupported Ponyo coding mode")

    entropy = str(header.get("entropy", "adaptive-arithmetic-32-v1"))
    stream = (
        _decode_stream(payload, raw_bytes, entropy)
        if file_version >= 3
        else _decode_stream(payload, raw_bytes, "adaptive-arithmetic-32-v1")
    )

    if coding_mode == "palette":
        palette_b64 = header.get("palette_b64")
        if not isinstance(palette_b64, str):
            raise FormatError("missing palette data")
        try:
            palette_bytes = base64.b64decode(palette_b64, validate=True)
        except (ValueError, base64.binascii.Error) as exc:
            raise FormatError("invalid palette encoding") from exc
        if (
            not 1 <= len(palette_bytes) // channels <= 256
            or len(palette_bytes) % channels
        ):
            raise FormatError("invalid palette length")
        palette = np.frombuffer(palette_bytes, dtype=np.uint8).reshape((-1, channels))
        if len(stream) != width * height or (len(stream) and max(stream) >= len(palette)):
            raise FormatError("invalid palette index stream")
        indices = np.frombuffer(stream, dtype=np.uint8)
        pixels = palette[indices].reshape((height, width, channels))
        destination_path = Path(destination)
        digest = _save_pixels(
            pixels, str(header.get("pixel_sha256", "")), destination_path
        )
        return {
            "width": width,
            "height": height,
            "sha256": digest,
            "output": str(destination_path),
            "learned_model": False,
            "coding_mode": "palette",
        }

    if coding_mode == "checkerboard-4n":
        model_data = header.get("learned_model")
        try:
            if model_data is None:
                raise ValueError("missing embedded single-image model")
            model = FourNeighborPredictor.from_dict(model_data)
            samples = _decode_checkerboard(stream, width, height, channels, model)
            pixels = inverse_pixels(samples, str(header["transform"]))
        except (KeyError, TypeError, ValueError, OverflowError, FormatError) as exc:
            raise FormatError(f"invalid checkerboard model or stream: {exc}") from exc
        destination_path = Path(destination)
        digest = _save_pixels(
            pixels, str(header.get("pixel_sha256", "")), destination_path
        )
        return {
            "width": width,
            "height": height,
            "sha256": digest,
            "output": str(destination_path),
            "learned_model": True,
            "coding_mode": "checkerboard-4n",
            "training_image_sha256": model.training_image_sha256,
        }

    try:
        count = int(header["samples"])
        value_bytes = int(header["value_bytes"])
        if (
            count != sample_count
            or not 0 <= value_bytes <= raw_bytes <= count * 11
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise FormatError("invalid dimensions or lengths") from exc

    model_data = header.get("learned_model")
    try:
        model = LearnedPredictor.from_dict(model_data) if model_data is not None else None
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise FormatError("invalid embedded learned model") from exc

    values = _decode_varints(stream[:value_bytes], count)
    mode_bytes = stream[value_bytes:]
    if len(mode_bytes) != count or any(
        value > (4 if file_version >= 2 else 3) for value in mode_bytes
    ):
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

    destination_path = Path(destination)
    digest = _save_pixels(
        pixels, str(header.get("pixel_sha256", "")), destination_path
    )
    return {
        "width": width,
        "height": height,
        "sha256": digest,
        "output": str(destination_path),
        "learned_model": model is not None,
        "coding_mode": "predictive",
    }


def inspect_file(source: str | Path) -> dict[str, object]:
    header, payload, file_version = _load(source)
    return {
        "version": file_version,
        "file_bytes": Path(source).stat().st_size,
        "payload_bytes": len(payload),
        "header": header,
    }
