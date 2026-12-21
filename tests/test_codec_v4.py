import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ponyo.codec import (
    MAGIC,
    PREFIX,
    _decode_stream,
    _encode_checkerboard,
    _varint,
    decode_image,
    encode_image,
    inspect_file,
)
from ponyo.entropy import encode_bytes
from ponyo.errors import FormatError
from ponyo.learned import (
    LEGACY_FOUR_NEIGHBOR_MODEL_VERSION,
    FourNeighborPredictor,
    LearnedPredictor,
)
from ponyo.predict import build_residuals
from ponyo.transforms import transform_pixels


def zero_predictor() -> LearnedPredictor:
    return LearnedPredictor(
        np.zeros((9, 32), dtype=np.int16),
        np.zeros(32, dtype=np.int32),
        np.zeros((32, 3), dtype=np.int16),
        np.zeros(3, dtype=np.int32),
    )


def zero_four_neighbor_predictor(image_sha256: str = "", pixels: int = 0) -> FourNeighborPredictor:
    return FourNeighborPredictor(
        np.zeros((12, 32), dtype=np.int16),
        np.zeros(32, dtype=np.int32),
        np.zeros((32, 3), dtype=np.int16),
        np.zeros(3, dtype=np.int32),
        training_image_sha256=image_sha256,
        training_pixels=pixels,
    )


@pytest.mark.parametrize(("mode", "channels"), [("RGB", 3), ("RGBA", 4)])
def test_predictive_roundtrip(tmp_path: Path, mode: str, channels: int) -> None:
    pixels = np.random.default_rng(channels).integers(
        0, 256, (8, 11, channels), dtype=np.uint8
    )
    source = tmp_path / "input.png"
    packed = tmp_path / "output.ponyo"
    decoded = tmp_path / "decoded.png"
    Image.fromarray(pixels, mode=mode).save(source)

    encode_image(source, packed, force_coding_mode="predictive")
    assert inspect_file(packed)["version"] == 5
    decode_image(packed, decoded)
    with Image.open(decoded) as image:
        assert np.array_equal(np.asarray(image), pixels)


@pytest.mark.parametrize(("mode", "channels"), [("RGB", 3), ("RGBA", 4)])
def test_palette_roundtrip(tmp_path: Path, mode: str, channels: int) -> None:
    pixels = np.zeros((64, 64, channels), dtype=np.uint8)
    pixels[:, :32, :3] = [255, 0, 0]
    pixels[:, 32:, :3] = [0, 255, 0]
    if channels == 4:
        pixels[:, :, 3] = 255
        pixels[:16, :, 3] = 0

    source = tmp_path / "palette.png"
    packed = tmp_path / "palette.ponyo"
    decoded = tmp_path / "decoded.png"
    Image.fromarray(pixels, mode=mode).save(source)

    stats = encode_image(source, packed, force_coding_mode="palette")
    assert stats["coding_mode"] == "palette"
    assert inspect_file(packed)["header"]["coding_mode"] == "palette"
    assert "palette_b64" in inspect_file(packed)["header"]
    decode_image(packed, decoded)
    with Image.open(decoded) as image:
        assert np.array_equal(np.asarray(image), pixels)


def test_legacy_predictor_with_v5_container_roundtrips(tmp_path: Path) -> None:
    pixels = np.random.default_rng(22).integers(0, 256, (10, 12, 3), dtype=np.uint8)
    source = tmp_path / "input.png"
    model_file = tmp_path / "model.json"
    packed = tmp_path / "learned.ponyo"
    decoded = tmp_path / "decoded.png"
    Image.fromarray(pixels).save(source)
    model_file.write_text(json.dumps(zero_predictor().to_dict()), encoding="utf-8")

    encode_image(source, packed, model_path=model_file, force_coding_mode="predictive")
    assert inspect_file(packed)["header"]["coding_mode"] == "predictive"
    decode_image(packed, decoded)
    with Image.open(decoded) as image:
        assert np.array_equal(np.asarray(image), pixels)


@pytest.mark.parametrize(("mode", "channels"), [("RGB", 3), ("RGBA", 4)])
def test_single_image_four_neighbour_model_roundtrips(
    tmp_path: Path, mode: str, channels: int
) -> None:
    pixels = np.random.default_rng(channels + 100).integers(
        0, 256, (13, 17, channels), dtype=np.uint8
    )
    source = tmp_path / "captured-frame.png"
    model_file = tmp_path / "single-image-model.json"
    packed = tmp_path / "image-adaptive.ponyo"
    decoded = tmp_path / "restored.png"
    Image.fromarray(pixels, mode=mode).save(source)
    image_hash = hashlib.sha256(pixels[:, :, :3].tobytes()).hexdigest()
    model = zero_four_neighbor_predictor(image_hash, pixels.shape[0] * pixels.shape[1])
    model_file.write_text(json.dumps(model.to_dict()), encoding="utf-8")

    stats = encode_image(
        source, packed, model_path=model_file, force_coding_mode="checkerboard-4n"
    )
    header = inspect_file(packed)["header"]
    assert inspect_file(packed)["version"] == 5
    assert stats["coding_mode"] == "checkerboard-4n"
    assert header["coding_mode"] == "checkerboard-4n"
    assert header["learned_model"]["training_pixels"] == pixels.shape[0] * pixels.shape[1]
    assert header["learned_model"]["training_image_sha256"] == image_hash

    result = decode_image(packed, decoded)
    assert result["coding_mode"] == "checkerboard-4n"
    with Image.open(decoded) as image:
        assert np.array_equal(np.asarray(image), pixels)


def test_single_image_model_loader_rejects_wrong_input_shape() -> None:
    with pytest.raises(ValueError):
        FourNeighborPredictor(
            np.zeros((9, 32), dtype=np.int16),
            np.zeros(32, dtype=np.int32),
            np.zeros((32, 3), dtype=np.int16),
            np.zeros(3, dtype=np.int32),
        )


def test_webp_compatibility_candidate_roundtrips_without_container_overhead(
    tmp_path: Path,
) -> None:
    pixels = np.random.default_rng(909).integers(0, 256, (31, 47, 3), dtype=np.uint8)
    source = tmp_path / "input.png"
    packed = tmp_path / "output.ponyo"
    decoded = tmp_path / "decoded.png"
    Image.fromarray(pixels).save(source)

    stats = encode_image(
        source, packed, force_coding_mode="webp-lossless-backend"
    )
    assert stats["coding_mode"] == "webp-lossless-backend"
    assert stats["output_bytes"] == packed.stat().st_size
    assert packed.read_bytes()[8:12] == b"WEBP"
    assert inspect_file(packed)["version"] == "WEBP"

    result = decode_image(packed, decoded)
    assert result["coding_mode"] == "webp-lossless-backend"
    with Image.open(decoded) as image:
        np.testing.assert_array_equal(np.asarray(image), pixels)


def test_automatic_selection_accounts_for_webp_candidate_size(tmp_path: Path) -> None:
    pixels = np.random.default_rng(910).integers(0, 256, (23, 29, 3), dtype=np.uint8)
    source = tmp_path / "input.png"
    packed = tmp_path / "output.ponyo"
    Image.fromarray(pixels).save(source)

    stats = encode_image(source, packed)
    assert "webp-lossless-backend" in stats["candidate_sizes"]
    assert stats["output_bytes"] == packed.stat().st_size
    assert stats["output_bytes"] == min(stats["candidate_sizes"].values())


def test_deflate_stream_roundtrip_and_compression() -> None:
    raw = b"\x00\x01\x02" * 10_000
    import zlib

    compressed = zlib.compress(raw, level=9)
    assert len(compressed) < len(raw)
    assert _decode_stream(compressed, len(raw), "zlib-deflate-v1") == raw


def test_rejects_corrupt_deflate_payload() -> None:
    with pytest.raises(FormatError):
        _decode_stream(b"not a deflate stream", 12, "zlib-deflate-v1")


@pytest.mark.parametrize("version", [2, 3])
def test_legacy_files_still_decode(tmp_path: Path, version: int) -> None:
    pixels = np.random.default_rng(33 + version).integers(0, 256, (5, 7, 3), dtype=np.uint8)
    transformed, transform = transform_pixels(pixels)
    residuals, modes = build_residuals(transformed)
    value_bytes = b"".join(_varint(int(value)) for value in residuals.ravel())
    stream = value_bytes + modes.tobytes()
    header = {
        "width": 7,
        "height": 5,
        "mode": "RGB",
        "channels": 3,
        "transform": transform,
        "predictor": "adaptive-causal-v2",
        "samples": 105,
        "value_bytes": len(value_bytes),
        "raw_bytes": len(stream),
        "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "entropy": "adaptive-arithmetic-32-v1" if version == 2 else "zlib-deflate-v1",
        "learned_model": None,
    }
    header_bytes = json.dumps(
        header, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    packed = tmp_path / f"legacy-v{version}.ponyo"
    entropy_payload = encode_bytes(stream) if version == 2 else __import__("zlib").compress(stream)
    packed.write_bytes(
        PREFIX.pack(MAGIC, version, len(header_bytes))
        + header_bytes
        + entropy_payload
    )
    decoded = tmp_path / f"legacy-v{version}.png"
    decode_image(packed, decoded)
    with Image.open(decoded) as image:
        assert np.array_equal(np.asarray(image), pixels)


def test_legacy_v4_checkerboard_container_still_decodes(tmp_path: Path) -> None:
    """A v5 decoder must retain the v1 checkerboard model used by old v4 files."""
    import zlib

    pixels = np.random.default_rng(404).integers(0, 256, (9, 11, 3), dtype=np.uint8)
    height, width, channels = pixels.shape
    transformed, transform = transform_pixels(pixels)
    model = FourNeighborPredictor(
        np.zeros((12, 32), dtype=np.int16),
        np.zeros(32, dtype=np.int32),
        np.zeros((32, 3), dtype=np.int16),
        np.zeros(3, dtype=np.int32),
        training_image_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
        training_pixels=height * width,
        model_format=LEGACY_FOUR_NEIGHBOR_MODEL_VERSION,
    )
    residual_values = _encode_checkerboard(transformed, model)
    raw_stream = b"".join(_varint(int(value)) for value in residual_values)
    header = {
        "width": width,
        "height": height,
        "mode": "RGB",
        "channels": channels,
        "transform": transform,
        "coding_mode": "checkerboard-4n",
        "predictor": "single-image-four-neighbour-mlp-v1",
        "samples": height * width * channels,
        "raw_bytes": len(raw_stream),
        "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "entropy": "zlib-deflate-v1",
        "learned_model": model.to_dict(),
    }
    header_bytes = json.dumps(
        header, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    packed = tmp_path / "legacy-v4-checkerboard.ponyo"
    packed.write_bytes(
        PREFIX.pack(MAGIC, 4, len(header_bytes))
        + header_bytes
        + zlib.compress(raw_stream, level=9)
    )

    decoded = tmp_path / "legacy-v4-restored.png"
    result = decode_image(packed, decoded)
    assert result["coding_mode"] == "checkerboard-4n"
    with Image.open(decoded) as image:
        np.testing.assert_array_equal(np.asarray(image), pixels)
