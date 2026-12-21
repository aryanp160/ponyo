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
    _varint,
    decode_image,
    encode_image,
    inspect_file,
)
from ponyo.entropy import encode_bytes
from ponyo.errors import FormatError
from ponyo.learned import LearnedPredictor
from ponyo.predict import build_residuals
from ponyo.transforms import transform_pixels


def zero_predictor() -> LearnedPredictor:
    return LearnedPredictor(
        np.zeros((9, 32), dtype=np.int16),
        np.zeros(32, dtype=np.int32),
        np.zeros((32, 3), dtype=np.int16),
        np.zeros(3, dtype=np.int32),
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


def test_learned_predictor_with_new_container_roundtrips(tmp_path: Path) -> None:
    pixels = np.random.default_rng(22).integers(0, 256, (10, 12, 3), dtype=np.uint8)
    source = tmp_path / "input.png"
    model_file = tmp_path / "model.json"
    packed = tmp_path / "learned.ponyo"
    decoded = tmp_path / "decoded.png"
    Image.fromarray(pixels).save(source)
    model_file.write_text(json.dumps(zero_predictor().to_dict()), encoding="utf-8")

    encode_image(source, packed, model_path=model_file, force_coding_mode="predictive")
    decode_image(packed, decoded)
    with Image.open(decoded) as image:
        assert np.array_equal(np.asarray(image), pixels)


def test_deflate_stream_roundtrip_and_compression() -> None:
    raw = b"\x00\x01\x02" * 10_000
    import zlib

    compressed = zlib.compress(raw, level=9)
    assert len(compressed) < len(raw)
    assert _decode_stream(compressed, len(raw), "zlib-deflate-v1") == raw


def test_rejects_corrupt_deflate_payload() -> None:
    with pytest.raises(FormatError):
        _decode_stream(b"not a deflate stream", 12, "zlib-deflate-v1")


def test_legacy_v2_file_still_decodes(tmp_path: Path) -> None:
    pixels = np.random.default_rng(33).integers(0, 256, (5, 7, 3), dtype=np.uint8)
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
        "entropy": "adaptive-arithmetic-32-v1",
        "learned_model": None,
    }
    header_bytes = json.dumps(
        header, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    packed = tmp_path / "legacy.ponyo"
    packed.write_bytes(
        PREFIX.pack(MAGIC, 2, len(header_bytes))
        + header_bytes
        + encode_bytes(stream)
    )
    decoded = tmp_path / "legacy.png"
    decode_image(packed, decoded)
    with Image.open(decoded) as image:
        assert np.array_equal(np.asarray(image), pixels)
