import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ponyo.codec import decode_image, encode_image, inspect_file
from ponyo.entropy import decode_bytes, encode_bytes
from ponyo.errors import FormatError
from ponyo.learned import LearnedPredictor
from ponyo.predict import signed_to_unsigned, unsigned_to_signed
from ponyo.transforms import ycocg_r_forward, ycocg_r_inverse


def zero_predictor() -> LearnedPredictor:
    return LearnedPredictor(
        np.zeros((9, 32), dtype=np.int16),
        np.zeros(32, dtype=np.int32),
        np.zeros((32, 3), dtype=np.int16),
        np.zeros(3, dtype=np.int32),
    )


def test_transform_roundtrip():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, (20, 17, 3), dtype=np.uint8).astype(np.int32)
    assert np.array_equal(ycocg_r_inverse(ycocg_r_forward(x)), x)


def test_signed_mapping():
    for value in range(-1000, 1001):
        assert unsigned_to_signed(signed_to_unsigned(value)) == value


@pytest.mark.parametrize("size", [0, 1, 2, 100, 1024])
def test_entropy_roundtrip(size):
    raw = np.random.default_rng(size).integers(0, 256, size=size, dtype=np.uint8).tobytes()
    assert decode_bytes(encode_bytes(raw), len(raw)) == raw


@pytest.mark.parametrize("channels,mode", [(3, "RGB"), (4, "RGBA")])
def test_image_roundtrip(tmp_path: Path, channels: int, mode: str):
    arr = np.random.default_rng(channels).integers(0, 256, (8, 11, channels), dtype=np.uint8)
    src, packed, decoded = tmp_path / "input.png", tmp_path / "output.ponyo", tmp_path / "decoded.png"
    Image.fromarray(arr, mode=mode).save(src)
    encode_image(src, packed)
    decode_image(packed, decoded)
    with Image.open(decoded) as image:
        assert np.array_equal(np.asarray(image), arr)
    assert inspect_file(packed)["header"]["pixel_sha256"]


def test_learned_model_is_embedded_and_roundtrips(tmp_path: Path):
    arr = np.random.default_rng(19).integers(0, 256, (12, 13, 4), dtype=np.uint8)
    source = tmp_path / "input.png"
    model_file = tmp_path / "model.json"
    packed = tmp_path / "learned.ponyo"
    decoded = tmp_path / "decoded.png"
    Image.fromarray(arr, mode="RGBA").save(source)
    model_file.write_text(json.dumps(zero_predictor().to_dict()), encoding="utf-8")

    encode_image(source, packed, model_path=model_file)
    header = inspect_file(packed)["header"]
    assert header["learned_model"]["format"] == "ponyo-causal-mlp-q8.8-v2"
    decode_image(packed, decoded)
    with Image.open(decoded) as image:
        assert np.array_equal(np.asarray(image), arr)


def test_corrupt_magic(tmp_path: Path):
    source, packed = tmp_path / "input.png", tmp_path / "output.ponyo"
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(source)
    encode_image(source, packed)
    data = bytearray(packed.read_bytes())
    data[0] = 0
    packed.write_bytes(data)
    with pytest.raises(FormatError):
        inspect_file(packed)


def test_palette_transparency_roundtrip(tmp_path: Path):
    palette = Image.new("P", (5, 4))
    colors = [0, 0, 0, 255, 0, 0] + [0, 0, 0] * 254
    palette.putpalette(colors)
    palette.putdata([0, 1, 0, 1, 0] * 4)
    palette.info["transparency"] = 0
    source = tmp_path / "transparent_palette.png"
    packed = tmp_path / "transparent_palette.ponyo"
    decoded = tmp_path / "transparent_palette_decoded.png"
    palette.save(source)

    with Image.open(source) as original:
        expected = np.asarray(original.convert("RGBA"))
    encode_image(source, packed)
    decode_image(packed, decoded)
    with Image.open(decoded) as restored:
        assert np.array_equal(np.asarray(restored), expected)
