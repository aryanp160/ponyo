import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ponyo.codec import decode_image, encode_image, inspect_file
from ponyo.entropy import decode_bytes, decode_rice, encode_bytes, encode_rice
from ponyo.errors import FormatError
from ponyo.learned import FourNeighborPredictor, LearnedPredictor
from ponyo.predict import signed_to_unsigned, unsigned_to_signed
from ponyo.transforms import ycocg_r_forward, ycocg_r_inverse


def zero_predictor() -> LearnedPredictor:
    return LearnedPredictor(
        np.zeros((9, 32), dtype=np.int16),
        np.zeros(32, dtype=np.int32),
        np.zeros((32, 3), dtype=np.int16),
        np.zeros(3, dtype=np.int32),
    )


def zero_four_neighbor_predictor() -> FourNeighborPredictor:
    return FourNeighborPredictor(
        np.zeros((12, 32), dtype=np.int16),
        np.zeros(32, dtype=np.int32),
        np.zeros((32, 3), dtype=np.int16),
        np.zeros(3, dtype=np.int32),
        training_image_sha256="test-image-hash",
        training_pixels=100,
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


@pytest.mark.parametrize("channels", [3, 4])
def test_adaptive_rice_roundtrip(channels):
    rng = np.random.default_rng(200 + channels)
    values = rng.integers(0, 10000, size=5000, dtype=np.int64).tolist()
    values[:8] = [0, 1, 2, 3, 31, 127, 512, 4096]
    payload = encode_rice(values, channels)
    assert decode_rice(payload, len(values), channels) == values


@pytest.mark.parametrize("channels,mode", [(3, "RGB"), (4, "RGBA")])
def test_image_roundtrip(tmp_path: Path, channels: int, mode: str):
    arr = np.random.default_rng(channels).integers(0, 256, (8, 11, channels), dtype=np.uint8)
    src = tmp_path / "input.png"
    packed = tmp_path / "output.ponyo"
    decoded = tmp_path / "decoded.png"
    Image.fromarray(arr, mode=mode).save(src)
    encode_image(src, packed, force_coding_mode="predictive")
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

    encode_image(source, packed, model_path=model_file, force_coding_mode="predictive")
    header = inspect_file(packed)["header"]
    assert header["learned_model"]["format"] == "ponyo-causal-mlp-q8.8-v2"
    decode_image(packed, decoded)
    with Image.open(decoded) as image:
        assert np.array_equal(np.asarray(image), arr)


def test_new_checkerboard_model_rice_roundtrip_and_size_selection(tmp_path: Path):
    pixels = np.random.default_rng(63).integers(0, 256, (17, 19, 3), dtype=np.uint8)
    source = tmp_path / "input.png"
    model_file = tmp_path / "image_model.json"
    automatic = tmp_path / "automatic.ponyo"
    trained = tmp_path / "trained.ponyo"
    decoded = tmp_path / "decoded.png"
    Image.fromarray(pixels).save(source)
    model_file.write_text(
        json.dumps(zero_four_neighbor_predictor().to_dict()), encoding="utf-8"
    )

    stats = encode_image(source, automatic, model_path=model_file)
    candidate_sizes = stats["candidate_sizes"]
    expected_mode = min(candidate_sizes, key=candidate_sizes.get)
    assert stats["coding_mode"] == expected_mode
    assert stats["output_bytes"] == candidate_sizes[expected_mode]
    assert inspect_file(automatic)["header"]["coding_mode"] == expected_mode

    trained_stats = encode_image(
        source, trained, model_path=model_file, force_coding_mode="checkerboard-4n"
    )
    trained_header = inspect_file(trained)["header"]
    assert trained_header["coding_mode"] == "checkerboard-4n"
    assert trained_header["learned_model"]["format"] == "ponyo-single-image-4n-mlp-q8.8-v2"
    assert trained_header["entropy"] in {"adaptive-rice-signed-v1", "zlib-deflate-v1",
                                         "adaptive-arithmetic-32-v1"}
    decode_image(trained, decoded)
    with Image.open(decoded) as image:
        np.testing.assert_array_equal(np.asarray(image), pixels)
    assert trained_stats["output_bytes"] == trained.stat().st_size


def test_batch_predictor_matches_scalar_predictor():
    model = zero_four_neighbor_predictor()
    contexts = np.random.default_rng(71).integers(0, 256, (40, 4, 3), dtype=np.int32)
    batch = model.predict_four_batch(contexts)
    scalar = np.asarray([model.predict_four(row) for row in contexts], dtype=np.int32)
    np.testing.assert_array_equal(batch, scalar)


def test_corrupt_magic(tmp_path: Path):
    source = tmp_path / "input.png"
    packed = tmp_path / "output.ponyo"
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(source)
    encode_image(source, packed, force_coding_mode="predictive")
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
    encode_image(source, packed, force_coding_mode="palette")
    decode_image(packed, decoded)
    with Image.open(decoded) as restored:
        assert np.array_equal(np.asarray(restored), expected)
