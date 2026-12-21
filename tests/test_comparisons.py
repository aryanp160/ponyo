import json
from pathlib import Path

import numpy as np
from PIL import Image

from ponyo.codec import decode_image
from ponyo.comparisons import compress_and_compare
from ponyo.learned import FourNeighborPredictor


def test_comparison_writes_outputs_and_uses_raw_pixel_baseline(tmp_path: Path):
    pixels = np.random.default_rng(23).integers(0, 256, (10, 12, 3), dtype=np.uint8)
    source = tmp_path / "source.png"
    output_dir = tmp_path / "results"
    Image.fromarray(pixels).save(source)

    results = compress_and_compare(source, output_dir)
    methods = {row.method: row for row in results}
    assert set(methods) == {
        "Raw pixels", "Ponyo", "PNG optimized",
        "JPEG XL lossless", "JPEG XL distance 1.0",
        "JPEG quality 85", "TIFF LZW",
    }
    assert not any("WebP" in method for method in methods)
    assert methods["Raw pixels"].output_bytes == pixels.nbytes
    assert methods["Raw pixels"].reduction_percent == 0.0
    assert methods["JPEG XL lossless"].status in {"ok", "unavailable"}
    assert methods["JPEG XL distance 1.0"].status in {"ok", "unavailable"}
    assert methods["Ponyo"].decode_seconds is not None
    for row in results:
        if row.status == "ok" and row.kind != "Reference":
            assert Path(row.output_path).is_file()
            expected = (1 - row.output_bytes / pixels.nbytes) * 100
            assert abs(row.reduction_percent - expected) < 1e-9

    ponyo_file = Path(methods["Ponyo"].output_path)
    restored = tmp_path / "restored.png"
    decode_image(ponyo_file, restored)
    with Image.open(restored) as image:
        assert np.array_equal(np.asarray(image), pixels)
    assert (output_dir / "comparison.csv").is_file()


def test_jpeg_input_is_decoded_before_size_comparison(tmp_path: Path):
    pixels = np.random.default_rng(31).integers(0, 256, (9, 11, 3), dtype=np.uint8)
    source = tmp_path / "already_compressed.jpg"
    Image.fromarray(pixels).save(source, quality=20)
    output_dir = tmp_path / "jpeg_results"

    results = compress_and_compare(source, output_dir)
    baseline = next(row for row in results if row.method == "Raw pixels")
    assert baseline.output_bytes == 9 * 11 * 3
    ponyo_row = next(row for row in results if row.method == "Ponyo")
    restored = tmp_path / "jpeg_restored.png"
    decode_image(ponyo_row.output_path, restored)
    with Image.open(source) as original, Image.open(restored) as decoded:
        assert np.array_equal(np.asarray(original.convert("RGB")), np.asarray(decoded))


def test_comparison_shows_auto_baseline_and_trained_candidates(
    tmp_path: Path, monkeypatch
) -> None:
    import ponyo.comparisons as comparison_module

    home = tmp_path / "home"
    model_dir = home / ".ponyo"
    model_dir.mkdir(parents=True)
    model = FourNeighborPredictor(
        np.zeros((12, 32), dtype=np.int16),
        np.zeros(32, dtype=np.int32),
        np.zeros((32, 3), dtype=np.int16),
        np.zeros(3, dtype=np.int32),
        training_image_sha256="test-image-hash",
        training_pixels=64,
    )
    (model_dir / "model.json").write_text(json.dumps(model.to_dict()), encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: home)

    pixels = np.random.default_rng(44).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    source = tmp_path / "source.png"
    Image.fromarray(pixels).save(source)

    original_encode = comparison_module.encode_image
    encode_calls = 0

    def counted_encode(*args, **kwargs):
        nonlocal encode_calls
        encode_calls += 1
        return original_encode(*args, **kwargs)

    monkeypatch.setattr(comparison_module, "encode_image", counted_encode)
    results = compress_and_compare(source, tmp_path / "model-results")
    methods = {row.method: row for row in results}
    assert encode_calls == 1

    assert {"Ponyo", "Ponyo adaptive baseline", "Ponyo image-trained"} <= set(methods)
    assert methods["Ponyo"].output_bytes <= methods["Ponyo adaptive baseline"].output_bytes
    assert methods["Ponyo"].output_bytes <= methods["Ponyo image-trained"].output_bytes
    assert methods["Ponyo image-trained"].detail.startswith("Forced image-trained")
    assert methods["Ponyo image-trained"].decode_seconds is not None
    assert (
        methods["Ponyo"].elapsed_seconds
        == methods["Ponyo adaptive baseline"].elapsed_seconds
        == methods["Ponyo image-trained"].elapsed_seconds
    )

    packed = Path(methods["Ponyo image-trained"].output_path)
    decoded = tmp_path / "trained_decoded.png"
    decode_image(packed, decoded)
    with Image.open(decoded) as image:
        np.testing.assert_array_equal(np.asarray(image), pixels)
