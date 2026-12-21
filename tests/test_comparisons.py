from pathlib import Path

import numpy as np
from PIL import Image

from ponyo.codec import decode_image
from ponyo.comparisons import compress_and_compare


def test_comparison_writes_outputs_and_uses_raw_pixel_baseline(tmp_path: Path):
    pixels = np.random.default_rng(23).integers(0, 256, (10, 12, 3), dtype=np.uint8)
    source = tmp_path / "source.png"
    output_dir = tmp_path / "results"
    Image.fromarray(pixels).save(source)

    results = compress_and_compare(source, output_dir)
    methods = {row.method: row for row in results}
    assert set(methods) == {
        "Raw pixels", "Ponyo", "PNG optimized", "WebP lossless",
        "JPEG XL lossless", "JPEG XL distance 1.0", "WebP quality 85",
        "JPEG quality 85", "TIFF LZW",
    }
    assert methods["Raw pixels"].output_bytes == pixels.nbytes
    assert methods["Raw pixels"].reduction_percent == 0.0
    assert methods["JPEG XL lossless"].status in {"ok", "unavailable"}
    assert methods["JPEG XL distance 1.0"].status in {"ok", "unavailable"}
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
    assert baseline.output_bytes != source.stat().st_size or baseline.output_bytes == 297
    ponyo_file = next(row for row in results if row.method == "Ponyo")
    restored = tmp_path / "jpeg_restored.png"
    decode_image(ponyo_file.output_path, restored)
    with Image.open(source) as original, Image.open(restored) as decoded:
        assert np.array_equal(np.asarray(original.convert("RGB")), np.asarray(decoded))
