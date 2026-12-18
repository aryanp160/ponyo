from pathlib import Path

import numpy as np
from PIL import Image

from ponyo.codec import decode_image
from ponyo.comparisons import compress_and_compare


def test_comparison_writes_outputs_and_accurate_percentages(tmp_path: Path):
    pixels = np.random.default_rng(23).integers(0, 256, (10, 12, 3), dtype=np.uint8)
    source = tmp_path / "source.png"
    output_dir = tmp_path / "results"
    Image.fromarray(pixels).save(source)

    results = compress_and_compare(source, output_dir)
    methods = {row.method: row for row in results}
    assert set(methods) == {
        "Original", "Ponyo", "PNG optimized", "WebP lossless",
        "JPEG XL lossless", "JPEG XL distance 1.0", "WebP quality 85",
        "JPEG quality 85", "TIFF LZW",
    }
    assert methods["Original"].reduction_percent == 0.0
    assert methods["JPEG XL lossless"].status in {"ok", "unavailable"}
    assert methods["JPEG XL distance 1.0"].status in {"ok", "unavailable"}
    for row in results:
        if row.status == "ok":
            assert Path(row.output_path).is_file()
            expected = (1 - row.output_bytes / source.stat().st_size) * 100
            assert abs(row.reduction_percent - expected) < 1e-9

    ponyo_file = Path(methods["Ponyo"].output_path)
    restored = tmp_path / "restored.png"
    decode_image(ponyo_file, restored)
    with Image.open(restored) as image:
        assert np.array_equal(np.asarray(image), pixels)
    assert (output_dir / "comparison.csv").is_file()
