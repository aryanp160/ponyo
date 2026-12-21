import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import ponyo.web_app as web_app
from ponyo.comparisons import CompressionResult


def test_camera_api_compares_normalized_pixels_and_serves_results(tmp_path: Path, monkeypatch):
    pixels = np.zeros((8, 10, 3), dtype=np.uint8)
    pixels[:, :5] = (220, 40, 20)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")

    results_root = tmp_path / "web-results"
    monkeypatch.setattr(web_app, "RESULTS_ROOT", results_root)

    def fake_compare(source: Path, output_dir: Path):
        with Image.open(source) as normalized:
            assert normalized.mode == "RGB"
            assert np.array_equal(np.asarray(normalized), pixels)
        encoded = output_dir / "demo.codec"
        encoded.write_bytes(b"sample-codec-output")
        return [
            CompressionResult(
                "Raw pixels", "Reference", str(source), pixels.nbytes, 0.0
            ),
            CompressionResult(
                "Demo codec", "Lossless", str(encoded), encoded.stat().st_size,
                (1 - encoded.stat().st_size / pixels.nbytes) * 100,
            ),
        ]

    monkeypatch.setattr(web_app, "compress_and_compare", fake_compare)
    client = TestClient(web_app.app)
    response = client.post(
        "/api/compare",
        files={"file": ("camera-frame.png", buffer.getvalue(), "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["width"] == 10
    assert body["height"] == 8
    assert body["channels"] == 3
    assert body["raw_pixel_bytes"] == pixels.nbytes
    demo = body["results"][1]
    assert demo["method"] == "Demo codec"
    assert demo["download_url"]
    downloaded = client.get(demo["download_url"])
    assert downloaded.status_code == 200
    assert downloaded.content == b"sample-codec-output"


def test_camera_api_rejects_non_image_upload(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "RESULTS_ROOT", tmp_path / "web-results")
    client = TestClient(web_app.app)
    response = client.post(
        "/api/compare",
        files={"file": ("not-image.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 415
