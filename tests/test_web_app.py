import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from ponyo import web_app
from ponyo.comparisons import CompressionResult


def test_camera_api_trains_then_compares_and_serves_results(
    tmp_path: Path, monkeypatch
):
    pixels = np.zeros((8, 10, 3), dtype=np.uint8)
    pixels[:, :5] = (220, 40, 20)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")

    results_root = tmp_path / "web-results"
    monkeypatch.setattr(web_app, "RESULTS_ROOT", results_root)
    calls: list[str] = []

    def fake_train(source: Path, model_path: Path, **kwargs):
        calls.append("train")
        with Image.open(source) as normalized:
            assert normalized.mode == "RGB"
            assert np.array_equal(np.asarray(normalized), pixels)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model_path.write_text("fake image model", encoding="utf-8")
        progress = kwargs.get("progress")
        if progress:
            progress({"stage": "training", "message": "Training every pixel"})
        return {
            "training_pixels": pixels.shape[0] * pixels.shape[1],
            "epochs": 5,
            "model_bytes": model_path.stat().st_size,
        }

    def fake_compare(
        source: Path,
        output_dir: Path,
        progress=None,
        *,
        model_path: Path | None = None,
    ):
        calls.append("compare")
        assert model_path is not None and model_path.is_file()
        encoded = output_dir / "demo.codec"
        encoded.write_bytes(b"sample-codec-output")
        if progress:
            progress("Running Demo codec…")
        return [
            CompressionResult("Raw pixels", "Reference", "", pixels.nbytes, 0.0),
            CompressionResult(
                "Ponyo", "Lossless", str(encoded), encoded.stat().st_size,
                (1 - encoded.stat().st_size / pixels.nbytes) * 100,
                detail="Image-trained four-neighbour ML predictor",
            ),
        ]

    monkeypatch.setattr(web_app, "train_single_image_model", fake_train)
    monkeypatch.setattr(web_app, "compress_and_compare", fake_compare)
    client = TestClient(web_app.app)
    response = client.post(
        "/api/compare",
        files={"file": ("camera-frame.png", buffer.getvalue(), "image/png")},
    )

    assert response.status_code == 200
    queued = response.json()
    assert queued["status"] == "queued"
    status = client.get(f"/api/status/{queued['session_id']}")
    assert status.status_code == 200
    body = status.json()
    assert body["status"] == "completed"
    assert calls == ["train", "compare"]
    result = body["result"]
    assert result["width"] == 10
    assert result["height"] == 8
    assert result["channels"] == 3
    assert result["raw_pixel_bytes"] == pixels.nbytes
    assert result["training"]["training_pixels"] == pixels.shape[0] * pixels.shape[1]
    ponyo = result["results"][1]
    assert ponyo["method"] == "Ponyo"
    assert ponyo["download_url"]
    downloaded = client.get(ponyo["download_url"])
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
