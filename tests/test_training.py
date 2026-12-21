import numpy as np

from ponyo.learned import FOUR_NEIGHBOR_MODEL_VERSION

from ponyo.checkerboard import context_offsets
from ponyo.learned import FOUR_NEIGHBOR_MODEL_VERSION
from ponyo.training import _make_training_batch


def test_single_image_batch_uses_every_pixel_and_three_target_channels() -> None:
    height, width = 7, 9
    transformed = np.arange(height * width * 3, dtype=np.int32).reshape(height, width, 3)
    every_pixel = np.arange(height * width, dtype=np.int64)

    features, targets = _make_training_batch(transformed, every_pixel)

    assert features.shape == (height * width, 12)
    assert targets.shape == (height * width, 3)
    assert np.isfinite(features).all()
    assert np.isfinite(targets).all()
    expected_targets = transformed.reshape(-1, 3).astype(np.float32)
    expected_targets[:, 0] = (expected_targets[:, 0] - 128.0) / 127.0
    expected_targets[:, 1:] /= 255.0
    np.testing.assert_allclose(targets, expected_targets)


def test_single_image_batch_handles_odd_width_boundaries() -> None:
    transformed = np.zeros((3, 5, 3), dtype=np.int32)
    transformed[..., 0] = 128
    all_indices = np.arange(15, dtype=np.int64)

    features, targets = _make_training_batch(transformed, all_indices)

    assert features.shape == (15, 12)
    assert targets.shape == (15, 3)
    assert np.allclose(features[:, 0::3], 0.0)


def test_v2_seed_contexts_are_from_previous_rows_only() -> None:
    offsets = context_offsets(0, FOUR_NEIGHBOR_MODEL_VERSION)
    assert len(offsets) == 4
    assert all(dy < 0 for dy, _ in offsets)



def test_training_exports_decoder_ready_q8_8_model_when_torch_is_installed(
    tmp_path, monkeypatch
) -> None:
    import json

    import pytest
    from PIL import Image

    pytest.importorskip("torch")
    from ponyo.learned import FourNeighborPredictor
    from ponyo.training import train_single_image_model

    pixels = np.random.default_rng(123).integers(0, 256, (5, 7, 3), dtype=np.uint8)
    source = tmp_path / "tiny.png"
    model_path = tmp_path / "trained-model.json"
    Image.fromarray(pixels).save(source)

    result = train_single_image_model(
        source,
        model_path,
        epochs=1,
        batch_size=16,
        device="cpu",
        max_pixels=100,
    )
    exported = json.loads(model_path.read_text(encoding="utf-8"))
    model = FourNeighborPredictor.from_dict(exported)

    assert result["training_pixels"] == 35
    assert result["epochs"] == 1
    assert result["objective"] == "Q8.8-aware log residual-rate proxy"
    assert exported["format"] == FOUR_NEIGHBOR_MODEL_VERSION
    assert model.training_pixels == 35
    assert model.training_image_sha256 == result["training_image_sha256"]
    assert np.isfinite(result["rate_proxy_bits_per_sample"])
