import numpy as np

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
