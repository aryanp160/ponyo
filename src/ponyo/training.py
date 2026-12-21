"""Train an image-adaptive Ponyo predictor using every pixel in one image."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from .checkerboard import NEUTRAL_CONTEXT, context_offsets
from .learned import FOUR_NEIGHBOR_MODEL_VERSION
from .transforms import ycocg_r_forward

TrainingProgress = Callable[[dict[str, object]], None]


def _normalise_contexts(values: np.ndarray) -> np.ndarray:
    result = values.astype(np.float32)
    result[..., 0] = (result[..., 0] - 128.0) / 127.0
    result[..., 1] /= 255.0
    result[..., 2] /= 255.0
    return result.reshape(-1, 12)


def _normalise_targets(values: np.ndarray) -> np.ndarray:
    result = values.astype(np.float32)
    result[..., 0] = (result[..., 0] - 128.0) / 127.0
    result[..., 1] /= 255.0
    result[..., 2] /= 255.0
    return result


def _make_training_batch(
    transformed: np.ndarray, flat_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build the exact neighbour contexts the two-pass decoder will have."""
    height, width, _ = transformed.shape
    ys = flat_indices // width
    xs = flat_indices % width
    parity = (ys + xs) & 1
    contexts = np.empty((len(flat_indices), 4, 3), dtype=np.int32)
    neutral = np.asarray(NEUTRAL_CONTEXT, dtype=np.int32)
    seed_offsets = context_offsets(0)
    four_offsets = context_offsets(1)

    for neighbour_index in range(4):
        seed_dy, seed_dx = seed_offsets[neighbour_index]
        four_dy, four_dx = four_offsets[neighbour_index]
        dy = np.where(parity == 0, seed_dy, four_dy)
        dx = np.where(parity == 0, seed_dx, four_dx)
        source_y = ys + dy
        source_x = xs + dx
        valid = (
            (source_y >= 0)
            & (source_y < height)
            & (source_x >= 0)
            & (source_x < width)
        )
        contexts[:, neighbour_index, :] = neutral
        contexts[valid, neighbour_index, :] = transformed[
            source_y[valid], source_x[valid], :3
        ]

    targets = transformed[ys, xs, :3]
    return _normalise_contexts(contexts), _normalise_targets(targets)


def _export_quantised(
    model: object, image_sha256: str, training_pixels: int
) -> dict[str, object]:
    import torch
    from torch import nn

    linear = [layer for layer in model.layers if isinstance(layer, nn.Linear)]
    result: dict[str, object] = {
        "format": FOUR_NEIGHBOR_MODEL_VERSION,
        "training_method": "single-image-all-pixels-checkerboard-four-neighbour",
        "training_image_sha256": image_sha256,
        "training_pixels": training_pixels,
    }
    names = ("w1_q8_8", "b1_q8_8", "w2_q8_8", "b2_q8_8")
    for index, layer in enumerate(linear):
        weights = np.rint(layer.weight.detach().cpu().numpy().T * 256.0)
        biases = np.rint(layer.bias.detach().cpu().numpy() * 256.0)
        result[names[index * 2]] = np.clip(weights, -32768, 32767).astype(np.int16).tolist()
        result[names[index * 2 + 1]] = np.clip(
            biases, -2_147_483_648, 2_147_483_647
        ).astype(np.int32).tolist()
    return result


def _choose_device(torch: object, requested: str):
    if requested != "auto":
        if requested == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable on this machine.")
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable on this machine.")
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_single_image_model(
    image_path: str | Path,
    output_path: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
    epochs: int = 5,
    batch_size: int = 32768,
    learning_rate: float = 0.001,
    seed: int = 17,
    device: str = "auto",
    max_pixels: int = 10_000_000,
    progress: TrainingProgress | None = None,
) -> dict[str, object]:
    """Train using every pixel of exactly one still image and export a decoder-ready model."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "Image-adaptive training requires PyTorch. Install it with "
            "python -m pip install -e ".[web,ml]" and restart Ponyo."
        ) from exc

    source = Path(image_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"Training input must be one image file: {source}")
    if epochs < 1 or batch_size < 1 or max_pixels < 1:
        raise ValueError("epochs, batch size and max-pixels must be positive.")

    try:
        with Image.open(source) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Animated images are not supported; choose a still frame.")
            pixels = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read training image: {exc}") from exc

    height, width, _ = pixels.shape
    total_pixels = height * width
    if total_pixels > max_pixels:
        raise ValueError(
            f"Image has {total_pixels:,} pixels, exceeding the {max_pixels:,}-pixel "
            "training limit. No pixels were silently omitted."
        )
    image_sha256 = hashlib.sha256(pixels.tobytes()).hexdigest()
    transformed = ycocg_r_forward(pixels.astype(np.int32))

    torch.manual_seed(seed)
    target_device = _choose_device(torch, device)

    class FourNeighborNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(12, 32),
                nn.ReLU(),
                nn.Linear(32, 3),
            )

        def forward(self, values: torch.Tensor) -> torch.Tensor:
            return self.layers(values)

    model = FourNeighborNet().to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    generator = np.random.default_rng(seed)

    def report(stage: str, message: str, completed: int, total: int) -> None:
        if progress:
            progress(
                {
                    "stage": stage,
                    "message": message,
                    "progress": completed / max(1, total),
                    "training_pixels": total_pixels,
                    "epoch": completed if stage == "training" else epochs,
                    "epochs": epochs,
                    "device": str(target_device),
                }
            )

    report(
        "training",
        f"Training on all {total_pixels:,} pixels ({width} × {height})…",
        0,
        epochs,
    )
    for epoch in range(epochs):
        model.train()
        order = generator.permutation(total_pixels)
        total_loss = 0.0
        seen = 0
        for start in range(0, total_pixels, batch_size):
            indices = order[start : start + batch_size]
            feature_array, target_array = _make_training_batch(transformed, indices)
            features = torch.from_numpy(feature_array).to(target_device)
            targets = torch.from_numpy(target_array).to(target_device)
            prediction = model(features)
            loss = nn.functional.mse_loss(prediction, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_count = len(indices)
            total_loss += float(loss.detach().item()) * batch_count
            seen += batch_count

        mean_loss = total_loss / max(1, seen)
        report(
            "training",
            f"Training model · epoch {epoch + 1}/{epochs} · all {seen:,} pixels · MSE {mean_loss:.6f}",
            epoch + 1,
            epochs,
        )

    model.eval()
    destination.parent.mkdir(parents=True, exist_ok=True)
    exported = _export_quantised(model, image_sha256, total_pixels)
    destination.write_text(json.dumps(exported, separators=(",", ":")), encoding="utf-8")

    checkpoint = Path(checkpoint_path).expanduser().resolve() if checkpoint_path else None
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "image_sha256": image_sha256,
                "training_pixels": total_pixels,
                "epochs": epochs,
                "seed": seed,
            },
            checkpoint,
        )

    result: dict[str, object] = {
        "model_path": str(destination),
        "model_bytes": destination.stat().st_size,
        "training_image_sha256": image_sha256,
        "training_pixels": total_pixels,
        "width": width,
        "height": height,
        "epochs": epochs,
        "device": str(target_device),
    }
    report("training_complete", "Training complete. Starting codec comparison…", epochs, epochs)
    return result
