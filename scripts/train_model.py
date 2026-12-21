"""Train Ponyo's four-neighbour predictor on every pixel of one image.

This is intentionally image-adaptive training, not a general-purpose model
trained on a folder of images. Example:
    python scripts/train_model.py path/to/captured-frame.png --epochs 10 --device auto
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ponyo.checkerboard import NEUTRAL_CONTEXT, context_offsets
from ponyo.learned import FOUR_NEIGHBOR_MODEL_VERSION
from ponyo.transforms import ycocg_r_forward


class FourNeighborNet(nn.Module):
    """Small model trained on four 3-channel neighbour pixels."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        if requested == "mps" and not torch.backends.mps.is_available():
            raise SystemExit("MPS is not available. Use --device auto or --device cpu.")
        if requested == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA is not available on this machine.")
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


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


def make_training_batch(
    transformed: np.ndarray, flat_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build exactly the contexts the decoder will have for each pixel."""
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


def export_quantised(
    model: FourNeighborNet, image_sha256: str, training_pixels: int
) -> dict[str, object]:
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


def load_training_image(path: Path) -> tuple[np.ndarray, str]:
    if not path.is_file():
        raise SystemExit(f"Training input must be one image file, not a folder: {path}")
    try:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise SystemExit("Animated images are not supported; choose one still frame.")
            pixels = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Could not read training image: {exc}") from exc
    digest = hashlib.sha256(pixels.tobytes()).hexdigest()
    return pixels, digest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train one image-adaptive Ponyo model using every pixel of one image."
    )
    parser.add_argument("image", type=Path, help="One captured/uploaded image file (not a folder)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("artifacts/model.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/model.pt"))
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=10_000_000,
        help="Safety limit; every pixel is used when the image is within this limit.",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.max_pixels < 1:
        raise SystemExit("epochs, batch size, and max pixels must be positive.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    pixels, image_sha256 = load_training_image(args.image)
    height, width, _ = pixels.shape
    total_pixels = height * width
    if total_pixels > args.max_pixels:
        raise SystemExit(
            f"Image has {total_pixels:,} pixels, above --max-pixels={args.max_pixels:,}. "
            "Increase the limit to train on every pixel; no pixels are silently sampled."
        )

    transformed = ycocg_r_forward(pixels.astype(np.int32))
    device = choose_device(args.device)
    model = FourNeighborNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    generator = np.random.default_rng(args.seed)

    print(f"Image: {args.image}")
    print(f"Dimensions: {width} x {height} RGB ({total_pixels:,} training pixels)")
    print("Context: four causal neighbours, with a checkerboard two-pass scan")
    print(f"Device: {device}; epochs: {args.epochs}; batch size: {args.batch_size}")

    for epoch in range(args.epochs):
        model.train()
        order = generator.permutation(total_pixels)
        total_loss = 0.0
        seen = 0
        for start in range(0, total_pixels, args.batch_size):
            indices = order[start : start + args.batch_size]
            feature_array, target_array = make_training_batch(transformed, indices)
            features = torch.from_numpy(feature_array).to(device)
            targets = torch.from_numpy(target_array).to(device)

            prediction = model(features)
            loss = nn.functional.mse_loss(prediction, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_count = len(indices)
            total_loss += float(loss.detach().item()) * batch_count
            seen += batch_count

        print(
            f"epoch {epoch + 1:02d}/{args.epochs} "
            f"all_pixel_train_mse={total_loss / max(1, seen):.8f} "
            f"pixels_seen={seen:,}"
        )

    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    exported = export_quantised(model, image_sha256, total_pixels)
    args.output.write_text(json.dumps(exported, separators=(",", ":")), encoding="utf-8")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "image_sha256": image_sha256,
            "training_pixels": total_pixels,
            "epochs": args.epochs,
            "seed": args.seed,
        },
        args.checkpoint,
    )
    print(f"Single-image model: {args.output}")
    print(f"Training checkpoint: {args.checkpoint}")
    print("Install for Ponyo with:")
    print('  New-Item -ItemType Directory -Force "$HOME\\.ponyo" | Out-Null')
    print(f'  Copy-Item "{args.output.resolve()}" "$HOME\\.ponyo\\model.json" -Force')


if __name__ == "__main__":
    main()
