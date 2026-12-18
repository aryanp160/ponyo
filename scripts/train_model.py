"""Train and export Ponyo's deterministic causal RGB predictor.

Example:
  python scripts/train_model.py ./data/DIV2K_train_HR --epochs 20
  # Copy artifacts/model.json to ~/.ponyo/model.json to make the GUI use it.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ponyo.learned import MODEL_VERSION  # noqa: E402
from ponyo.transforms import ycocg_r_forward  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".bmp", ".webp", ".tif", ".tiff", ".jpg", ".jpeg"}


def normalise(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    values[..., 0::3] = (values[..., 0::3] - 128.0) / 127.0
    values[..., 1::3] /= 255.0
    values[..., 2::3] /= 255.0
    return values


class CausalPatchDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, files: list[Path], patch_size: int, samples: int) -> None:
        self.files = files
        self.patch_size = patch_size
        self.samples = samples

    def __len__(self) -> int:
        return self.samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        del index
        path = random.choice(self.files)
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.width < self.patch_size or image.height < self.patch_size:
                image = image.resize(
                    (max(self.patch_size, image.width), max(self.patch_size, image.height)),
                    Image.Resampling.BICUBIC,
                )
            x0 = random.randint(0, image.width - self.patch_size)
            y0 = random.randint(0, image.height - self.patch_size)
            patch = np.asarray(
                image.crop((x0, y0, x0 + self.patch_size, y0 + self.patch_size)),
                dtype=np.uint8,
            )
        transformed = ycocg_r_forward(patch.astype(np.int32))
        left = transformed[1:, :-1]
        up = transformed[:-1, 1:]
        upper_left = transformed[:-1, :-1]
        target = transformed[1:, 1:]
        features = np.concatenate((left, up, upper_left), axis=-1)
        features = normalise(features).reshape(-1, 9)
        targets = normalise(target).reshape(-1, 3)
        return torch.from_numpy(features), torch.from_numpy(targets)


class PredictorNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(9, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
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


def export_quantised(model: PredictorNet) -> dict[str, object]:
    linear = [layer for layer in model.layers if isinstance(layer, nn.Linear)]
    result: dict[str, object] = {"format": MODEL_VERSION}
    names = ("w1_q8_8", "b1_q8_8", "w2_q8_8", "b2_q8_8", "w3_q8_8", "b3_q8_8")
    for index, layer in enumerate(linear):
        weights = np.rint(layer.weight.detach().cpu().numpy().T * 256.0)
        biases = np.rint(layer.bias.detach().cpu().numpy() * 256.0)
        result[names[index * 2]] = np.clip(weights, -32768, 32767).astype(np.int16).tolist()
        result[names[index * 2 + 1]] = np.clip(
            biases, -2_147_483_648, 2_147_483_647
        ).astype(np.int32).tolist()
    return result


def evaluate(
    model: PredictorNet, loader: DataLoader, device: torch.device, limit: int = 20
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for features, targets in loader:
            x = features.flatten(0, 1).to(device)
            y = targets.flatten(0, 1).to(device)
            total += float(nn.functional.mse_loss(model(x), y).item())
            count += 1
            if count >= limit:
                break
    return total / max(1, count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Ponyo's lossless causal predictor")
    parser.add_argument("dataset", type=Path, help="Folder containing training images")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4, help="Patches per batch")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--samples-per-epoch", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("artifacts/model.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/model.pt"))
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patch_size < 8:
        raise SystemExit("epochs/batch size must be positive and patch size must be >= 8")
    files = sorted(
        path for path in args.dataset.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(files) < 2:
        raise SystemExit("Provide at least two images so training and validation stay separate.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    shuffled = files.copy()
    random.shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * 0.1))
    validation_files = shuffled[:validation_count]
    training_files = shuffled[validation_count:]
    device = choose_device(args.device)
    print(f"Device: {device}; train images: {len(training_files)}; validation images: {len(validation_files)}")

    train_data = CausalPatchDataset(training_files, args.patch_size, args.samples_per_epoch)
    val_data = CausalPatchDataset(
        validation_files, args.patch_size, max(16, args.samples_per_epoch // 8)
    )
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = PredictorNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_validation = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        steps = 0
        for features, targets in train_loader:
            x = features.flatten(0, 1).to(device)
            y = targets.flatten(0, 1).to(device)
            prediction = model(x)
            loss = nn.functional.mse_loss(prediction, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach().item())
            steps += 1
        validation = evaluate(model, val_loader, device)
        training = running / max(1, steps)
        print(
            f"epoch {epoch + 1:03d}/{args.epochs} "
            f"train_mse={training:.7f} validation_mse={validation:.7f}"
        )
        if validation < best_validation:
            best_validation = validation
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("training did not produce a model")
    model.load_state_dict(best_state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(export_quantised(model), separators=(",", ":")),
        encoding="utf-8",
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "seed": args.seed,
            "training_images": len(training_files),
            "validation_images": len(validation_files),
            "validation_mse": best_validation,
        },
        args.checkpoint,
    )
    print(f"Quantised decoder-ready model: {args.output}")
    print(f"Training checkpoint: {args.checkpoint}")
    print("To enable it in Ponyo: mkdir -p ~/.ponyo && cp "
          f"{args.output.resolve()} ~/.ponyo/model.json")


if __name__ == "__main__":
    main()
