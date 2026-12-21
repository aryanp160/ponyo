"""Train Ponyo's image-adaptive predictor on one captured/uploaded image."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ponyo.training import train_single_image_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Ponyo on every pixel of one image (not a directory)."
    )
    parser.add_argument("image", type=Path, help="One still image file")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("artifacts/model.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/model.pt"))
    parser.add_argument("--max-pixels", type=int, default=10_000_000)
    args = parser.parse_args()

    def show_progress(update: dict[str, object]) -> None:
        print(update.get("message", "Training…"), flush=True)

    result = train_single_image_model(
        args.image,
        args.output,
        checkpoint_path=args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=args.device,
        max_pixels=args.max_pixels,
        progress=show_progress,
    )
    print(f"Model: {result['model_path']}")
    print(f"Training pixels: {result['training_pixels']:,}")
    print(f"Model bytes: {result['model_bytes']:,}")


if __name__ == "__main__":
    main()
