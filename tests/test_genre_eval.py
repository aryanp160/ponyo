from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_genres import evaluate_dataset


def test_genre_evaluation_creates_per_image_and_summary_reports(tmp_path: Path):
    dataset = tmp_path / "test_images"
    for genre, seed in (("transport", 3), ("food", 9)):
        folder = dataset / genre
        folder.mkdir(parents=True)
        pixels = np.random.default_rng(seed).integers(0, 256, (5, 6, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / "sample.png")

    output = tmp_path / "evaluation"
    image_rows, summary_rows = evaluate_dataset(dataset, output)

    assert len([row for row in image_rows if row["method"] == "Raw pixels"]) == 2
    assert {row["genre"] for row in image_rows} == {"food", "transport"}
    assert (output / "image-results.csv").is_file()
    assert (output / "genre-summary.csv").is_file()
    assert (output / "dataset-summary.json").is_file()
    assert any(row["genre"] == "ALL" for row in summary_rows)
