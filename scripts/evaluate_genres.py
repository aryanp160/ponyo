"""Evaluate compression coverage across manually curated image genres.

Expected input layout:
  test_images/
    transport/
    portraits/
    scenery/
    food/
    architecture/
    animals/
    products/
    text_screenshots/
    night_low_light/
    indoor/

Writes per-image outputs, image-results.csv, genre-summary.csv and dataset-summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ponyo.comparisons import compress_and_compare

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
LOSSLESS_METHODS = {
    "Ponyo",
    "PNG optimized",
    "WebP lossless",
    "JPEG XL lossless",
    "TIFF LZW",
}


def discover_genres(root: Path) -> dict[str, list[Path]]:
    genres: dict[str, list[Path]] = {}
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        images = sorted(
            path for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if images:
            genres[folder.name] = images
    if not genres:
        raise ValueError(
            "No genre folders with images found. Create one folder per genre, "
            "for example test_images/transport/ and test_images/portraits/."
        )
    return genres


def _aggregate(
    genre: str,
    method: str,
    results: list[dict[str, Any]],
    wins: int,
) -> dict[str, Any]:
    values = [row for row in results if row["status"] == "ok"]
    reductions = [float(row["reduction_percent"]) for row in values]
    output_sizes = [int(row["output_bytes"]) for row in values]
    times = [float(row["elapsed_seconds"]) for row in values]
    return {
        "genre": genre,
        "method": method,
        "kind": values[0]["kind"] if values else "",
        "images": len(results),
        "available": len(values),
        "mean_saved_percent": statistics.fmean(reductions) if reductions else "",
        "median_saved_percent": statistics.median(reductions) if reductions else "",
        "min_saved_percent": min(reductions) if reductions else "",
        "max_saved_percent": max(reductions) if reductions else "",
        "mean_output_bytes": statistics.fmean(output_sizes) if output_sizes else "",
        "mean_encode_seconds": statistics.fmean(times) if times else "",
        "images_smaller_than_raw_pixels": sum(value > 0 for value in reductions),
        "lossless_best_size_wins": wins,
    }


def evaluate_dataset(
    root: Path,
    output: Path,
    limit_per_genre: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = root.expanduser().resolve()
    output = output.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    try:
        output.relative_to(root)
    except ValueError:
        pass
    else:
        raise ValueError("Choose an output folder outside the input dataset folder.")
    genres = discover_genres(root)
    image_rows: list[dict[str, Any]] = []
    per_genre: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    winners_by_genre: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    expected_images: dict[str, int] = {}

    output.mkdir(parents=True, exist_ok=True)
    for genre, paths in genres.items():
        selected = paths[:limit_per_genre] if limit_per_genre else paths
        expected_images[genre] = len(selected)
        print(f"\n[{genre}] evaluating {len(selected)} image(s)")
        for index, source in enumerate(selected, start=1):
            relative = source.relative_to(root / genre)
            image_key = f"{relative.stem}_{relative.suffix.lstrip('.')}"
            image_output = output / "files" / genre / relative.parent / image_key
            print(f"  {index}/{len(selected)} {relative}")
            results = compress_and_compare(source, image_output)
            serialised: list[dict[str, Any]] = []
            for result in results:
                row = asdict(result)
                row.update(
                    {
                        "genre": genre,
                        "source": str(source),
                        "relative_path": str(source.relative_to(root)),
                    }
                )
                image_rows.append(row)
                serialised.append(row)
                if result.method != "Raw pixels":
                    per_genre[(genre, result.method)].append(row)

            lossless = [
                row for row in serialised
                if row["method"] in LOSSLESS_METHODS and row["status"] == "ok"
            ]
            if lossless:
                smallest = min(int(row["output_bytes"]) for row in lossless)
                best = [row for row in lossless if int(row["output_bytes"]) == smallest]
                for row in best:
                    winners_by_genre[genre][row["method"]] += 1

    image_csv = output / "image-results.csv"
    fields = [
        "genre", "source", "relative_path", "method", "kind", "status",
        "output_bytes", "reduction_percent", "elapsed_seconds", "output_path", "detail",
    ]
    with image_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in image_rows:
            writer.writerow({field: row.get(field, "") for field in fields})

    summary_rows: list[dict[str, Any]] = []
    all_methods = sorted({row["method"] for row in image_rows if row["method"] != "Raw pixels"})
    for genre in genres:
        for method in all_methods:
            rows = per_genre.get((genre, method), [])
            if rows:
                summary_rows.append(
                    _aggregate(genre, method, rows, winners_by_genre[genre].get(method, 0))
                )
    for method in all_methods:
        rows = [row for row in image_rows if row["method"] == method]
        total_wins = sum(winners_by_genre[genre].get(method, 0) for genre in genres)
        summary_rows.append(_aggregate("ALL", method, rows, total_wins))

    summary_csv = output / "genre-summary.csv"
    if summary_rows:
        with summary_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)

    metadata = {
        "dataset_root": str(root),
        "genres": expected_images,
        "total_images": sum(expected_images.values()),
        "lossless_winner_definition": (
            "Smallest output bytes among available Ponyo, optimized PNG, WebP lossless, "
            "JPEG XL lossless and TIFF LZW outputs; ties share the win."
        ),
        "jpeg_xl": "JPEG XL rows are unavailable when cjxl is not installed.",
        "outputs": {
            "per_image": str(image_csv),
            "genre_summary": str(summary_csv),
        },
    }
    (output / "dataset-summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return image_rows, summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Ponyo across image genres")
    parser.add_argument("dataset", type=Path, help="Directory containing one folder per genre")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/genre-evaluation"),
        help="Folder for encoded images and CSV summaries",
    )
    parser.add_argument(
        "--limit-per-genre", type=int, default=None,
        help="Optional quick-run limit; omit for the full evaluation",
    )
    args = parser.parse_args()
    if args.limit_per_genre is not None and args.limit_per_genre < 1:
        parser.error("--limit-per-genre must be at least 1")
    image_rows, _summary_rows = evaluate_dataset(
        args.dataset, args.output, args.limit_per_genre
    )
    print(
        f"\nEvaluated {sum(1 for row in image_rows if row['method'] == 'Raw pixels')} images. "
        f"Summary: {args.output.resolve() / 'genre-summary.csv'}"
    )
    print("JPEG XL is included when cjxl is installed; unavailable codecs are recorded, not skipped.")


if __name__ == "__main__":
    main()
