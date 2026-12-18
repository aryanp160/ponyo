"""Run Ponyo and conventional image encoders against the same source pixels."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from PIL import Image

from .codec import encode_image

ProgressCallback = Callable[[str], None]


@dataclass
class CompressionResult:
    method: str
    kind: str
    output_path: str
    output_bytes: int
    reduction_percent: float
    status: str = "ok"
    detail: str = ""


def _percent_reduction(original_bytes: int, output_bytes: int) -> float:
    if original_bytes <= 0:
        return 0.0
    return (1.0 - output_bytes / original_bytes) * 100.0


def _save_result(
    rows: list[CompressionResult],
    method: str,
    kind: str,
    destination: Path,
    original_bytes: int,
    detail: str = "",
) -> None:
    size = destination.stat().st_size
    rows.append(
        CompressionResult(
            method=method,
            kind=kind,
            output_path=str(destination),
            output_bytes=size,
            reduction_percent=_percent_reduction(original_bytes, size),
            detail=detail,
        )
    )


def compress_and_compare(
    source: str | Path,
    output_dir: str | Path | None = None,
    progress: ProgressCallback | None = None,
) -> list[CompressionResult]:
    """Compress one image with Ponyo and common formats, writing every output."""
    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    original_bytes = src.stat().st_size
    if original_bytes <= 0:
        raise ValueError("source file is empty")

    destination_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else src.parent / f"{src.stem}_ponyo_results"
    )
    destination_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as opened:
        if getattr(opened, "n_frames", 1) != 1:
            raise ValueError("Animated images are not supported; use a single-frame image.")
        has_alpha = "A" in opened.getbands() or opened.info.get("transparency") is not None
        image = opened.convert("RGBA" if has_alpha else "RGB")
        png_source = (
            opened.copy()
            if opened.mode in ("1", "L", "LA", "P", "RGB", "RGBA", "I;16")
            else image.copy()
        )

    rows = [
        CompressionResult(
            method="Original",
            kind="Reference",
            output_path=str(src),
            output_bytes=original_bytes,
            reduction_percent=0.0,
            detail="Baseline file size",
        )
    ]

    tasks = [
        ("Ponyo", "Lossless", ".ponyo"),
        ("PNG optimized", "Lossless", ".png"),
        ("WebP lossless", "Lossless", ".webp"),
        ("WebP quality 85", "Lossy", ".webp"),
        ("JPEG quality 85", "Lossy", ".jpg"),
        ("TIFF LZW", "Lossless", ".tiff"),
    ]
    for method, kind, extension in tasks:
        if progress:
            progress(f"Running {method}…")
        safe_name = method.lower().replace(" ", "_").replace(".", "")
        target = destination_dir / f"{src.stem}_{safe_name}{extension}"
        try:
            if method == "Ponyo":
                stats = encode_image(src, target)
                detail = "Trained predictor embedded" if stats.get("learned_model") else "Reference predictor"
                _save_result(rows, method, kind, target, original_bytes, detail)
            elif method == "PNG optimized":
                png_source.save(target, format="PNG", optimize=True, compress_level=9)
                _save_result(rows, method, kind, target, original_bytes, "Pixel-exact")
            elif method == "WebP lossless":
                image.save(target, format="WEBP", lossless=True, quality=100, method=6, exact=True)
                _save_result(rows, method, kind, target, original_bytes, "Pixel-exact")
            elif method == "WebP quality 85":
                image.save(target, format="WEBP", quality=85, method=6)
                _save_result(rows, method, kind, target, original_bytes, "Lossy; quality setting 85")
            elif method == "JPEG quality 85":
                if image.mode == "RGBA":
                    jpeg_image = Image.new("RGB", image.size, (255, 255, 255))
                    jpeg_image.paste(image, mask=image.getchannel("A"))
                else:
                    jpeg_image = image.convert("RGB")
                jpeg_image.save(target, format="JPEG", quality=85, optimize=True, progressive=True)
                _save_result(rows, method, kind, target, original_bytes, "Lossy; transparency is composited on white")
            elif method == "TIFF LZW":
                image.save(target, format="TIFF", compression="tiff_lzw")
                _save_result(rows, method, kind, target, original_bytes, "Pixel-exact")
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            rows.append(
                CompressionResult(
                    method=method,
                    kind=kind,
                    output_path="",
                    output_bytes=0,
                    reduction_percent=0.0,
                    status="unavailable",
                    detail=str(exc),
                )
            )

    report = destination_dir / "comparison.csv"
    with report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    if progress:
        progress(f"Finished. Results saved in {destination_dir}")
    return rows
