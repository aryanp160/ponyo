"""Run Ponyo and conventional image encoders against identical decoded pixels."""
from __future__ import annotations

import csv
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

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
    elapsed_seconds: float = 0.0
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
    elapsed_seconds: float,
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
            elapsed_seconds=elapsed_seconds,
            detail=detail,
        )
    )


def _run_cjxl(
    executable: str,
    source: Path,
    target: Path,
    distance: float,
    lossless_jpeg: bool = False,
) -> None:
    command = [
        executable,
        f"--distance={distance}",
        f"--lossless_jpeg={1 if lossless_jpeg else 0}",
        "--effort=7",
        str(source),
        str(target),
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "cjxl failed").strip()
        raise RuntimeError(detail[-1500:])
    if not target.is_file() or target.stat().st_size == 0:
        raise RuntimeError("cjxl did not create a valid output file")


def compress_and_compare(
    source: str | Path,
    output_dir: str | Path | None = None,
    progress: ProgressCallback | None = None,
    *,
    model_path: str | Path | None = None,
) -> list[CompressionResult]:
    """Encode one decoded pixel buffer with every codec and compare to its raw size.

    The reference is width * height * channels bytes, not the size of the source
    JPEG/PNG/WebP container. Every encoder receives the same normalized RGB/RGBA
    PNG, avoiding unfair comparisons against an already-compressed JPEG input.
    """
    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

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

    width, height = image.size
    channels = len(image.getbands())
    raw_pixel_bytes = width * height * channels

    # A shared lossless PNG source ensures every codec sees identical RGB/RGBA pixels.
    canonical_source = destination_dir / f"{src.stem}_comparison_source.png"
    image.save(canonical_source, format="PNG", compress_level=0)

    rows = [
        CompressionResult(
            method="Raw pixels",
            kind="Reference",
            output_path="",
            output_bytes=raw_pixel_bytes,
            reduction_percent=0.0,
            detail=(
                f"Uncompressed {width} × {height} × {channels} RGB/RGBA pixel buffer; "
                "all codecs receive these exact decoded pixels."
            ),
        )
    ]

    tasks = [
        ("Ponyo", "Lossless", ".ponyo"),
        ("PNG optimized", "Lossless", ".png"),
        ("WebP lossless", "Lossless", ".webp"),
        ("JPEG XL lossless", "Lossless", ".jxl"),
        ("TIFF LZW", "Lossless", ".tiff"),
        ("WebP quality 85", "Lossy", ".webp"),
        ("JPEG XL distance 1.0", "Lossy", ".jxl"),
        ("JPEG quality 85", "Lossy", ".jpg"),
    ]
    cjxl = shutil.which("cjxl")

    for method, kind, extension in tasks:
        if progress:
            progress(f"Running {method}…")
        safe_name = method.lower().replace(" ", "_").replace(".", "_")
        target = destination_dir / f"{src.stem}_{safe_name}{extension}"
        if target.exists():
            target.unlink()
        started = time.perf_counter()
        try:
            detail = ""
            if method == "Ponyo":
                selected_model = model_path
                if selected_model is None:
                    installed_model = Path.home() / ".ponyo" / "model.json"
                    selected_model = installed_model if installed_model.is_file() else None
                stats = encode_image(canonical_source, target, model_path=selected_model)
                coding_mode = stats.get("coding_mode", "predictive")
                entropy = stats.get("entropy", "adaptive-arithmetic-32-v1")
                if coding_mode == "palette":
                    detail = f"Lossless palette-index coding; {entropy}"
                elif coding_mode == "checkerboard-4n":
                    detail = f"Image-trained four-neighbour ML predictor; {entropy}"
                elif stats.get("learned_model"):
                    detail = f"Legacy trained predictor; {entropy}"
                else:
                    detail = f"Reference predictor; {entropy}"
            elif method == "PNG optimized":
                image.save(target, format="PNG", optimize=True, compress_level=9)
                detail = "Pixel-exact"
            elif method == "WebP lossless":
                image.save(target, format="WEBP", lossless=True, quality=100, method=6, exact=True)
                detail = "Pixel-exact"
            elif method == "WebP quality 85":
                image.save(target, format="WEBP", quality=85, method=6)
                detail = "Lossy; quality setting 85"
            elif method == "JPEG quality 85":
                if image.mode == "RGBA":
                    jpeg_image = Image.new("RGB", image.size, (255, 255, 255))
                    jpeg_image.paste(image, mask=image.getchannel("A"))
                else:
                    jpeg_image = image.convert("RGB")
                jpeg_image.save(target, format="JPEG", quality=85, optimize=True, progressive=True)
                detail = "Lossy; quality setting 85; transparency is composited on white"
            elif method == "TIFF LZW":
                image.save(target, format="TIFF", compression="tiff_lzw")
                detail = "Pixel-exact"
            elif method == "JPEG XL lossless":
                if cjxl is None:
                    raise RuntimeError("cjxl not installed; install libjxl to enable JPEG XL")
                _run_cjxl(cjxl, canonical_source, target, distance=0.0)
                detail = "libjxl cjxl; --distance=0 (mathematically lossless)"
            elif method == "JPEG XL distance 1.0":
                if cjxl is None:
                    raise RuntimeError("cjxl not installed; install libjxl to enable JPEG XL")
                _run_cjxl(cjxl, canonical_source, target, distance=1.0)
                detail = "libjxl cjxl; --distance=1.0 (lossy)"

            elapsed = time.perf_counter() - started
            _save_result(
                rows, method, kind, target, raw_pixel_bytes, elapsed_seconds=elapsed, detail=detail
            )
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
            elapsed = time.perf_counter() - started
            rows.append(
                CompressionResult(
                    method=method,
                    kind=kind,
                    output_path="",
                    output_bytes=0,
                    reduction_percent=0.0,
                    elapsed_seconds=elapsed,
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
