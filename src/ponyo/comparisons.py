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

from .codec import decode_image, encode_image
from .learned import FourNeighborPredictor, load_model

JXL_MISSING_MESSAGE = (
    "cjxl/djxl not found on PATH. Install the official libjxl tools: "
    "Windows binaries are available at https://github.com/libjxl/libjxl/releases/latest "
    "(add the folder containing cjxl.exe and djxl.exe to PATH); "
    "Ubuntu/Debian: sudo apt install libjxl-tools; macOS: brew install jpeg-xl. "
    "Restart Ponyo after updating PATH."
)

ProgressCallback = Callable[[str], None]


@dataclass
class CompressionResult:
    method: str
    kind: str
    output_path: str
    output_bytes: int
    reduction_percent: float
    elapsed_seconds: float = 0.0
    decode_seconds: float | None = None
    status: str = "ok"
    detail: str = ""


def _percent_reduction(original_bytes: int, output_bytes: int) -> float:
    if original_bytes <= 0:
        return 0.0
    return (1.0 - output_bytes / original_bytes) * 100.0


def _measure_decode(method: str, target: Path, output_dir: Path) -> float | None:
    started = time.perf_counter()
    if method.startswith("Ponyo"):
        decoded = output_dir / f".{target.stem}_decode_check.png"
        try:
            decode_image(target, decoded)
        finally:
            decoded.unlink(missing_ok=True)
        return time.perf_counter() - started
    if target.suffix.lower() == ".jxl":
        djxl = shutil.which("djxl")
        if djxl is None:
            return None
        decoded = output_dir / f".{target.stem}_decode_check.png"
        try:
            completed = subprocess.run(
                [djxl, str(target), str(decoded)],
                check=False, capture_output=True, text=True, timeout=1800,
            )
            if completed.returncode != 0 or not decoded.is_file():
                return None
        finally:
            decoded.unlink(missing_ok=True)
        return time.perf_counter() - started
    with Image.open(target) as decoded:
        decoded.load()
    return time.perf_counter() - started


def _save_result(
    rows: list[CompressionResult],
    method: str,
    kind: str,
    destination: Path,
    original_bytes: int,
    elapsed_seconds: float,
    decode_seconds: float | None,
    detail: str = "",
) -> None:
    size = destination.stat().st_size
    rows.append(CompressionResult(
        method=method, kind=kind, output_path=str(destination),
        output_bytes=size,
        reduction_percent=_percent_reduction(original_bytes, size),
        elapsed_seconds=elapsed_seconds, decode_seconds=decode_seconds,
        detail=detail,
    ))


def _run_cjxl(
    executable: str,
    source: Path,
    target: Path,
    distance: float,
    lossless_jpeg: bool = False,
) -> None:
    command = [
        executable, f"--distance={distance}",
        f"--lossless_jpeg={1 if lossless_jpeg else 0}",
        "--effort=7", str(source), str(target),
    ]
    completed = subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=1800,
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
    """Encode one normalized RGB/RGBA frame with every available codec.

    Ponyo's primary row is the smallest complete candidate. When an image-adaptive
    model is supplied, separate diagnostic rows expose the untrained predictor and
    forced image-trained predictor so training gains cannot be hidden by auto-select.
    """
    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    destination_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None else src.parent / f"{src.stem}_ponyo_results"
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
    canonical_source = destination_dir / f"{src.stem}_comparison_source.png"
    image.save(canonical_source, format="PNG", compress_level=0)

    selected_model = model_path
    if selected_model is None:
        installed_model = Path.home() / ".ponyo" / "model.json"
        selected_model = installed_model if installed_model.is_file() else None
    image_adaptive = False
    if selected_model is not None:
        try:
            image_adaptive = isinstance(load_model(selected_model), FourNeighborPredictor)
        except (OSError, ValueError, KeyError, TypeError):
            image_adaptive = False

    rows = [CompressionResult(
        method="Raw pixels", kind="Reference", output_path="",
        output_bytes=raw_pixel_bytes, reduction_percent=0.0,
        detail=(
            f"Uncompressed {width} × {height} × {channels} RGB/RGBA pixel buffer; "
            "all codecs receive these exact decoded pixels."
        ),
    )]

    tasks: list[tuple[str, str, str]] = [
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
            diagnostic_paths: dict[str, Path] = {}
            if method == "Ponyo":
                if image_adaptive:
                    diagnostic_paths = {
                        "predictive": destination_dir / f"{src.stem}_ponyo_adaptive_baseline.ponyo",
                        "checkerboard-4n": destination_dir / f"{src.stem}_ponyo_image_trained.ponyo",
                    }
                stats = encode_image(
                    canonical_source,
                    target,
                    model_path=selected_model,
                    candidate_paths=diagnostic_paths or None,
                )
                coding_mode = str(stats.get("coding_mode", "predictive"))
                entropy = stats.get("entropy", "adaptive-arithmetic-32-v1")
                detail = (
                    f"Automatic smallest-candidate selection: {coding_mode}; "
                    f"{entropy}; candidates={stats.get('candidate_sizes', {})}"
                )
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
                    raise RuntimeError(JXL_MISSING_MESSAGE)
                _run_cjxl(cjxl, canonical_source, target, distance=0.0)
                detail = "libjxl cjxl; --distance=0 (mathematically lossless)"
            elif method == "JPEG XL distance 1.0":
                if cjxl is None:
                    raise RuntimeError(JXL_MISSING_MESSAGE)
                _run_cjxl(cjxl, canonical_source, target, distance=1.0)
                detail = "libjxl cjxl; --distance=1.0 (lossy)"

            encode_elapsed = time.perf_counter() - started
            decode_elapsed = _measure_decode(method, target, destination_dir)
            _save_result(
                rows, method, kind, target, raw_pixel_bytes,
                elapsed_seconds=encode_elapsed, decode_seconds=decode_elapsed,
                detail=detail,
            )
            if method == "Ponyo" and image_adaptive:
                diagnostics = (
                    (
                        "Ponyo adaptive baseline",
                        "predictive",
                        "Untrained adaptive predictor, written during the shared Ponyo candidate pass.",
                    ),
                    (
                        "Ponyo image-trained",
                        "checkerboard-4n",
                        "Forced image-trained predictor, written during the shared Ponyo candidate pass.",
                    ),
                )
                for diagnostic_name, candidate_mode, diagnostic_detail in diagnostics:
                    diagnostic_file = Path(stats["candidate_paths"][candidate_mode])
                    diagnostic_decode = _measure_decode(
                        diagnostic_name, diagnostic_file, destination_dir
                    )
                    _save_result(
                        rows,
                        diagnostic_name,
                        "Lossless",
                        diagnostic_file,
                        raw_pixel_bytes,
                        elapsed_seconds=encode_elapsed,
                        decode_seconds=diagnostic_decode,
                        detail=(
                            diagnostic_detail
                            + " Encode time is shared candidate-set processing time."
                        ),
                    )
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
            encode_elapsed = time.perf_counter() - started
            rows.append(CompressionResult(
                method=method, kind=kind, output_path="", output_bytes=0,
                reduction_percent=0.0, elapsed_seconds=encode_elapsed,
                status="unavailable", detail=str(exc),
            ))

    report = destination_dir / "comparison.csv"
    with report.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    if progress:
        progress(f"Finished. Results saved in {destination_dir}")
    return rows
