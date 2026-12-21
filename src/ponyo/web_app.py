"""Local camera workflow: train on the captured image, then compare all codecs."""
from __future__ import annotations

import argparse
import io
import re
import time
import uuid
from importlib.resources import files as package_files
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .comparisons import CompressionResult, compress_and_compare
from .training import train_single_image_model

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
TRAINING_MAX_PIXELS = 10_000_000
TRAINING_EPOCHS = 5
RESULTS_ROOT = Path.home() / ".ponyo" / "web-results"
JOBS: dict[str, dict[str, object]] = {}

app = FastAPI(
    title="Ponyo Camera Codec Lab",
    description=(
        "Capture an image, train an image-adaptive model on every pixel, "
        "then compare codecs against the same raw pixel buffer."
    ),
)


def _save_normalized_png(data: bytes, destination: Path) -> tuple[int, int, int]:
    """Decode an uploaded frame and save one canonical RGB/RGBA PNG."""
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if getattr(opened, "n_frames", 1) != 1:
                raise ValueError("Animated images are not supported. Capture a still frame.")
            opened.load()
            width, height = opened.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Image must contain no more than {MAX_IMAGE_PIXELS:,} pixels."
                )
            has_alpha = "A" in opened.getbands() or opened.info.get("transparency") is not None
            image = opened.convert("RGBA" if has_alpha else "RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded frame is not a readable image.") from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", compress_level=0)
    return width, height, len(image.getbands())


def _serialise_results(
    session_id: str, output_dir: Path, rows: list[CompressionResult]
) -> list[dict[str, object]]:
    serialised: list[dict[str, object]] = []
    for row in rows:
        item: dict[str, object] = {
            "method": row.method,
            "kind": row.kind,
            "output_bytes": row.output_bytes,
            "reduction_percent": round(row.reduction_percent, 3),
            "elapsed_seconds": round(row.elapsed_seconds, 3),
            "decode_seconds": (
                round(row.decode_seconds, 3) if row.decode_seconds is not None else None
            ),
            "status": row.status,
            "detail": row.detail,
            "download_url": None,
        }
        if row.status == "ok" and row.kind != "Reference" and row.output_path:
            output_path = Path(row.output_path).resolve()
            if output_path.parent == output_dir.resolve() and output_path.is_file():
                item["download_url"] = f"/api/results/{session_id}/{output_path.name}"
        serialised.append(item)
    return serialised


async def _run_training_and_comparison(
    session_id: str,
    source: Path,
    output_dir: Path,
    width: int,
    height: int,
    channels: int,
    uploaded_png_bytes: int,
) -> None:
    """Train first; measure training separately from encoder/decoder timings."""
    job = JOBS[session_id]
    model_path = output_dir / "image_adaptive_model.json"
    try:
        job.update(
            status="running",
            stage="training",
            progress=0.0,
            message=f"Training on every pixel in this {width:,} × {height:,} image…",
        )

        def training_progress(update: dict[str, object]) -> None:
            job.update(
                stage="training",
                progress=float(update.get("progress", 0.0)),
                message=str(update.get("message", "Training image-adaptive model…")),
                training_pixels=int(update.get("training_pixels", width * height)),
                epoch=int(update.get("epoch", 0)),
                epochs=int(update.get("epochs", TRAINING_EPOCHS)),
                device=str(update.get("device", "auto")),
            )

        training_started = time.perf_counter()
        training_info = await run_in_threadpool(
            train_single_image_model,
            source,
            model_path,
            epochs=TRAINING_EPOCHS,
            batch_size=32768,
            device="auto",
            max_pixels=TRAINING_MAX_PIXELS,
            progress=training_progress,
        )
        training_info["training_seconds"] = round(
            time.perf_counter() - training_started, 3
        )

        job.update(
            stage="comparison",
            progress=0.0,
            message="Training complete. Encoding the same decoded pixels with every codec…",
            training=training_info,
        )

        def comparison_progress(message: str) -> None:
            job.update(stage="comparison", message=message)

        rows = await run_in_threadpool(
            compress_and_compare,
            source,
            output_dir,
            comparison_progress,
            model_path=model_path,
        )
        result = {
            "session_id": session_id,
            "width": width,
            "height": height,
            "channels": channels,
            "raw_pixel_bytes": width * height * channels,
            "uploaded_png_bytes": uploaded_png_bytes,
            "training": training_info,
            "results": _serialise_results(session_id, output_dir, rows),
        }
        job.update(
            status="completed",
            stage="complete",
            progress=1.0,
            message="Image training and codec comparison complete.",
            result=result,
        )
    except Exception as exc:  # noqa: BLE001 - surface background failures to the browser.
        job.update(
            status="failed",
            stage="failed",
            message=str(exc),
            error=str(exc),
        )


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    page = package_files("ponyo").joinpath("web/index.html").read_text(encoding="utf-8")
    return HTMLResponse(page)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "ponyo-camera-codec-lab"}


@app.post("/api/compare")
async def compare(
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File()],
) -> dict[str, object]:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image frame.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image upload exceeds the 25 MB limit.")
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")

    session_id = uuid.uuid4().hex
    output_dir = RESULTS_ROOT / session_id
    source = output_dir / "camera_frame.png"
    try:
        width, height, channels = _save_normalized_png(data, source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not save the image: {exc}") from exc

    if width * height > TRAINING_MAX_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Image has {width * height:,} pixels. Image-adaptive training currently "
                f"supports up to {TRAINING_MAX_PIXELS:,} pixels so every pixel can be used."
            ),
        )

    JOBS[session_id] = {
        "session_id": session_id, "status": "queued", "stage": "queued",
        "progress": 0.0, "message": "Image saved locally. Training will start next…",
    }
    background_tasks.add_task(
        _run_training_and_comparison, session_id, source, output_dir,
        width, height, channels, len(data),
    )
    return {
        "session_id": session_id, "status": "queued",
        "width": width, "height": height, "channels": channels,
        "raw_pixel_bytes": width * height * channels,
    }


@app.get("/api/status/{session_id}")
async def session_status(session_id: str) -> dict[str, object]:
    if not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    job = JOBS.get(session_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return dict(job)


@app.get("/api/results/{session_id}/{filename}")
async def download_result(session_id: str, filename: str) -> FileResponse:
    if not re.fullmatch(r"[0-9a-f]{32}", session_id) or Path(filename).name != filename:
        raise HTTPException(status_code=404, detail="Result not found.")
    result_path = (RESULTS_ROOT / session_id / filename).resolve()
    expected_parent = (RESULTS_ROOT / session_id).resolve()
    if result_path.parent != expected_parent or not result_path.is_file():
        raise HTTPException(status_code=404, detail="Result not found.")
    return FileResponse(result_path, filename=filename)


def main() -> None:
    """Run the local web app; TLS flags enable camera access from other devices."""
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Ponyo camera codec comparison website.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: localhost).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ssl-certfile", help="TLS certificate file (needed for HTTPS on a phone).")
    parser.add_argument("--ssl-keyfile", help="TLS private key file.")
    args = parser.parse_args()
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error("--ssl-certfile and --ssl-keyfile must be supplied together.")
    uvicorn.run(
        app, host=args.host, port=args.port,
        ssl_certfile=args.ssl_certfile, ssl_keyfile=args.ssl_keyfile,
    )


if __name__ == "__main__":
    main()
