"""Local browser camera demo for side-by-side codec benchmarking."""
from __future__ import annotations

import argparse
import io
import re
import uuid
from importlib.resources import files as package_files
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .comparisons import compress_and_compare

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
RESULTS_ROOT = Path.home() / ".ponyo" / "web-results"

app = FastAPI(
    title="Ponyo Camera Codec Lab",
    description="Capture a camera frame and compare image codecs on identical decoded pixels.",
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


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    page = package_files("ponyo").joinpath("web/index.html").read_text(encoding="utf-8")
    return HTMLResponse(page)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "ponyo-camera-codec-lab"}


@app.post("/api/compare")
async def compare(file: Annotated[UploadFile, File()]) -> dict[str, object]:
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
        rows = await run_in_threadpool(compress_and_compare, source, output_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not process the image: {exc}") from exc

    serialised: list[dict[str, object]] = []
    for row in rows:
        item: dict[str, object] = {
            "method": row.method,
            "kind": row.kind,
            "output_bytes": row.output_bytes,
            "reduction_percent": round(row.reduction_percent, 3),
            "elapsed_seconds": round(row.elapsed_seconds, 3),
            "status": row.status,
            "detail": row.detail,
            "download_url": None,
        }
        if row.status == "ok" and row.kind != "Reference" and row.output_path:
            output_path = Path(row.output_path).resolve()
            if output_path.parent == output_dir.resolve() and output_path.is_file():
                item["download_url"] = f"/api/results/{session_id}/{output_path.name}"
        serialised.append(item)

    return {
        "session_id": session_id,
        "width": width,
        "height": height,
        "channels": channels,
        "raw_pixel_bytes": width * height * channels,
        "uploaded_png_bytes": len(data),
        "results": serialised,
    }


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
        app,
        host=args.host,
        port=args.port,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
    )


if __name__ == "__main__":
    main()
