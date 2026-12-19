"""Download a simple, uncurated sample of random raster images from Wikimedia Commons.

This intentionally does not search by genre or require a particular subject.
Each file's Commons page and available license metadata are recorded in
licenses.csv. Review those records before redistributing any downloaded files.
"""
from __future__ import annotations

import argparse
import csv
import html
import io
import json
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image

API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "PonyoRandomDataset/1.0 "
    "(https://github.com/aryanp160/ponyo; local compression research)"
)
MAX_IMAGE_BYTES = 20 * 1024 * 1024
THUMBNAIL_WIDTH = 1600
BATCH_SIZE = 10


def clean_text(value: object) -> str:
    value = str(value or "")
    value = re.sub(r"<br\\s*/?>", " ", value, flags=re.IGNORECASE)
    value = re.sub(r"<[^>]*>", " ", value)
    return re.sub(r"\\s+", " ", html.unescape(value)).strip()


def metadata_value(metadata: dict[str, Any], key: str) -> str:
    item = metadata.get(key, {})
    if isinstance(item, dict):
        return clean_text(item.get("value", ""))
    return clean_text(item)


def request_json(params: dict[str, str], delay: float) -> dict[str, Any]:
    request = Request(API_URL + "?" + urlencode(params), headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                raw = response.read()
            if delay:
                time.sleep(delay)
            payload = json.loads(raw.decode("utf-8"))
            if "error" in payload:
                raise RuntimeError(f"Wikimedia API error: {payload['error']}")
            return payload
        except HTTPError as exc:
            last_error = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt == 3:
                raise
        time.sleep(delay * (2 ** (attempt + 1)))
    raise RuntimeError(f"Wikimedia API request failed: {last_error}")


def random_file_titles(delay: float) -> list[str]:
    payload = request_json(
        {
            "action": "query",
            "list": "random",
            "rnnamespace": "6",
            "rnlimit": "50",
            "format": "json",
            "formatversion": "2",
        },
        delay,
    )
    pages = payload.get("query", {}).get("random", [])
    return [
        str(page["title"])
        for page in pages
        if isinstance(page, dict) and str(page.get("title", "")).startswith("File:")
    ]


def _pages_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    pages = payload.get("query", {}).get("pages", [])
    if isinstance(pages, dict):
        return list(pages.values())
    return pages if isinstance(pages, list) else []


def image_info_for_titles(titles: list[str], delay: float) -> list[dict[str, Any]]:
    """Fetch metadata in small batches; isolate unsupported files on failure."""
    pages: list[dict[str, Any]] = []
    for offset in range(0, len(titles), BATCH_SIZE):
        batch = titles[offset : offset + BATCH_SIZE]
        params = {
            "action": "query",
            "titles": "|".join(batch),
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "iiurlwidth": str(THUMBNAIL_WIDTH),
            "format": "json",
            "formatversion": "2",
        }
        try:
            pages.extend(_pages_from_payload(request_json(params, delay)))
        except (HTTPError, URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            print(f"  Retrying {len(batch)} file(s) separately after metadata error: {exc}")
            for title in batch:
                single = dict(params)
                single["titles"] = title
                try:
                    pages.extend(_pages_from_payload(request_json(single, delay)))
                except (HTTPError, URLError, TimeoutError, RuntimeError, json.JSONDecodeError):
                    print(f"  Skipped metadata for {title}")
    return pages


def image_candidate(page: dict[str, Any]) -> dict[str, str] | None:
    infos = page.get("imageinfo") or []
    if not infos:
        return None
    info = infos[0]
    mime = str(info.get("mime", "")).lower()
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        return None
    thumb_url = info.get("thumburl")
    if not thumb_url:
        return None
    try:
        width = int(info.get("width", 0))
        height = int(info.get("height", 0))
    except (TypeError, ValueError):
        return None
    if min(width, height) < 256:
        return None

    metadata = info.get("extmetadata") or {}
    return {
        "title": clean_text(page.get("title", "")),
        "author": metadata_value(metadata, "Artist"),
        "credit": metadata_value(metadata, "Credit"),
        "description": metadata_value(metadata, "ImageDescription"),
        "license": metadata_value(metadata, "LicenseShortName"),
        "license_url": metadata_value(metadata, "LicenseUrl"),
        "page_url": str(info.get("descriptionurl", "")),
        "download_url": str(thumb_url),
    }


def download_image(candidate: dict[str, str], destination_stem: Path) -> tuple[Path, int]:
    request = Request(candidate["download_url"], headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        data = response.read(MAX_IMAGE_BYTES + 1)
    if not data:
        raise ValueError("empty image response")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("thumbnail exceeds 20 MiB")

    with Image.open(io.BytesIO(data)) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("animated image")
        image_format = (image.format or "").upper()
        if image_format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError(f"unsupported thumbnail format: {image_format}")
        image.verify()

    suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[image_format]
    destination = destination_stem.with_suffix(suffix)
    destination.write_bytes(data)
    return destination, len(data)


def existing_titles(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        return set()
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        return {
            row.get("title", "")
            for row in csv.DictReader(handle)
            if row.get("title")
        }


def populate_dataset(
    root: Path,
    count: int = 300,
    delay: float = 0.15,
    max_rounds: int = 40,
) -> int:
    root = root.expanduser().resolve()
    image_dir = root / "random_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "licenses.csv"
    seen = existing_titles(manifest_path)
    saved_files = sorted(
        path for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    saved = len(saved_files)
    fields = [
        "filename", "title", "author", "credit", "description",
        "license", "license_url", "file_page_url", "downloaded_from_url",
    ]
    write_mode = "a" if manifest_path.exists() else "w"

    with manifest_path.open(write_mode, newline="", encoding="utf-8") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=fields)
        if write_mode == "w":
            writer.writeheader()

        round_number = 0
        while saved < count and round_number < max_rounds:
            round_number += 1
            print(f"\\n[batch {round_number}/{max_rounds}] Need {count - saved} more image(s)…", flush=True)
            titles = random_file_titles(delay)
            titles = [title for title in titles if title not in seen]
            if not titles:
                print("  No new random file titles in this batch; trying another batch.")
                continue

            pages = image_info_for_titles(titles, delay)
            candidates = [image_candidate(page) for page in pages]
            candidates = [item for item in candidates if item and item["title"] not in seen]
            print(f"  Checked {len(titles)} random files; {len(candidates)} are usable raster images.")

            for candidate in candidates:
                if saved >= count:
                    break
                seen.add(candidate["title"])
                destination_stem = image_dir / f"image_{saved + 1:04d}"
                try:
                    destination, size = download_image(candidate, destination_stem)
                except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
                    print(f"  Skipped {candidate['title']}: {exc}")
                    continue

                saved += 1
                writer.writerow({
                    "filename": str(destination.relative_to(root)),
                    "title": candidate["title"],
                    "author": candidate["author"],
                    "credit": candidate["credit"],
                    "description": candidate["description"],
                    "license": candidate["license"],
                    "license_url": candidate["license_url"],
                    "file_page_url": candidate["page_url"],
                    "downloaded_from_url": candidate["download_url"],
                })
                manifest.flush()
                print(f"  [{saved}/{count}] {destination.name} ({size / 1024:.0f} KB)", flush=True)

    (root / "DATASET_README.txt").write_text(
        "Ponyo random image benchmark sample\\n"
        "====================================\\n"
        "This is an uncurated random sample of raster files from Wikimedia Commons.\\n"
        "It is not balanced or labelled by genre.\\n"
        "licenses.csv records the available author, license, and source-page metadata.\\n"
        "Review each original Commons file page before redistribution or publication.\\n"
        "Keep this benchmark sample separate from any model-training dataset.\\n",
        encoding="utf-8",
    )
    print(f"\\nFinished: {saved}/{count} images in {image_dir}")
    print(f"Attribution manifest: {manifest_path}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download random raster images from Wikimedia Commons for Ponyo benchmarking."
    )
    parser.add_argument("dataset", nargs="?", type=Path, default=Path("random_dataset"))
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--delay", type=float, default=0.15)
    parser.add_argument("--max-rounds", type=int, default=40)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be at least 1")
    if args.delay < 0.1:
        parser.error("--delay must be at least 0.1 seconds")
    if args.max_rounds < 1:
        parser.error("--max-rounds must be at least 1")
    try:
        saved = populate_dataset(args.dataset, args.count, args.delay, args.max_rounds)
    except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as exc:
        print(f"Download stopped: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if saved == 0:
        raise SystemExit("No images downloaded. Check internet access and retry.")
    if saved < args.count:
        print(f"Reached the round limit; {args.count - saved} image(s) are still missing.")


if __name__ == "__main__":
    main()
