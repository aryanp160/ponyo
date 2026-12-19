"""Populate a genre-balanced local test set from Wikimedia Commons.

Downloads raster thumbnails (up to 1600 px wide) and records author, license,
source page, and download URL in licenses.csv. Only accepts CC0, public-domain,
CC BY, and CC BY-SA metadata; skips NC/ND and unknown license labels.

Example:
  python scripts/download_test_images.py D:/Ponyo/test_images --per-genre 30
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
    "PonyoGenreDataset/1.0 "
    "(https://github.com/aryanp160/ponyo; local compression research)"
)
MAX_IMAGE_BYTES = 20 * 1024 * 1024
THUMBNAIL_WIDTH = 1600
SUPPORTED_MIME = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


# Direct category browsing avoids the CirrusSearch backend that was overloaded.
CATEGORY_CANDIDATES: dict[str, tuple[str, ...]] = {
    "transport": (
        "Category:Photographs of vehicles", "Category:Cars", "Category:Trains",
        "Category:Aircraft", "Category:Ships", "Category:Motorcycles",
    ),
    "portraits": (
        "Category:Portrait photography", "Category:Portrait photographs",
    ),
    "scenery": (
        "Category:Landscape photography", "Category:Landscape",
        "Category:Photographs of landscapes",
    ),
    "food": (
        "Category:Food photography", "Category:Photographs of food", "Category:Food",
    ),
    "architecture": (
        "Category:Architecture", "Category:Buildings", "Category:Bridges",
        "Category:Interiors",
    ),
    "animals": (
        "Category:Animal photography", "Category:Photographs of animals",
        "Category:Birds", "Category:Mammals",
    ),
    "products": (
        "Category:Product photography", "Category:Products",
        "Category:Consumer goods",
    ),
    "text_screenshots": (
        "Category:Diagrams", "Category:Charts", "Category:Maps",
        "Category:Computer screenshots",
    ),
    "night_low_light": (
        "Category:Night photography", "Category:Night scenes",
        "Category:Cities at night", "Category:Night skies",
    ),
    "mixed_everyday": (
        "Category:Street photography", "Category:Everyday life",
        "Category:Markets", "Category:Public squares",
    ),
}

GENRES: dict[str, tuple[str, ...]] = {
    "transport": (
        "cars automobiles road vehicle photography",
        "train railway locomotive photography",
        "aircraft airplane aviation photography",
        "ship boat ferry harbour photography",
    ),
    "portraits": (
        "photographic portrait people face",
        "human portrait photography outdoor",
        "group portrait photograph",
        "portrait photograph studio",
    ),
    "scenery": (
        "landscape mountain lake photography",
        "forest waterfall nature landscape photograph",
        "coast sea beach landscape photography",
        "desert valley countryside landscape",
    ),
    "food": (
        "food photography plated meal",
        "fruit vegetables food market photography",
        "bread pastry dessert food photograph",
        "cooking ingredients dish photography",
    ),
    "architecture": (
        "modern architecture building exterior photography",
        "historic building facade architecture photograph",
        "architecture interior room photography",
        "bridge tower skyscraper architecture photography",
    ),
    "animals": (
        "wildlife animal photography",
        "bird wildlife closeup photograph",
        "dog cat pet photography",
        "mammal animal nature photograph",
    ),
    "products": (
        "product photography electronics camera",
        "consumer product studio photography",
        "household object product photograph",
        "packaging bottle product photography",
    ),
    "text_screenshots": (
        "computer screenshot software interface",
        "computer generated chart graph diagram",
        "technical diagram infographic",
        "map chart data visualization",
    ),
    "night_low_light": (
        "night city street photography",
        "night landscape low light photography",
        "night building illumination photograph",
        "dark indoor low light photography",
    ),
    "mixed_everyday": (
        "street photography everyday life",
        "market crowd public square photography",
        "people urban street scene photograph",
        "everyday life documentary photography",
    ),
}


def clean_text(value: object) -> str:
    text = str(value or "")
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]*>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def metadata_value(metadata: dict[str, Any], key: str) -> str:
    item = metadata.get(key, {})
    if isinstance(item, dict):
        return clean_text(item.get("value", ""))
    return clean_text(item)


def allowed_license(short_name: str, license_url: str) -> bool:
    """Accept common reusable licenses; reject NC/ND and unclear metadata."""
    label = short_name.strip().lower()
    url = license_url.strip().lower()
    if not label:
        return False
    if any(token in label for token in ("noncommercial", "non-commercial", "no derivatives")):
        return False
    if re.search(r"\bcc\s*by\s*[- ]?nc\b|\bcc\s*by\s*[- ]?nd\b", label):
        return False
    if "public domain" in label or label in {"pd", "public domain mark"}:
        return True
    if label == "cc0" or label.startswith("cc0 "):
        return True
    if re.match(r"^cc\s*by(?:-sa|\s+sa)?\s+\d", label):
        return "creativecommons.org/licenses/" in url
    return False


def request_json(params: dict[str, str], delay: float) -> dict[str, Any]:
    url = API_URL + "?" + urlencode(params)
    request = Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                payload = response.read()
            break
        except HTTPError as exc:
            last_error = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            time.sleep(delay * (2 ** (attempt + 1)))
        except URLError as exc:
            last_error = exc
            if attempt == 3:
                raise
            time.sleep(delay * (2 ** (attempt + 1)))
    else:
        if last_error:
            raise last_error
        raise RuntimeError("Wikimedia API request failed without a response")
    time.sleep(delay)
    decoded = json.loads(payload.decode("utf-8"))
    if "error" in decoded:
        raise RuntimeError(f"Wikimedia API error: {decoded['error']}")
    return decoded


def search_pages(search_term: str, delay: float) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": search_term,
        "gsrnamespace": "6",
        "gsrlimit": "50",
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "iiurlwidth": str(THUMBNAIL_WIDTH),
        "format": "json",
        "formatversion": "2",
    }
    result = request_json(params, delay)
    pages = result.get("query", {}).get("pages", [])
    if isinstance(pages, dict):
        return list(pages.values())
    return pages if isinstance(pages, list) else []



def _category_member_titles(category_title: str, delay: float) -> tuple[list[str], list[str]]:
    """Return direct file and subcategory titles using list=categorymembers."""
    files: list[str] = []
    subcategories: list[str] = []
    continuation: str | None = None
    for _ in range(5):
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category_title,
            "cmtype": "file|subcat",
            "cmlimit": "100",
            "format": "json",
            "formatversion": "2",
        }
        if continuation:
            params["cmcontinue"] = continuation
        result = request_json(params, delay)
        members = result.get("query", {}).get("categorymembers", [])
        if isinstance(members, dict):
            members = members.get("cm", [])
        for member in members:
            title = str(member.get("title", ""))
            if title.startswith("File:"):
                files.append(title)
            elif title.startswith("Category:"):
                subcategories.append(title)
        continuation = result.get("continue", {}).get("cmcontinue")
        if not continuation:
            break
    return files, subcategories


def _image_info_pages(file_titles: list[str], delay: float) -> list[dict[str, Any]]:
    """Fetch metadata in small batches; retry a failed batch file-by-file."""
    pages: list[dict[str, Any]] = []
    for offset in range(0, len(file_titles), 8):
        batch = file_titles[offset : offset + 8]
        params = {
            "action": "query",
            "titles": "|".join(batch),
            "prop": "imageinfo",
            "iiprop": "url|extmetadata",
            "iiurlwidth": str(THUMBNAIL_WIDTH),
            "format": "json",
            "formatversion": "2",
        }
        try:
            result = request_json(params, delay)
            found = result.get("query", {}).get("pages", [])
            if isinstance(found, dict):
                found = list(found.values())
            pages.extend(found if isinstance(found, list) else [])
        except (HTTPError, URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as batch_error:
            # One invalid SVG or unusual file can break thumbnail normalization for a
            # whole batch. Isolate each file so valid neighbouring files still work.
            print(f"  Metadata batch skipped ({len(batch)} files): {batch_error}")
            for title in batch:
                single_params = dict(params)
                single_params["titles"] = title
                try:
                    result = request_json(single_params, delay)
                    found = result.get("query", {}).get("pages", [])
                    if isinstance(found, dict):
                        found = list(found.values())
                    pages.extend(found if isinstance(found, list) else [])
                except (HTTPError, URLError, TimeoutError, RuntimeError, json.JSONDecodeError):
                    continue
    return pages


def category_pages(category_title: str, delay: float) -> list[dict[str, Any]]:
    """Walk a bounded category tree, then fetch file metadata independently."""
    pending: list[tuple[str, int]] = [(category_title, 0)]
    visited: set[str] = set()
    file_titles: list[str] = []
    seen_files: set[str] = set()
    max_categories = 24
    max_files = 180
    while pending and len(visited) < max_categories and len(file_titles) < max_files:
        current, depth = pending.pop(0)
        if current in visited:
            continue
        visited.add(current)
        try:
            files, subcategories = _category_member_titles(current, delay)
        except (HTTPError, URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
            print(f"  Category unavailable ({current}): {exc}")
            continue
        print(
            f"  Browsed {current}: {len(files)} direct files, "
            f"{len(subcategories)} subcategories"
        )
        for title in files:
            if title not in seen_files:
                seen_files.add(title)
                file_titles.append(title)
                if len(file_titles) >= max_files:
                    break
        if depth < 2:
            for subcategory in subcategories:
                if subcategory not in visited and len(visited) + len(pending) < max_categories:
                    pending.append((subcategory, depth + 1))
    return _image_info_pages(file_titles, delay)


def image_candidate(page: dict[str, Any]) -> dict[str, str] | None:
    infos = page.get("imageinfo") or []
    if not infos:
        return None
    info = infos[0]
    mime = str(info.get("mime", "")).lower()
    extension = SUPPORTED_MIME.get(mime)
    if extension is None:
        return None
    metadata = info.get("extmetadata") or {}
    license_name = metadata_value(metadata, "LicenseShortName")
    license_url = metadata_value(metadata, "LicenseUrl")
    if not allowed_license(license_name, license_url):
        return None
    download_url = info.get("thumburl") or info.get("url")
    if not download_url:
        return None
    return {
        "title": clean_text(page.get("title", "")),
        "author": metadata_value(metadata, "Artist"),
        "credit": metadata_value(metadata, "Credit"),
        "description": metadata_value(metadata, "ImageDescription"),
        "license": license_name,
        "license_url": license_url,
        "page_url": str(info.get("descriptionurl", "")),
        "source_url": str(info.get("url", "")),
        "download_url": str(download_url),
        "extension": extension,
    }


def download_image(candidate: dict[str, str], destination: Path) -> int:
    request = Request(candidate["download_url"], headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        data = response.read(MAX_IMAGE_BYTES + 1)
    if not data:
        raise ValueError("empty image response")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image exceeds 20 MiB download limit")
    with Image.open(io.BytesIO(data)) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("animated image")
        if image.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError(f"unsupported thumbnail format: {image.format}")
        image.verify()
    destination.write_bytes(data)
    return len(data)


def load_existing_manifest(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            return {
                row.get("title", "")
                for row in csv.DictReader(handle)
                if row.get("title")
            }
    except OSError:
        return set()


def populate_dataset(
    root: Path,
    per_genre: int = 30,
    delay: float = 0.25,
    use_text_search_fallback: bool = False,
) -> dict[str, int]:
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "licenses.csv"
    existing_titles = load_existing_manifest(manifest_path)
    manifest_exists = manifest_path.exists()
    counts: dict[str, int] = {}
    seen_titles = set(existing_titles)

    fields = [
        "genre", "filename", "title", "author", "credit", "description",
        "license", "license_url", "file_page_url", "original_file_url",
        "downloaded_from_url",
    ]
    mode = "a" if manifest_exists else "w"
    with manifest_path.open(mode, newline="", encoding="utf-8") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=fields)
        if not manifest_exists:
            writer.writeheader()

        for genre, search_terms in GENRES.items():
            folder = root / genre
            folder.mkdir(parents=True, exist_ok=True)
            existing_files = [
                path for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in set(SUPPORTED_MIME.values())
            ]
            count = len(existing_files)
            if count >= per_genre:
                counts[genre] = count
                print(f"[{genre}] already has {count}; keeping existing files")
                continue

            print(f"\n[{genre}] looking for {per_genre - count} more images…")
            # First try direct category enumeration; unlike text search this does not
            # require the CirrusSearch index and is more resilient during overload.
            for category_title in CATEGORY_CANDIDATES.get(genre, ()):
                if count >= per_genre:
                    break
                try:
                    pages = category_pages(category_title, delay)
                except (HTTPError, URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
                    print(f"  Category unavailable ({category_title}): {exc}")
                    continue

                for page in pages:
                    if count >= per_genre:
                        break
                    candidate = image_candidate(page)
                    if candidate is None:
                        continue
                    title = candidate["title"]
                    if not title or title in seen_titles:
                        continue
                    filename = f"{count + 1:03d}{candidate['extension']}"
                    destination = folder / filename
                    try:
                        size = download_image(candidate, destination)
                    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
                        print(f"  Skipping {title}: {exc}")
                        continue
                    time.sleep(delay)
                    seen_titles.add(title)
                    count += 1
                    writer.writerow({
                        "genre": genre,
                        "filename": str(destination.relative_to(root)),
                        "title": title,
                        "author": candidate["author"],
                        "credit": candidate["credit"],
                        "description": candidate["description"],
                        "license": candidate["license"],
                        "license_url": candidate["license_url"],
                        "file_page_url": candidate["page_url"],
                        "original_file_url": candidate["source_url"],
                        "downloaded_from_url": candidate["download_url"],
                    })
                    manifest.flush()
                    print(f"  {count:02d}/{per_genre} {filename} ({size / 1024:.0f} KB)")

            # Optional CirrusSearch fallback; disabled by default because it may be overloaded.
            for term in (search_terms if use_text_search_fallback else ()):
                if count >= per_genre:
                    break
                try:
                    pages = search_pages(term, delay)
                except (HTTPError, URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
                    print(f"  Search failed for '{term}': {exc}")
                    continue

                for page in pages:
                    if count >= per_genre:
                        break
                    candidate = image_candidate(page)
                    if candidate is None:
                        continue
                    title = candidate["title"]
                    if not title or title in seen_titles:
                        continue
                    filename = f"{count + 1:03d}{candidate['extension']}"
                    destination = folder / filename
                    try:
                        size = download_image(candidate, destination)
                    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
                        print(f"  Skipping {title}: {exc}")
                        continue
                    time.sleep(delay)
                    seen_titles.add(title)
                    count += 1
                    writer.writerow({
                        "genre": genre,
                        "filename": str(destination.relative_to(root)),
                        "title": title,
                        "author": candidate["author"],
                        "credit": candidate["credit"],
                        "description": candidate["description"],
                        "license": candidate["license"],
                        "license_url": candidate["license_url"],
                        "file_page_url": candidate["page_url"],
                        "original_file_url": candidate["source_url"],
                        "downloaded_from_url": candidate["download_url"],
                    })
                    manifest.flush()
                    print(f"  {count:02d}/{per_genre} {filename} ({size / 1024:.0f} KB)")

            counts[genre] = count
            if count < per_genre:
                print(
                    f"  Only found {count} images. Re-run later or add more search terms; "
                    "the manifest and existing files are retained."
                )

    readme = root / "DATASET_README.txt"
    readme.write_text(
        "Ponyo genre benchmark sample set\n"
        "=================================\n"
        "Images were downloaded as Wikimedia Commons thumbnails up to 1600 px wide.\n"
        "licenses.csv records the listed author, license, license URL, and source page.\n"
        "Check each original Commons file page and license before redistribution or\n"
        "commercial use. Copyright, attribution, share-alike, personality, and other\n"
        "rights may apply. The downloader only filters based on Commons metadata.\n"
        "Keep this benchmark set separate from the model-training dataset.\n",
        encoding="utf-8",
    )

    print("\nDownload summary:")
    for genre, count in counts.items():
        print(f"  {genre:20s} {count:3d}/{per_genre}")
    print(f"\nAttribution manifest: {manifest_path}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fill Ponyo genre folders with openly licensed Wikimedia Commons images."
    )
    parser.add_argument(
        "dataset", nargs="?", type=Path, default=Path("test_images"),
        help="Root folder containing the genre folders (default: ./test_images)",
    )
    parser.add_argument("--per-genre", type=int, default=30)
    parser.add_argument("--delay", type=float, default=0.25)
    parser.add_argument(
        "--use-text-search-fallback",
        action="store_true",
        help="Also use Wikimedia text search for unfilled categories; may fail during search overload.",
    )
    args = parser.parse_args()
    if args.per_genre < 1 or args.per_genre > 100:
        parser.error("--per-genre must be between 1 and 100")
    if args.delay < 0.1:
        parser.error("--delay must be at least 0.1 seconds to avoid hammering Commons")
    try:
        counts = populate_dataset(
            args.dataset,
            args.per_genre,
            args.delay,
            use_text_search_fallback=args.use_text_search_fallback,
        )
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        print(f"Download stopped: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if not counts or all(value == 0 for value in counts.values()):
        raise SystemExit("No images downloaded. Check your internet connection and try again.")
    if any(value < args.per_genre for value in counts.values()):
        print("\nSome genres are short of the requested count. Existing downloads are kept.")
    else:
        print("\nAll genre folders reached their requested image count.")


if __name__ == "__main__":
    main()
