# Ponyo

Ponyo is a lossless image codec with a trainable causal predictor and a desktop app for comparing compression methods. It is an independent research codec; do not assume it beats established codecs until benchmarked on held-out images.

## Desktop app

The app accepts an image by drag-and-drop or file picker. It writes all result files to a comparison folder beside the source image (or to a folder you choose), then shows output size and percentage saved relative to the original.

Methods included:
- Ponyo (lossless; uses the locally installed trained model when present)
- Optimized PNG (lossless)
- WebP Lossless (lossless)
- TIFF LZW (lossless)
- JPEG XL at distance 0 (lossless)
- WebP quality 85 (lossy)
- JPEG XL at distance 1.0 (lossy)
- JPEG quality 85 (lossy)

A positive percentage means the result is smaller than the original. A negative percentage means it is larger. Lossy formats can alter image pixels; compare the labels, not just the percentages. Ponyo supports RGB/RGBA still images. Animated formats are not supported.

### macOS (Apple silicon / M-series)

Install Python 3.11 or newer. From the repository folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e '.[desktop,ml]'
ponyo-gui
```

For a Finder launcher, make the script executable once with `chmod +x scripts/run_ponyo_mac.command`, then double-click `scripts/run_ponyo_mac.command`. The first launch creates a virtual environment and installs the desktop dependencies.

### Windows / Linux

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -e '.[desktop]'
ponyo-gui
```

## Train the learned predictor

The M-series Mac can train with PyTorch's Apple Metal (MPS) backend. Install the ML extra, put training images in a folder, then run:

```bash
pip install -e '.[ml]'
python scripts/train_model.py /path/to/training-images --epochs 20 --device mps
mkdir -p ~/.ponyo
cp artifacts/model.json ~/.ponyo/model.json
```

Use `--device auto` to select MPS, CUDA, or CPU automatically. The script reserves image files for validation, samples causal 64x64 patches, trains a small 9-32-3 predictor, and exports fixed-point Q8.8 weights. The GUI and CLI automatically use `~/.ponyo/model.json` when it exists. Each encoded `.ponyo` file embeds the quantized weights, so its decoder does not need the separate training checkpoint.

The model predicts the current transformed pixel from already decoded left, upper, and upper-left pixels. The arithmetic is integer-only during compression and decompression. This keeps the predictor deterministic across machines. Training can improve prediction, but only measured file sizes on a separate test set can establish whether it improves compression.

## Training images and evaluation

Recommended sources:

1. **Open Images V7** — useful for category-balanced examples of vehicles, food, animals, products and many everyday objects. Its image metadata records the individual image license and author; verify attribution and licensing per file before use.
   https://storage.googleapis.com/openimages/web/factsfigures_v7.html
2. **DIV2K** — 800 high-resolution training images and a separate validation set. The dataset page says it is for academic research only and that copyright remains with the original image owners. Check those conditions before any commercial use. https://data.vision.ee.ethz.ch/cvl/DIV2K/
3. **CLIC** — image-compression challenge data. The 2027 task page describes a validation set released under the Unsplash License; it is a useful extra challenge set but is not a balanced genre dataset. Read the task page and terms before reuse. https://clic2027.compression.cc/tasks/
4. **COCO** — useful for varied everyday scenes, but the COCO terms say the consortium does not own the images; users must comply with the underlying Flickr terms. Review each image's license/attribution before reuse. https://cocodataset.org/dataset/termsofuse.htm

### Genre coverage benchmark

Build a separate test folder with one subfolder per genre. Do not put these test images in the training folder.

```text
test_images/
  transport/       # cars, bikes, buses, trains, aircraft, ships
  portraits/       # close-ups, groups, indoor and outdoor portraits
  scenery/         # mountains, forests, coastlines, skies, water
  food/            # plated meals, ingredients, textures
  architecture/    # building exteriors and interiors
  animals/         # pets, wildlife, birds
  products/        # packaging, electronics, household objects
  text_screenshots/ # screenshots, diagrams, charts, text-heavy images
  night_low_light/ # night scenes, dim interiors, high-ISO images
  mixed_everyday/  # street scenes, events, cluttered scenes
```

Aim for at least 25–30 different images per genre (roughly 250–300 images across ten genres), with similar counts per genre. Include varied resolutions and both PNG and JPEG inputs, but preserve the original source files and record their licenses.

To populate the folders automatically from Wikimedia Commons, run:

```bash
python scripts/download_test_images.py ./test_images --per-genre 30
```

The downloader first enumerates files directly from curated Wikimedia Commons categories using the category-members API, then falls back to text search for any remaining slots. This avoids relying only on the CirrusSearch backend. It accepts only metadata labelled CC0, Public Domain, CC BY, or CC BY-SA. It skips NC/ND and unclear licenses, downloads thumbnails up to 1600 pixels wide, and writes `licenses.csv` with the author, credit, license URL, and Commons source page. It retries temporary HTTP server/rate-limit errors and also writes `DATASET_README.txt`. The Commons metadata is supplied by uploaders; review the source page and license before redistribution or commercial use. Keep this benchmark set separate from model-training data. If a category cannot reach 30 results, the downloader keeps what it found; rerun it later or add more images manually.

For Windows PowerShell, update the clone and fill the D: drive test folder with:

```powershell
git pull
python .\\scripts\\download_test_images.py D:\\Ponyo\\test_images --per-genre 30
```

For a quick smoke run after download, pass `--limit-per-genre 2` to the evaluator; omit that option for the full suite.

Install JPEG XL and run:

```bash
brew install jpeg-xl
python scripts/evaluate_genres.py ./test_images --output ./artifacts/genre-evaluation
```

The evaluator produces `image-results.csv`, `genre-summary.csv`, and `dataset-summary.json`, plus the encoded files. The genre summary reports mean and median size reduction, output sizes, encode time, and how often each codec produces the smallest available lossless file. Ties share a win. JPEG XL results are marked unavailable if `cjxl` cannot be found.

For meaningful results, do not mix train/validation/test images. Keep the exact same originals for every codec. Report lossless and lossy methods separately: a lossy output being smaller does not mean it compressed the same pixels. Compare lossy methods at stated quality settings, and ideally evaluate visual quality separately (for example PSNR/SSIM or blinded visual review). The current report is a size/speed benchmark, not a perceptual-quality ranking.

## CLI

```bash
ponyo encode input.png output.ponyo
ponyo decode output.ponyo restored.png
ponyo verify output.ponyo --against input.png
ponyo inspect output.ponyo
ponyo benchmark ./images --output results.csv
```

## Format and integrity

The versioned `.ponyo` container stores dimensions, color mode, reversible YCoCg-R transform metadata, predictor symbols, adaptive arithmetic-coded residuals, embedded learned-model weights when used, and a SHA-256 digest of the original pixel array. The decoder verifies the digest after reconstruction.

## Development

```bash
pip install -e '.[dev]'
pytest
ruff check src tests scripts
```

MIT License.
