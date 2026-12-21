# Ponyo

Ponyo is a lossless image codec with a trainable causal predictor and a desktop app for comparing compression methods. It is an independent research codec; do not assume it beats established codecs until benchmarked on held-out images.

## Desktop app

The app accepts an image by drag-and-drop or file picker. It writes all result files to a comparison folder beside the source image (or to a folder you choose), then shows output size and percentage saved relative to the uncompressed decoded pixel buffer. Every codec receives the same normalized RGB/RGBA pixels.

Methods included:
- Ponyo (lossless; uses the locally installed trained model when present)
- Optimized PNG (lossless)
- WebP Lossless (lossless)
- TIFF LZW (lossless)
- JPEG XL at distance 0 (lossless)
- WebP quality 85 (lossy)
- JPEG XL at distance 1.0 (lossy)
- JPEG quality 85 (lossy)

A positive percentage means the result is smaller than the uncompressed pixel buffer. A negative percentage means it is larger. The baseline is width × height × channels bytes, not the size of an input JPEG or PNG container. Lossy formats can alter image pixels; compare the labels, not just the percentages. Ponyo supports RGB/RGBA still images. Animated formats are not supported.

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

## Browser camera demo

Ponyo also includes a responsive browser interface. It can use a laptop webcam or a phone's front/rear camera, capture a still frame, and show a codec comparison table with output sizes, size change versus raw pixels, encode time, and downloadable outputs. An image picker is available as a fallback.

Install and launch from the repository root:

```bash
python -m pip install -e ".[web]"
ponyo-web
```

Open http://127.0.0.1:8765 and press **Enable camera**. Allow the browser permission, then choose **Capture & compare**. The browser exports the captured video frame as PNG; this is a lossless PNG representation of the browser's decoded camera frame, not a sensor RAW/DNG capture. Image uploads are also decoded and normalized to RGB/RGBA pixels before encoding.

For a phone to access the app running on another computer, bind it to the local network and provide a trusted HTTPS certificate:

```bash
ponyo-web --host 0.0.0.0 --port 8765 --ssl-certfile cert.pem --ssl-keyfile key.pem
```

Open the computer's HTTPS address on the phone. Browser camera permission generally requires HTTPS (except localhost). Do not expose this unauthenticated development server to the public internet; use it only on a trusted network.

**Fair comparison rule:** the benchmark reference is width × height × channels bytes for the decoded RGB/RGBA frame. Every codec receives one normalized PNG containing those exact pixels. This avoids comparing a new lossless file against an already-compressed JPEG input. Lossless methods preserve the pixels; lossy methods are reported separately and may change them. JPEG XL rows are marked unavailable when `cjxl` is not installed.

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

### Fast uncurated sample (recommended first)

To stop spending time searching genre-specific categories, download a random sample of raster files from Wikimedia Commons:

```bash
python scripts/download_random_images.py ./random_dataset --count 300
```

This uses Commons' random-file API, accepts decodable JPEG/PNG/WebP thumbnails at least 256 px in each dimension, and stores them in `random_dataset/random_images/`. It does not pretend the sample is genre-balanced. The script prints progress as each batch is checked and each image is saved. It records available author, license, and source-page metadata in `licenses.csv`; check the original Commons pages before redistribution or publication. Keep this test sample separate from model-training data.

For Windows PowerShell:

```powershell
git pull origin main
python .\\scripts\\download_random_images.py D:\\Ponyo\\random_dataset --count 300
```

Then evaluate the random sample:

```powershell
python .\\scripts\\evaluate_genres.py D:\\Ponyo\\random_dataset --output D:\\Ponyo\\random_benchmark
```

The CSV summary will identify the input folder as `random_images`; it is an uncurated sample, not a genre-specific result.

### Optional: genre-balanced dataset

The slower category downloader remains available when separate genre folders are required:

```bash
python scripts/download_test_images.py ./test_images --per-genre 30
```

It enumerates Wikimedia Commons categories and accepts only metadata labelled CC0, Public Domain, CC BY, or CC BY-SA. It downloads thumbnails up to 1600 pixels wide and writes the author, credit, license URL, and Commons source page to `licenses.csv`. Category traversal may take longer and some folders may remain underfilled. The Commons metadata is supplied by uploaders; review each original source page before redistribution or commercial use.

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

## Hybrid codec v3

Version 3 keeps the learned causal predictor and adds two alternative lossless
coding paths. Ponyo evaluates the complete encoded candidates and stores the
smaller one:

- **Predictive path:** reversible YCoCg-R plus the existing optional trained
  9-32-3 integer MLP predictor. The residual stream is encoded with whichever
  is smaller: Ponyo's adaptive arithmetic coder or DEFLATE.
- **Palette path:** for images up to one million pixels with at most 256
  distinct RGB/RGBA colours, pixels are represented as 8-bit palette indexes.
  This candidate is selected only when its complete file (including metadata)
  is smaller than the predictive candidate.
- **DEFLATE:** uses LZ77-style backward references and Huffman coding through
  Python's native zlib implementation. This borrows general techniques also
  found in lossless image codecs; it is not an implementation of WebP's VP8L
  bitstream or colour-cache format.

The trained predictor still runs in the predictive candidate and its fixed-point
weights are embedded when that candidate wins. Palette mode is deliberately
non-ML because exact palette indexes are more efficient for low-colour images.
All modes are lossless and verified by the stored SHA-256 pixel digest. Ponyo
continues to read version 1 and 2 files; new files use version 3.

The benchmark reference remains the same: width × height × channels bytes for
the original decoded RGB/RGBA pixel buffer. Do not change the baseline to an
already-compressed JPEG/PNG input. These additions are expected to improve
Ponyo's own encoding on some image classes, but they are not evidence that
Ponyo beats WebP; that must be established with held-out benchmarks.

## Format and integrity

The versioned `.ponyo` container stores dimensions, color mode, reversible YCoCg-R transform metadata, predictor symbols, residual data encoded with arithmetic coding or DEFLATE, optional embedded learned-model weights, and a SHA-256 digest of the original pixel array. Version 3 also supports exact palette-index coding. The decoder verifies the digest after reconstruction.

## Development

```bash
pip install -e '.[dev]'
pytest
ruff check src tests scripts
```

MIT License.
