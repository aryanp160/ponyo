# Ponyo

Ponyo is a local lossless image-compression app with experimental native predictors and a desktop/browser comparison lab. It automatically chooses the smallest available complete candidate. The current build also includes an explicitly identified **libwebp compatibility backend**: when selected, a file named `.ponyo` contains a native lossless WebP bitstream and decodes through Ponyo. This gives Ponyo a WebP-class fallback, but it is **not an independent Ponyo compression win over WebP**. The native predictive, image-trained, and palette candidates remain available for research and benchmarking.

## Desktop app

The app accepts an image by drag-and-drop or file picker. It writes all result files to a comparison folder beside the source image (or to a folder you choose), then shows output size and percentage saved relative to the uncompressed decoded pixel buffer. Every codec receives the same normalized RGB/RGBA pixels.

Methods included:
- Ponyo (lossless; selects the smallest complete candidate among its native predictive, image-trained, palette, and WebP-compatible paths)
- Ponyo's WebP compatibility path (Pillow/libwebp; stores the native WebP lossless bitstream under a `.ponyo` filename, so it ties WebP rather than claiming to beat it)
- Ponyo adaptive baseline and Ponyo image-trained predictor (diagnostic rows shown when an image-specific model is available)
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

### Enable JPEG XL comparisons

Ponyo uses the official `cjxl` encoder and `djxl` decoder command-line tools.
Install them and ensure both executables are on `PATH` before starting Ponyo.

- **Windows:** download the Windows binaries from the [official libjxl releases](https://github.com/libjxl/libjxl/releases/latest), extract them, and add the folder containing `cjxl.exe` and `djxl.exe` to your user `PATH`. Open a new terminal and verify with `cjxl --version` and `djxl --version`.
- **Ubuntu/Debian:** `sudo apt install libjxl-tools`.
- **macOS:** `brew install jpeg-xl`.

If the app was already running while you changed `PATH`, close and restart it. The comparison reports JPEG XL as unavailable when these tools cannot be found.

## Browser camera demo

Ponyo also includes a responsive browser interface. It can use a laptop webcam or a phone's front/rear camera, capture a still frame, and automatically run the full workflow: first train an image-adaptive predictor using every pixel in that one frame, then compare Ponyo's smallest complete candidate, its untrained adaptive baseline, its forced image-trained candidate, and established codecs. Training, encoding, and decoding times are reported separately. An image picker follows the identical train-then-compare workflow.

Install and launch from the repository root:

```bash
python -m pip install -e ".[web,ml]"
ponyo-web
```

Open http://127.0.0.1:8765 and press **Enable camera**. Allow browser permission, then choose **Capture · train · compare**. Ponyo trains on every pixel in the captured frame first; the results comparison starts only after training finishes. Choosing an uploaded image performs the same automatic sequence. The browser exports the captured video frame as PNG; this is a lossless PNG representation of the browser's decoded camera frame, not a sensor RAW/DNG capture. Image uploads are also decoded and normalized to RGB/RGBA pixels before training and encoding. PyTorch is needed for this automatic training workflow.

For a phone to access the app running on another computer, bind it to the local network and provide a trusted HTTPS certificate:

```bash
ponyo-web --host 0.0.0.0 --port 8765 --ssl-certfile cert.pem --ssl-keyfile key.pem
```

Open the computer's HTTPS address on the phone. Browser camera permission generally requires HTTPS (except localhost). Do not expose this unauthenticated development server to the public internet; use it only on a trusted network.

**Fair comparison rule:** the benchmark reference is width × height × channels bytes for the decoded RGB/RGBA frame. Every codec receives one normalized PNG containing those exact pixels. This avoids comparing a new lossless file against an already-compressed JPEG input. Lossless methods preserve the pixels; lossy methods are reported separately and may change them. JPEG XL rows are marked unavailable when `cjxl` is not installed.

## Train the predictor on one image

Ponyo now uses **single-image adaptive training**. Give the trainer one captured
or uploaded image file, not a folder of hundreds of images. It trains on every
pixel in that image and exports one fixed-point 12-32-3 model.

Install PyTorch and train from the repository root:

```powershell
python -m pip install -e ".[ml]"
python .\\scripts\\train_model.py "D:\\path\\to\\captured-frame.png" --epochs 10 --device auto
New-Item -ItemType Directory -Force "$HOME\\.ponyo" | Out-Null
Copy-Item ".\\artifacts\\model.json" "$HOME\\.ponyo\\model.json" -Force
```

On an Apple-silicon Mac, `--device auto` selects MPS when available. The
trainer accepts one still image, transforms it to YCoCg-R, and uses every pixel
as one training sample. It does not load a training folder, sample image patches,
or hold back a separate image-validation set: this is intentional image-specific
adaptation, so the model can overfit the source image.

### How four-neighbour prediction stays lossless

A normal left-to-right decoder cannot use down and right pixels because they
have not been reconstructed yet. Ponyo v4 therefore uses a deterministic
two-pass checkerboard scan:

1. Even-parity pixels are encoded first using four already-reconstructed
   same-parity causal context positions.
2. Odd-parity pixels are encoded second. Their actual up, down, left and right
   neighbours are all even-parity pixels and are already decoded.

The single 12-input neural predictor is trained on every pixel with the exact
context that the decoder will have for that pixel. New v2 single-image models
use seed references from prior rows only, enabling vectorized row-wise integer
inference. Earlier v1 single-image models retain their original context offsets
and remain supported. The model's quantized weights
are embedded in the `.ponyo` file, so decompression does not need PyTorch or the
separate training checkpoint. All inference uses deterministic integer
arithmetic and is verified by the pixel SHA-256 digest.

The browser pipeline passes the freshly trained model directly into the
comparison; no manual model copy is needed. Results include the automatically
selected smallest Ponyo file, the forced untrained adaptive baseline, and
the forced image-trained predictor. This keeps the effect of training visible
even when the trained candidate loses. Normal `encode_image` calls choose
the smallest complete candidate, including its header. `force_coding_mode`
exists only for controlled diagnostics.

Training on one image is not automatically better compression. The model adds
header bytes and may overfit; compare the final `.ponyo` file size and time
against the untrained encoder on the same image.

## Benchmark images (evaluation only)

The image collections below are for held-out codec evaluation, **not model
training**. Ponyo's trainer takes one image at a time; keep evaluation images
separate so the reported benchmark is not just the model's own training image.

### Genre coverage benchmark

Build a separate test folder with one subfolder per genre. Use these only to measure how an image-adapted model performs on images other than the one it was trained on.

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

After installing the JPEG XL tools using the instructions above, run:

```bash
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

## Hybrid codec v5

Version 5 evaluates complete encoded candidates, including their container
headers, and stores the smallest. Its image-trained checkerboard path compares
adaptive Rice residual coding against the existing byte-stream DEFLATE/arithmetic
candidate. Version 5 is used so older v4 decoders reject the new Rice stream
rather than misinterpreting it; the new decoder continues to read v1–v4 files.

- **Predictive path:** reversible YCoCg-R plus the existing optional trained
  9-32-3 integer MLP predictor. The residual stream is encoded with whichever
  is smaller: Ponyo's adaptive arithmetic coder or DEFLATE.
- **Palette path:** for images up to one million pixels with at most 256
  distinct RGB/RGBA colours, pixels are represented as 8-bit palette indexes.
  This candidate is evaluated even when an image-trained model is supplied.
- **DEFLATE:** uses LZ77-style backward references and Huffman coding through
  Python's native zlib implementation. This borrows general techniques also
  found in lossless image codecs; it is not an implementation of WebP's VP8L
  bitstream or colour-cache format.

The image-trained candidate embeds its fixed-point model. Palette mode is
deliberately non-ML because exact palette indexes are more efficient for
low-colour images. All modes are lossless and verified by the stored SHA-256
pixel digest. Ponyo continues to read legacy container versions 1–4, including the original
v4 single-image model format; new containers use version 5 with the new
model-format identifier and Rice stream marker.

The benchmark reference remains the same: width × height × channels bytes for
the original decoded RGB/RGBA pixel buffer. Do not change the baseline to an
already-compressed JPEG/PNG input. These additions are expected to improve
Ponyo's own encoding on some image classes, but they are not evidence that
Ponyo beats WebP; that must be established with held-out benchmarks.

## Format and integrity

The versioned `.ponyo` container stores dimensions, color mode, reversible YCoCg-R transform metadata, predictor symbols, residual data encoded with adaptive Rice coding, arithmetic coding, or DEFLATE, optional embedded learned-model weights, and a SHA-256 digest of the original pixel array. Version 3 and later support exact palette-index coding. The decoder verifies the digest after reconstruction.

## Development

```bash
pip install -e '.[dev]'
pytest
ruff check src tests scripts
```

MIT License.
