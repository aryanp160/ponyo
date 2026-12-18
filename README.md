# Ponyo

Ponyo is a lossless image codec with a trainable causal predictor and a desktop app for comparing compression methods. It is an independent research codec; do not assume it beats established codecs until benchmarked on held-out images.

## Desktop app

The app accepts an image by drag-and-drop or file picker. It writes all result files to a comparison folder beside the source image (or to a folder you choose), then shows output size and percentage saved relative to the original.

Methods included:
- Ponyo (lossless; uses the locally installed trained model when present)
- Optimized PNG (lossless)
- WebP Lossless (lossless)
- TIFF LZW (lossless)
- WebP quality 85 (lossy)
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

Use `--device auto` to select MPS, CUDA, or CPU automatically. The script reserves image files for validation, samples causal 64x64 patches, trains a small 9-64-64-3 predictor, and exports fixed-point Q8.8 weights. The GUI and CLI automatically use `~/.ponyo/model.json` when it exists. Each encoded `.ponyo` file embeds the quantized weights, so its decoder does not need the separate training checkpoint.

The model predicts the current transformed pixel from already decoded left, upper, and upper-left pixels. The arithmetic is integer-only during compression and decompression. This keeps the predictor deterministic across machines. Training can improve prediction, but only measured file sizes on a separate test set can establish whether it improves compression.

## Training images and evaluation

Recommended sources:

1. **DIV2K** — 800 high-resolution training images and a separate validation set. The dataset page says it is for academic research only and that copyright remains with the original image owners. Check those conditions before any commercial use. https://data.vision.ee.ethz.ch/cvl/DIV2K/
2. **CLIC** — image-compression challenge data. The 2027 task page describes a validation set released under the Unsplash License. Read the task page and dataset terms before reusing images. https://clic2027.compression.cc/tasks/
3. **COCO** — useful for varied everyday scenes, but the COCO terms say the consortium does not own the images; users must comply with the underlying Flickr terms. Review each image's license/attribution before reuse. https://cocodataset.org/dataset/termsofuse.htm

For a clean benchmark, keep training, validation, and test images separate. Prefer original PNG or other high-quality sources; already-compressed JPEGs can bias the comparison. Do not train on your final test set. Keep an attribution/license manifest for any images you use outside personal research.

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
