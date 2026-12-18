# Ponyo

Experimental CPU-first lossless image codec. Combines reversible YCoCg-R color transform, causal spatial prediction, adaptive per-sample predictor choice, residual entropy coding, versioned `.ponyo` container, CLI, tests, and optional PyTorch research tooling.

Research status: deterministic reference codec plus experimental learned-model tooling. No claim of beating JPEG XL without held-out benchmark evidence.

## Install
`python -m venv .venv` then `pip install -e '.[dev]'` (optional ML: `pip install -e '.[ml]'`). Python 3.11+.

## Use
`ponyo encode input.png output.ponyo`
`ponyo decode output.ponyo restored.png`
`ponyo verify output.ponyo --against input.png`
`ponyo inspect output.ponyo`
`ponyo benchmark ./images --output results.csv`

Supports RGB/RGBA pixel-exact encoding. The stream has magic/version/header, dimensions, mode, transform, predictor metadata, uncompressed stream length, and SHA-256 pixel digest. The optional neural module is not yet wired to the file format; a learned backend requires a synchronized deterministic integer coder.

## Evaluation
Compare PNG, WebP Lossless, JPEG-LS and JPEG XL on fixed train/validation/test splits. Report bits/pixel, ratio, encode/decode time, memory and exact reconstruction. Do not tune on test data.

MIT License.
