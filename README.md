# Visual Anomaly Detection — PyTorch Autoencoder

Unsupervised surface defect detection using a convolutional autoencoder trained
exclusively on defect-free images. When a defective sample is passed through the
trained model, the damaged region can't be reconstructed accurately, and the
per-pixel error map naturally highlights exactly where the defect sits.

The key advantage of this approach is that it requires **no defect labels** during
training — only a clean set of normal images, which are abundant in most
manufacturing or quality control settings.

---

## How it works

```
Input image (128×128)
        │
   ┌────▼────────────────────────────┐
   │           Encoder               │
   │  Conv(64)   → 64×64            │
   │  Conv(128)  → 32×32            │
   │  Conv(256)  → 16×16            │
   │  Conv(512)  →  8×8             │
   └────────────────────────────────┘
        │  bottleneck: 512×8×8
   ┌────▼────────────────────────────┐
   │           Decoder               │
   │  ConvT(256) → 16×16            │
   │  ConvT(128) → 32×32            │
   │  ConvT(64)  → 64×64            │
   │  ConvT(3)   → 128×128 +Sigmoid │
   └────────────────────────────────┘
        │
   Per-pixel MSE  →  Anomaly score + Heatmap
```

Training loss is plain MSE between input and reconstruction. At inference, the
image-level anomaly score is the mean of the spatial error map. A threshold
(computed from a validation set of normal images) converts the score to a
binary normal/defect label.

---

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Tested on Python 3.10+. GPU training is recommended but the model is small
enough to train on CPU for synthetic/small datasets.

---

## Quick start

**Step 1 — generate a synthetic dataset** (skip if you have real images)

```bash
python scripts/generate_sample_data.py --train-size 500 --test-normal 80 --test-defect 80
```

This creates `data/train/good/`, `data/test/good/`, and `data/test/defect/` with
synthetic texture images. Defects are either scratches or dark/bright blobs.

**Step 2 — train**

```bash
python scripts/train.py
```

Checkpoints are written to `checkpoints/`. Training stops early if validation
loss stops improving.

**Step 3 — evaluate**

```bash
python scripts/evaluate.py --save-examples
```

Prints AUROC, average precision, and F1 at the best threshold. With
`--save-examples` it also writes side-by-side comparisons (original |
reconstruction | heatmap) to `outputs/eval/`.

**Step 4 — run the API**

```bash
uvicorn api.main:app --reload
```

The server starts on `http://localhost:8000`. Interactive docs at
`http://localhost:8000/docs`.

---

## Dataset format

The loader follows the same directory layout used by MVTec AD, so you can
drop in any MVTec category without changing any code:

```
data/
├── train/
│   └── good/           ← only defect-free images here
└── test/
    ├── good/           ← normal test images
    └── defect/         ← anomalous images (any subdir name except 'good')
```

Multiple defect-type subdirs under `test/` work fine — they all get label 1.

---

## API reference

### `POST /detect`

Upload an image and receive an anomaly score and a heatmap overlay.

**Request:** `multipart/form-data`, field name `file`

**Response:**
```json
{
  "anomaly_score": 0.00521,
  "is_anomaly": true,
  "threshold": 0.00310,
  "heatmap_base64": "<base64-encoded PNG>",
  "message": "anomaly detected"
}
```

`is_anomaly` is `null` when no threshold has been configured — the raw score
is still returned and you can threshold it yourself.

### `GET /health`

```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cuda",
  "threshold_set": false
}
```

---

## Configuration

All hyperparameters live in `config/config.yaml`. The most commonly changed ones:

| Key | Default | Description |
|-----|---------|-------------|
| `model.image_size` | 128 | All images are resized to this before training |
| `model.base_filters` | 64 | Width multiplier — reduce to 32 for faster training |
| `training.epochs` | 100 | Max epochs; early stopping usually kicks in earlier |
| `training.batch_size` | 32 | Reduce if running out of GPU memory |
| `training.learning_rate` | 2e-4 | Adam LR |
| `inference.percentile` | 95 | Which percentile of val errors becomes the threshold |

---

## Running tests

```bash
pip install pytest
pytest tests/ -v
```

The model tests are fast (no GPU needed, uses `base_filters=16`). The API
tests spin up a `TestClient` and verify endpoint contracts without a real
checkpoint.

---

## Project layout

```
├── api/                  FastAPI app and Pydantic schemas
├── config/               config.yaml
├── scripts/
│   ├── generate_sample_data.py
│   ├── train.py
│   └── evaluate.py
├── src/
│   ├── data/             Dataset loaders
│   ├── inference/        AnomalyDetector wrapper
│   ├── models/           Autoencoder architecture
│   ├── training/         Training loop, early stopping
│   └── utils/            Metrics, visualization helpers
└── tests/
```

---

## Extending this

- **Pretrained backbone** — swap the encoder for a frozen ResNet and attach a
  lightweight decoder. Reconstruction quality goes up significantly, especially
  on complex textures.
- **Patch-level AUROC** — evaluate at the pixel or patch level using anomaly
  ground-truth masks (MVTec provides these) for a more fine-grained benchmark.
- **Normalizing flows** — replacing the decoder with a flow model on encoder
  features gives sharper anomaly localization at the cost of higher training
  complexity.
