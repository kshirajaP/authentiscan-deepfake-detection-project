# AuthentiScan

**A web-based deepfake detection and media authenticity validation platform.**

AuthentiScan lets a user upload an image or video and get back, in one report:

1. **A deepfake verdict** from a CNN ensemble (fine-tuned **XceptionNet** + pretrained **MesoNet-4**).
2. **A Grad-CAM heatmap** showing which regions drove the prediction.
3. **Metadata analysis** (EXIF consistency checks).
4. **C2PA content-credential verification** using the official `c2pa-python` SDK.

The backend is a hardened Flask API (file-type and MIME checks, rate limiting, SHA-256 hashing, security headers, automatic deletion of uploads). The frontend is React + Vite + Tailwind.

> Capstone project at IARE. Authors: K. Praveena (guide), Sai Sudha Rohini Kshiraja Patri, Naga Sai Aasritha, K Sai Goutham.

---

## Table of contents

- [Quick start (TL;DR)](#quick-start-tldr)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Setup in detail](#setup-in-detail)
- [Running the app](#running-the-app)
- [API reference](#api-reference)
- [Training and evaluating XceptionNet](#training-and-evaluating-xceptionnet)
- [Results](#results)
- [What accuracy to expect in the live app](#what-accuracy-to-expect-in-the-live-app)
- [Known issues](#known-issues)
- [Troubleshooting](#troubleshooting)
- [Configuration](#configuration)
- [Limitations](#limitations)

---

## Quick start (TL;DR)

Prerequisites: **Python 3.10**, **Node.js 20.19+** (required by Vite 7), Git, and internet access on the first run (the ImageNet backbone is downloaded by `timm` once and then cached).

Commands below are for Windows. On macOS/Linux use `source venv/bin/activate` instead of `venv\Scripts\activate`, and `cp` instead of `copy`.

**Terminal 1 - backend**

```bash
cd backend
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# put the fine-tuned weights in place (NOT stored in git, see "Model weights" below)
copy path\to\xception_finetuned.pth models\pretrained\xception_finetuned.pth

python app.py
```

Wait for this line in the startup log:

```
✅ XceptionNet loaded (fine-tuned on deepfake data: xception_finetuned.pth)
```

The API is now at `http://127.0.0.1:5000`.

**Terminal 2 - frontend**

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**, drag in an image, and read the report.

---

## How it works

```
Upload (React, drag-and-drop)
   │
   ▼
Input validation & security layer  (extension, size, MIME-content check, rate limit, SHA-256)
   │
   ├──► C2PA credential check        (c2pa-python)
   ├──► Metadata / EXIF analysis
   │
   ▼
Deepfake detection engine
   ├── XceptionNet  (PyTorch / timm, fine-tuned, 224×224, ImageNet normalisation)
   └── MesoNet-4    (Keras, pretrained Meso4_DF weights, 256×256, [0,1] scaling)
          │
          ▼
   Weighted fusion:  p_fake = w_x · p_xception + w_m · p_mesonet
   │
   ▼
Grad-CAM on XceptionNet  →  Unified authenticity report  →  Scheduled secure deletion
```

- Images are classified directly. Videos are sampled (every 10th frame, `FRAME_SAMPLE_RATE` in `config.py`) and the verdict is a majority vote over frames.
- Class order everywhere is `[real, fake]` (label 0 = real, 1 = fake).
- Uploaded files and Grad-CAM outputs are deleted after `FILE_RETENTION_SECONDS` (default 24 h) by a background job.

---

## Project structure

```
authentiscan-deepfake-detection-project/
├── backend/
│   ├── app.py                      # Flask app and all API routes
│   ├── config.py                   # Settings (env-var overridable)
│   ├── requirements.txt
│   ├── download_pretrained_models.py   # fetches MesoNet weights (optional; already in repo)
│   ├── test_models.py              # model diagnostics: python test_models.py [image]
│   ├── models/
│   │   ├── detector.py             # XceptionNet + MesoNet ensemble (DeepfakeDetector)
│   │   └── pretrained/
│   │       ├── mesonet4.h5         # Meso4_DF weights (in git)
│   │       └── xception_finetuned.pth   # YOU add this (git-ignored)
│   ├── services/
│   │   ├── detection_service.py    # image / video orchestration
│   │   ├── gradcam_generator.py    # Grad-CAM heatmaps
│   │   ├── metadata_service.py     # EXIF analysis
│   │   └── c2pa_service.py         # C2PA verification
│   ├── security/security_middleware.py   # rate limit, MIME check, hashing, headers
│   ├── uploads/                    # runtime: uploaded media (auto-deleted, git-ignored)
│   └── results/                    # runtime: Grad-CAM outputs (git-ignored)
├── frontend/                       # React 19 + Vite + Tailwind
│   └── src/ (App.jsx, components/UploadZone.jsx, components/ResultsDisplay.jsx)
├── finetune/                       # training and evaluation scripts
│   ├── dataset.py
│   ├── train_xception.py
│   ├── evaluate.py                 # XceptionNet metrics + confusion matrix
│   ├── evaluate_ensemble.py        # ablation: Xception vs MesoNet vs ensemble, bootstrap CIs
│   └── README.md                   # older step-by-step training notes
├── results/                        # final run outputs (metrics, ROC, confusion matrix, logs)
└── documentation/IMPLEMENTATION_LOG.md
```

---

## Setup in detail

### 1. Backend environment

```bash
cd backend
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
python --version                 # should be 3.10.x
pip install -r requirements.txt
```

Notes:

- `requirements.txt` is **unpinned**. If a fresh install breaks (TensorFlow/PyTorch/NumPy version clashes are the usual cause), reproduce the versions from the machine where it last worked with `pip freeze`.
- `python-magic-bin` is a **Windows-only** wheel. On macOS/Linux, replace it with `python-magic` and install `libmagic` (`brew install libmagic` / `sudo apt install libmagic1`).
- Both PyTorch and TensorFlow are required (Xception runs on PyTorch, MesoNet on Keras), so the first start-up takes a while.

### 2. Model weights

| File | Where it comes from | In git? |
|---|---|---|
| `backend/models/pretrained/mesonet4.h5` | Meso4_DF weights from the MesoNet authors. Re-download with `python download_pretrained_models.py` if missing. | Yes |
| ImageNet Xception backbone | Downloaded automatically by `timm` on first run, then cached. | No (cache) |
| `backend/models/pretrained/xception_finetuned.pth` | **Output of `finetune/train_xception.py`** (the epoch-8 checkpoint from the final Kaggle run). | **No, git-ignored** |

> **Keep a backup of `xception_finetuned.pth`** (cloud drive, Kaggle output, or a GitHub Release). `.gitignore` excludes `backend/models/pretrained/*.pth` and `finetune/*.pth`, so a fresh clone does not contain it. Without it the app still starts but the Xception branch is untrained.

### 3. Frontend

```bash
cd frontend
npm install
```

The frontend calls the API at `http://localhost:5000/api`. This is hard-coded in `src/App.jsx` and `src/components/ResultsDisplay.jsx`; change both if you change the backend port.

---

## Running the app

```bash
# Terminal 1
cd backend
venv\Scripts\activate
python app.py                    # http://127.0.0.1:5000

# Terminal 2
cd frontend
npm run dev                      # http://localhost:5173
```

Useful extras:

```bash
# Sanity-check both models and see raw outputs for an image
cd backend
python test_models.py path\to\image.jpg

# Quick check of the detector alone
python -m models.detector

# Production build of the frontend
cd frontend
npm run build
```

Test the API without the UI:

```bash
curl -F "file=@sample.jpg" http://127.0.0.1:5000/api/upload
# -> {"job_id": "<id>", ...}
curl -X POST http://127.0.0.1:5000/api/detect/compare/<id>
curl http://127.0.0.1:5000/api/metadata/<id>
curl http://127.0.0.1:5000/api/c2pa/<id>
curl http://127.0.0.1:5000/api/gradcam/<id>
```

---

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service info and endpoint list |
| POST | `/api/upload` | Upload a file (`file` form field; mp4, avi, mov, jpg, jpeg, png; max 100 MB). Returns `job_id`. Rate-limited. |
| POST | `/api/detect/compare/<job_id>` | Run detection; returns verdict, confidence, per-model comparison. Rate-limited. |
| GET | `/api/status/<job_id>` | Job status and stored result |
| GET | `/api/metadata/<job_id>` | EXIF extraction and inconsistency flags |
| GET | `/api/c2pa/<job_id>` | C2PA verification and provenance chain |
| GET | `/api/gradcam/<job_id>` | Generate Grad-CAM (image or 5 video frames) |
| GET | `/api/gradcam/image/<job_id>` | Serve the heatmap image |
| GET | `/api/stats` | Job counters |

Jobs are held **in memory**: restarting the backend forgets all job IDs.

---

## Training and evaluating XceptionNet

Training was run on a GPU (Kaggle). All commands run from the `finetune/` folder with the backend venv active; `torch`, `timm` and `torchvision` come from the backend install.

```bash
cd finetune
python -m pip install scikit-learn matplotlib
```

### 1. Dataset

Use Kaggle **[140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)** (`xhlulu/140k-real-and-fake-faces`). Arrange the images like this (the loader expects a split named exactly `val`; if your download calls it `valid`, rename it):

```
finetune/data/
  train/real/*.jpg   train/fake/*.jpg
  val/real/*.jpg     val/fake/*.jpg
  test/real/*.jpg    test/fake/*.jpg
```

The final run used **20,000 training, 4,000 validation and 20,000 test** images (the test set has 10,000 real and 10,000 fake).

### 2. Train

```bash
python train_xception.py --data_dir ./data --epochs 10 --batch_size 32 --lr 1e-4 --unfreeze_last_block
```

- Fine-tunes the classifier head plus the last Xception block; the rest of the backbone stays frozen.
- Saves the **best-validation-accuracy** checkpoint to `xception_finetuned.pth` and the per-epoch history to `training_log.json`.
- Final run: best validation accuracy **95.75% at epoch 8**.
- Without a GPU, drop `--unfreeze_last_block` for a quick pipeline check; the full run is only practical on a GPU.

### 3. Evaluate on the held-out test split

```bash
# XceptionNet metrics + confusion matrix  ->  metrics.json, confusion_matrix.png
python evaluate.py --data_dir ./data --weights xception_finetuned.pth

# Ablation (Xception vs MesoNet vs ensembles) with 95% bootstrap CIs
# ->  ablation_metrics.json, ablation_table.md, roc_curves.png
python evaluate_ensemble.py --data_dir ./data --weights xception_finetuned.pth
```

`evaluate_ensemble.py` chooses MesoNet's output polarity and the ensemble weight on the **validation** split only, and touches the test split once for reporting.

### 4. Deploy the weights into the app

```bash
copy xception_finetuned.pth ..\backend\models\pretrained\xception_finetuned.pth
```

---

## Results

Held-out test set, N = 20,000 (10,000 real, 10,000 fake). Fake is the positive class. Full numbers are in [`results/`](results/).

| Model | Accuracy (95% CI) | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| **XceptionNet (fine-tuned)** | **95.85%** (95.57-96.13) | 96.38% | 95.28% | 0.958 | 0.993 |
| MesoNet-4 (pretrained, not fine-tuned) | 49.12% (48.47-49.81) | 45.38% | 8.65% | 0.145 | 0.495 |
| Ensemble, weight chosen on validation (w_X = 1.0) | 95.85% | 96.38% | 95.28% | 0.958 | 0.993 |
| Ensemble, fixed 0.6 / 0.4 | 95.41% (95.11-95.71) | 97.40% | 93.31% | 0.953 | 0.979 |

Confusion matrix (XceptionNet): 9,642 real correct, 358 real flagged fake, 472 fake missed, 9,528 fake detected.

**What the numbers mean**

- Fine-tuned XceptionNet is a strong detector **on this dataset**.
- The pretrained MesoNet-4 weights perform at **chance level** here (AUC 0.495, CI includes 0.5). Validation-based weighting therefore gives it zero weight, so the "ensemble" equals XceptionNet.
- Mixing MesoNet in at a fixed 40% weight **lowers AUC** (0.993 to 0.979).

---

## What accuracy to expect in the live app

Short version: **95.85% is a real, honestly measured number, but only for images like the test set.** Do not promise it for arbitrary media.

1. **Same distribution only.** The test set contains FFHQ-style real photos and StyleGAN-generated fakes from one dataset. Real-world deepfakes (face swaps, other generators, re-compressed social-media images, phone photos, screenshots, uncropped full-scene photos) can look very different, and detectors commonly drop sharply on data from unseen generators. Cross-dataset performance was **not evaluated**.
2. **The live app is not exactly the evaluated configuration.** As committed, `backend/app.py` builds `DeepfakeDetector(device='cpu')`, which runs the **fixed 0.6 Xception / 0.4 MesoNet ensemble** and does not flip MesoNet's output. That is the "fixed 0.6/0.4" row above (95.41% accuracy, 0.979 AUC), not the 95.85% Xception-only row. See [Known issues](#known-issues) to run Xception-only.
3. **Preprocessing must match training.** Inference uses 224×224 resize and ImageNet normalisation, identical to training, so this part is consistent. The right weights file also has to be loaded (check the start-up log).
4. **Confidence is not calibration.** The percentage shown is the softmax confidence, not a probability that the verdict is correct.
5. **Videos** are scored frame by frame with a majority vote. Video performance was not evaluated.

For a review demo: use test-split images to show expected behaviour, and be ready to say plainly that other data may behave differently (this is the first item under [Limitations](#limitations)).

---

## Known issues

**1. Weights are not in git.** See [Model weights](#2-model-weights). Back up `xception_finetuned.pth`.

**2. Xception-only mode needs a small fix.** To run the configuration that matches the paper's headline numbers, set `use_mesonet=False` in `backend/app.py`:

```python
detector = DeepfakeDetector(device='cpu', use_mesonet=False)
```

but in the current `backend/models/detector.py`, the branch that handles a missing MesoNet result does not return a `probabilities` field, so `detection_service.py` raises a `KeyError: 'probabilities'`. The same branch is hit if MesoNet fails to load. Fix it in `predict_image()`:

```python
if mesonet_result is None:
    # Only XceptionNet worked
    result = xception_result.copy()
    result['probabilities'] = {                       # <-- add these 4 lines
        'real': xception_result['real_probability'],
        'fake': xception_result['fake_probability'],
    }
    result['individual_models'] = {'mesonet': None, 'xception': xception_result}
    return result
```

Test both an image and a video after the change. The UI's MesoNet column will show 0 in this mode.

**3. Ensemble weights are still the placeholder 0.4 / 0.6** in `predict_image()` (see the `TODO` in `detector.py`). The validation-selected weight from the evaluation was 1.0 for XceptionNet.

**4. Hard-coded API URL** in the frontend (`http://localhost:5000/api`).

**5. In-memory job store.** Restarting the backend invalidates all job IDs.

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Log says `classifier head is UNTRAINED` | `xception_finetuned.pth` is not in `backend/models/pretrained/`. Copy it and restart. |
| Start-up fails or hangs while loading Xception | First run needs internet for the `timm` ImageNet download. Run once online. |
| `KeyError: 'probabilities'` / HTTP 500 on detect | MesoNet is disabled or failed to load. Apply the fix in [Known issues](#known-issues). |
| `ImportError` for `magic` (macOS/Linux) | Install `python-magic` and `libmagic` instead of `python-magic-bin`. |
| Browser shows a CORS error | Frontend is not on `http://localhost:5173`. Set `CORS_ORIGINS` (comma-separated) before starting the backend. |
| Port 5000 already in use (common on macOS) | `set FLASK_PORT=5001` (Windows) / `export FLASK_PORT=5001`, and update the `API_URL` in both frontend files. |
| `torch==2.0.1` not found | Remove the pin; use whichever 2.x version installs on your Python. |
| `Refusing to start: FLASK_DEBUG=true with FLASK_HOST=0.0.0.0` | Intentional safety check. Do not combine debug mode with a network-reachable host. |
| Upload rejected | Allowed types are mp4, avi, mov, jpg, jpeg, png, max 100 MB. The file's actual MIME content is also checked. |
| Too many requests error | Upload and detect endpoints are rate-limited. Wait a moment and retry. |

---

## Configuration

Set as environment variables before running `python app.py` (Windows: `set NAME=value`; macOS/Linux: `export NAME=value`).

| Variable | Default | Meaning |
|---|---|---|
| `FLASK_DEBUG` | `false` | Debug mode. Local use only. |
| `FLASK_HOST` | `127.0.0.1` | Bind address. Use `0.0.0.0` only with debug off. |
| `FLASK_PORT` | `5000` | API port |
| `CORS_ORIGINS` | `http://localhost:5173` | Allowed frontend origins, comma-separated |
| `SECRET_KEY` | dev placeholder | Override for any non-local deployment |
| `FILE_RETENTION_SECONDS` | `86400` | How long uploads and results are kept before auto-deletion |

Other settings live in `backend/config.py` (max upload size, allowed extensions, `CONFIDENCE_THRESHOLD = 0.5`, `FRAME_SAMPLE_RATE = 10`).

---

## Limitations

- **Single dataset, one generator family.** Training and test data come from one dataset of real photographs versus StyleGAN faces; generalisation to other generators, face-swap videos, and compressed or adversarial media is untested.
- **MesoNet-4 is used with pretrained weights only** and performs at chance on this data, so it contributes nothing to the current results. Fine-tuning it is future work.
- **One training run.** Confidence intervals reflect test-set sampling, not variation across random seeds.
- **Grad-CAM** explanations are qualitative and not quantitatively evaluated.
- **Metadata and C2PA are supporting signals.** Missing EXIF is common on legitimate platforms, and most media carries no C2PA credentials. Neither is proof of manipulation.
- **Privacy.** Uploads are auto-deleted after the retention window, and `backend/uploads/` and `backend/results/` are git-ignored. Never commit user media.

---

## Dataset and references

- Dataset: *140k Real and Fake Faces* (Kaggle, `xhlulu`).
- MesoNet: D. Afchar et al., "MesoNet: a compact facial video forgery detection network," WIFS 2018.
- XceptionNet: F. Chollet, "Xception: Deep learning with depthwise separable convolutions," CVPR 2017.
- Grad-CAM: R. R. Selvaraju et al., ICCV 2017.
- C2PA: Coalition for Content Provenance and Authenticity, `c2pa.org`; SDK: `contentauth/c2pa-python`.
