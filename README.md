# Multimodal Deepfake Detection: spotting fake faces, fake voices and lips that don't match

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Dataset-FakeAVCeleb%20v1.2-blue" />
  <img src="https://img.shields.io/badge/any--AUC-0.9994-brightgreen" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" />
</p>

> Marmara University · Artificial Intelligence course group project · joint (multimodal)
> **video + audio + lip-sync** deepfake detection on FakeAVCeleb v1.2.

**English** · [Türkçe](README.tr.md)

## What is this?

A deepfake can fake the face, the voice, or both. A detector that only looks at the picture misses videos where the face is real but the voice is synthetic. This project **looks, listens and checks lip-sync at the same time**, and gives three separate answers: is the video fake, is the audio fake, is anything fake?

- **Nearly perfect on the test set:** AUC **0.9994** for "anything fake" on 3,276 unseen test clips (1.0 is perfect).
- **Catches fake voices on real faces:** **93.3%** of clips where only the audio is synthetic, a case an image-only model misses almost entirely.
- **Fair test:** the people in the test videos never appear in training, so the model learns forgery signs, not faces.

![How the detector decides](docs/images/how_it_works_en.svg)

![Real face, fake voice: who catches it?](docs/images/fake_voice_en.svg)

---

## Summary (TL;DR)

A **multimodal deepfake detector** trained on the full **FakeAVCeleb v1.2** dataset (21,544 videos).
It fuses three modalities — **Xception** (visual frames), **Wav2Vec 2.0** (audio), and a lightweight
**3D+2D CNN sync stream** (lip–audio synchrony) — via **late fusion** into a shared MLP trunk with
**three task heads** (video-fake, audio-fake, any-fake).

Key idea: instead of a single naive binary label (which is heavily imbalanced, ~1:42), we use
**multi-task supervision** so each modality is scored independently. This exposes the real value of
multimodality: the *Real-Video / Fake-Audio* category (only the audio is synthetic) — invisible to an
image-only model — is still caught at **93.3% recall**.

**Test results (v3 baseline):** any-AUC **0.9994**, video-AUC 0.9991, audio-AUC 0.9982.
The repo also includes an ablation study, cross-attention fusion experiments (v4), TTA +
threshold/temperature post-processing, and a pretrained-SyncNet comparison.

> ⚠️ This repository contains **code, documentation and result artifacts only**. Trained model weights
> and the FakeAVCeleb video clips are **not included** (size + research-only license + privacy). See
> *Setup & Running* and *Dataset & Ethics* below.

Additional documentation:

- [Model Card](MODEL_CARD.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Roadmap](docs/ROADMAP.md)
- [Demo README](demo_site/README.md)

## 🏗️ Model Architecture

<details>
<summary>Architecture diagram</summary>

```mermaid
flowchart LR
    V["🎞️ Video frames"] --> XC["Xception<br/>(visual stream)"]
    A["🔊 Audio waveform"] --> W2V["Wav2Vec 2.0<br/>(audio stream)"]
    L["👄 Lip region + audio"] --> SYNC["3D+2D CNN<br/>(lip-sync stream)"]

    XC --> FUSE["Late fusion"]
    W2V --> FUSE
    SYNC --> FUSE

    FUSE --> MLP["Shared MLP trunk"]
    MLP --> H1["Head: video-fake"]
    MLP --> H2["Head: audio-fake"]
    MLP --> H3["Head: any-fake"]

    H1 --> OUT["Multi-task scores<br/>any-AUC 0.9994"]
    H2 --> OUT
    H3 --> OUT
```

</details>

---

## Project Overview

- **Goal:** multimodal deepfake detection on FakeAVCeleb with an Xception + Wav2Vec 2.0 + Two-Stream Sync architecture.
- **Approach:** late fusion + shared MLP trunk + 3 task heads (video / audio / any).
- **Hardware:** Google Colab Pro A100 80 GB GPU.

## Architecture

```text
            ┌─────────────────────┐
 video ───► │ Xception (fine-tune)│ ─┐
 frames     └─────────────────────┘  │
            ┌─────────────────────┐  │   ┌──────────┐   ┌─ head_video (sigmoid)
 audio ───► │ Wav2Vec 2.0 (frozen)│ ─┼─► │ MLP trunk│ ─►├─ head_audio (sigmoid)
            └─────────────────────┘  │   └──────────┘   └─ head_any   (sigmoid)
            ┌─────────────────────┐  │      late
 lip+mel ─► │ 3D+2D CNN Sync      │ ─┘     fusion
            └─────────────────────┘
```

- **ImageStream:** Xception features from 8 frames → mean+std pooling → 512-d.
- **AudioStream:** 3 s of audio → Wav2Vec 2.0 (frozen) → 512-d.
- **SyncStream:** lip crops (3D CNN) + mel-spectrogram (2D CNN) → lip–audio synchrony.
- **Trunk + 3 heads:** concatenated 3×512 → 512 → 256 → {video, audio, any}.

## 📊 Test Results (v3 baseline)

```
Task     │  AUC    │  F1     │  Precision │  Recall
─────────┼─────────┼─────────┼────────────┼─────────
video    │ 0.9991  │ 0.9994  │   1.0000   │ 0.9987
audio    │ 0.9982  │ 0.9875  │   0.9889   │ 0.9860
any      │ 0.9994  │ 0.9984  │   0.9997   │ 0.9972
```

### Per-category recall (the concrete value of multimodality)
| Category | n | any_recall |
|---|---:|---:|
| Real-Real | 75 | (control) |
| Fake-Real | 1485 | 0.9973 |
| **Real-Fake** | **75** | **0.9333** ⭐ |
| Fake-Fake | 1641 | 1.0000 |

→ R-F (only the audio is fake): 70/75 caught. An image-only model scores ~0% on this category.

### Ablation (any AUC)

![What each part adds](docs/images/ablation_en.svg)

<details>
<summary>Raw numbers and ROC curves</summary>

```
Full multimodal   0.9994  ← baseline
No image          0.7618  ← image is critical
No audio          0.9993
Only image        0.9921  ← misleadingly high (skips the R-F category!)
Only audio        0.6393  ← very weak
Only sync         0.7596
```

![ROC curves for the three tasks](results/roc_3tasks.png)

</details>

## Setup & Running

### 1. Dependencies
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```
> Python 3.10+ recommended. A GPU (CUDA) is required for training; the demo also runs on CPU (slowly).

### 2. Model weights
The trained `best_model.pt` is **not included** in the repo. Two options:
- **Train:** use `notebook_v2/deepfake_v3.py` (requires FakeAVCeleb — see below).
- **Use a ready checkpoint:** pass the path to your own `best_model.pt` via an environment variable.

### 3. Demo web app
```bash
cd demo_site
# Provide the model path via an environment variable:
#   Windows PowerShell:  $env:MODEL_PATH = "C:\path\to\best_model.pt"
#   Linux/Mac:           export MODEL_PATH=/path/to/best_model.pt
python app.py
# → http://127.0.0.1:5000
```
Without `MODEL_PATH`, the demo still opens and shows a model warning; the analysis endpoint does not
run until a model is loaded. You can upload your own video, or add ready samples (`.mp4`, `.mov`,
`.avi`, `.mkv`) to `demo_site/samples/` (see [demo_site/samples/README.md](demo_site/samples/README.md)).

### 4. Training
The main training script is `notebook_v2/deepfake_v3.py`. It requires access to the FakeAVCeleb data
and a GPU environment.

```bash
set DATASET_ROOT=C:\path\to\FakeAVCeleb_v1.2
set WORK_DIR=C:\path\to\work
python notebook_v2/deepfake_v3.py --stage scan
python notebook_v2/deepfake_v3.py --stage train --epochs 12 --batch 24 --workers 4
python notebook_v2/deepfake_v3.py --stage eval
python notebook_v2/deepfake_v3.py --stage ablation
```

Short Colab guide: [notebook_v2/colab_quickstart.md](notebook_v2/colab_quickstart.md).

### 5. Single-video CLI analysis

```bash
python scripts/analyze_video.py --model C:\path\to\best_model.pt --video C:\path\to\sample.mp4
python scripts/analyze_video.py --model C:\path\to\best_model.pt --video C:\path\to\sample.mp4 --json --output report.json
```

The CLI output produces the model scores, a decision summary, and the same explanatory report as the demo UI.

### 6. Lightweight tests

```bash
pytest tests
```

These tests do not download heavy model weights; they verify that the reporting and helper logic still work.

### 7. Generating the results summary

```bash
python scripts/summarize_results.py --results-dir results
python scripts/summarize_results.py --results-dir results --output evaluation_summary.md
```

This produces a Markdown table summary from `test_results.json` and `ablation.csv`.

## Dataset & Ethics

- **Dataset:** [FakeAVCeleb v1.2](https://github.com/DASH-Lab/FakeAVCeleb) — 21,544 videos. Subject-disjoint split (350/75/75 celebrities; zero overlap across train/val/test), so the model learns forgery signatures rather than face recognition.
- **License/distribution:** FakeAVCeleb is licensed for research only and **redistribution is prohibited**, so the data clips and trained weights are not included here. You must sign the official EULA to access the dataset.
- **Ethics:** this work is **defensive** — for *detecting* deepfakes, not *creating* them. High scores (~99.94%) do not mean "solved": Wav2Lip and SV2TTS signatures are salient, and cross-dataset performance is unknown.

## Repository Structure

| Path | Contents |
|------|----------|
| `src/deepfake_detector/` | Reporting helpers shared by the demo and the CLI |
| `scripts/` | Command-line tools, e.g. `analyze_video.py`, `summarize_results.py` |
| `tests/` | Lightweight unit tests |
| `notebook_v2/` | Training and analysis scripts: `deepfake_v3.py`, `v4_cross_attention.py`, `v3_post_processing.py`, `dataset_audit.py`, `syncnet_*.py`, `smoke_test.py`, `live_monitor.py` |
| `demo_site/` | Flask demo: `app.py`, `inference.py`, `static/`, `templates/` |
| `docs/` | Architecture and roadmap documentation |
| `results/` | Training outputs: ROC/confusion/training PNGs, `test_results.json`, `ablation.csv`, `per_category.csv` |
| `requirements.txt` | Python dependencies |
| `.env.example` | Example `MODEL_PATH` setting for the demo |
| `LICENSE` | MIT license |

## Team

- **Nur Yağmur Tuncer** — [@yagmurtncr](https://github.com/yagmurtncr)
- Group 11 team project · Artificial Intelligence course · Marmara University
- Date: 2026-06

> Note — not included in the repo: trained model weights (`*.pt`), FakeAVCeleb video clips
> (`demo_site/samples/*`), and demo runtime uploads (`demo_site/uploads/`). See [.gitignore](.gitignore).
