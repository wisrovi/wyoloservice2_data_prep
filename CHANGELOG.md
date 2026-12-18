# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.6.0] - 2026-12-18
### Added
- **16-D Spectral Descriptors, FFT Blur & OOD Mahalanobis (`visual_descriptors.py`):** Upgraded visual space to 16-D RGB/HSV/quadrant/FFT features, added directional motion-blur `fft_sharpness`, regularized Mahalanobis `ood_outliers` (val/test vs train), and `shortcut_bias` background spread checks.
- **Segment/Pose Validation, Foreground Ratio, Anchors & Hardest Samples (`metrics.py`):** Added polygon/keypoint integrity checks, `mean_foreground_pct`, extreme aspect ratio counter, and `hardest_samples` scoring.
- **Privacy & Legal Fingerprint (`quality_leakage.py`):** Added EXIF GPS/camera metadata counters and deterministic SHA-256 `dataset_fingerprint`.
- **Cleanup Script, Compute Estimator, Augmentation Preview, LaTeX & Interactive HTML (`advisor.py`, `charts.py`, `latex_exporter.py`, `report_builder.py`):** Added `clean_dataset.py` (dry-run by default), GPU VRAM/epoch estimator, `aug_preview.png`, `eda_appendix.tex`, DVC file detection, and offline interactive `<canvas>` PCA explorer in `eda.html`.

## [0.5.0] - 2026-12-18
### Added
- **Perceptual Hashing (`dHash`) & Parallel Scanning (`quality_leakage.py`, `visual_descriptors.py`):** Added `ThreadPoolExecutor` parallel image inspection, 64-bit `dHash` near-duplicate cross-split leakage detection, EXIF orientation checks, and non-RGB color mode detection.
- **COCO Scale, Edge Truncation & Label Noise (`metrics.py`, `charts.py`):** Added COCO Small/Medium/Large bounding-box breakdown, objects-per-image density histogram, edge-truncated box count, inconsistent cross-class IoU pairs, Ground Truth mosaic overlay, and sharpness extremes comparison.
- **Domain Shift & Class Similarity (`visual_descriptors.py`):** Added standardized train-vs-val centroid distance (`domain_shift`) and inter-class cosine similarity for classification datasets.
- **Config Advisor, Remediation Checklist, i18n, QR & Delta (`advisor.py`, `i18n.py`, `qr_helper.py`, `report_builder.py`):** Added `eda_suggested_config.yaml`, Top-5 remediation checklist, bilingual `es`/`en` (`--lang`), offline ISO/IEC 18004 QR traceability, and prior `eda.json` delta comparison.

## [0.4.0] - 2026-12-18
### Added
- **Corporate EDA Engine (`src/wyolo_data_prep/eda/`):** Generates NeuralForge AI branded `eda.docx`, `eda.pdf` (via headless LibreOffice with two-pass TOC/LOF/LOT pagination), self-contained `eda.html`, and structured `eda.json`.
- **Readiness Scorecard & Leakage Audit (`readiness_audit.py`, `quality_leakage.py`):** Evaluates image integrity, SHA-1 cross-split data leakage, validation coverage, Shannon entropy class balance, and bounding-box geometry anomalies.
- **Visual Descriptors & Projections (`visual_descriptors.py`, `charts.py`):** Computes luminance, contrast, Laplacian sharpness, 8x8 spatial center heatmaps, and pure-NumPy 2D PCA/t-SNE projections.
- **Air-Gapped Ollama VLM/LLM Explainer (`llm_explainer.py`):** Queries `ollama-svc` (`moondream`) for chart and executive synthesis with deterministic metric-based fallbacks.
- **WPipe & CLI Integration (`states/eda_step.py`, `pipelines.py`, `main.py`):** Added `generate_corporate_eda_step` and `--eda`, `--report-dir`, `--no-llm` CLI flags.

## [0.3.2] - 2026-12-02
### Added & Fixed
- Added support for `valid/` alongside `val/` directories when validating classification datasets in `src/wyolo_data_prep/validator.py`.
- Resolved `path:` root prefixes in YAML datasets and verified existence of both `train` and `val` split targets on disk.
- Added `pose` and `obb` vision task choices in `main.py` and `validator.py`.
- Implemented real deterministic horizontal-flip and brightness-enhancement image augmentation in `augment_dataset(image_dir, output_dir)` preserving and mirroring YOLO `.txt` label files.
- Updated `coverage.sh` to measure test coverage across `src`, `states`, `dto`, `pipelines.py`, and `main.py` inside Docker.

## [0.3.1] - 2026-08-04
### Added
- Standardized testing infrastructure (`tests/` folder, `run_tests.sh`, `coverage.sh` via Docker).
- GitHub issue and PR templates and WPipe declarative pipeline integration.
