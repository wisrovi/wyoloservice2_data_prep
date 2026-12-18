# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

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
