# Changelog

All notable changes to this project are documented in this file.

The format is inspired by Keep a Changelog, with entries reconstructed from the project's release tags and commit
history.

## [0.4.0] - 2026-12-10

### Added

- Added `--tokenizer-path` and `--cache-dir` to `onnx-clip run`.
- Added offline unit tests to the CI Python version matrix.
- Added a PyPI-compatible workflow diagram and badges for supported Python versions and monthly downloads.

### Fixed

- An explicit CUDA request fails during initialization when `CUDAExecutionProvider` is unavailable.

## [0.3.0] - 2026-12-10

### Added

- Added `tokenizer_path` and `cache_dir` to `OnnxClip` for loading a local CLIP BPE vocabulary or selecting where the
  standard vocabulary is cached.

### Changed

- Refreshed locked dependencies within the existing version constraints.
- The updated Windows GPU lock for Python 3.11 and later uses CUDA 13 with ONNX Runtime 1.32.

### Fixed

- Interrupted BPE vocabulary downloads leave the cache ready for a retry.

## [0.2.0] - 2026-07-04

### Added
- Added explicit session lifecycle helpers for inference workloads: `close()`, context manager support, and destructor
  cleanup in `OnnxClip`.
- Added a manual GPU memory stability test for repeated CUDA inference on real exported CLIP models.
- Added CLI support for `--device {cpu,cuda}` and `--show-providers` so users can verify the runtime path directly.
- Added dedicated CLI tests for provider reporting and inference reuse.

### Changed
- Hardened CUDA initialization by preloading ONNX Runtime CUDA/cuDNN DLLs before session creation when supported.
- Changed GPU session creation to fail loudly when CUDA is requested but ONNX Runtime actually falls back to CPU.
- Updated Windows GPU dependency resolution to install `onnxruntime-gpu[cuda,cudnn]` for a more reliable out-of-the-box
  CUDA setup.
- Avoided duplicate embedding computation in the CLI `run` command when both image and text are provided.
- Officially added Python `3.13` and `3.14` support in package metadata and CI.

### Fixed
- Reduced the risk of long-lived processes holding GPU/native ONNX Runtime resources longer than necessary.
- Improved diagnostics around production GPU startup failures instead of allowing silent CPU execution.

## [0.1.6] - 2026-06-28

### Changed
- Bumped the package version to `0.1.6`.
- Upgraded dependencies and refreshed typing-related project metadata.

### Fixed
- Removed duplicate tensor names in exported models.

## [0.1.5] - 2026-02-15

### Changed
- Bumped the package version to `0.1.5`.
- Optimized CI dependency installation by excluding GPU extras where they were not required.

### Fixed
- Added environment markers for `onnxruntime` to support Python 3.10 more reliably.

## [0.1.4] - 2026-02-15

### Changed
- Bumped the package version to `0.1.4`.
- Refactored dependency declarations and packaging metadata.

## [0.1.3] - 2026-01-30

### Added
- Added manual verification tests for ONNX-vs-PyTorch consistency and tokenizer debugging.

### Changed
- Updated project documentation and dependencies for the manual verification workflow.

### Fixed
- Removed the `clip` package from hard dependencies.
- Made manual tests more robust in environments where optional tools are missing.

## [0.1.2] - 2026-01-29

### Fixed
- Added `onnxscript` to the export extras so model conversion dependencies are complete.

## [0.1.1] - 2026-01-29

### Changed
- Finalized packaging metadata for the early PyPI releases.

### Fixed
- Corrected metadata nesting issues introduced during the first packaging iterations.

## [0.1.0] - 2026-01-29

### Added
- Initial public release of `modern-onnx-clip`.
- Added the ONNX exporter, tokenizer, and the initial automated test suite.
- Added publishing environment support for releasing to PyPI.
