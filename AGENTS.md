# AGENTS.md

## Project Overview

- This repository contains `modern-onnx-clip`, a lightweight ONNX Runtime wrapper for OpenAI CLIP and OpenCLIP.
- Runtime inference lives in `src/onnx_clip/model.py`.
- CLI entrypoints live in `src/onnx_clip/cli.py`.
- Export-related code lives in `src/onnx_clip/exporter.py`.
- Tests live in `tests/`, with optional manual GPU/model validation in `tests/manual/`.

## Environment

- Use `uv` for dependency management.
- Use the `Makefile` targets instead of ad hoc commands when possible.
- For CPU setup, run `make install-cpu`.
- For GPU setup, run `make install-gpu`.
- To refresh dependencies, use `make upgrade-cpu` or `make upgrade-gpu`.

## Editing Guidelines

- Keep the library production-friendly and explicit about runtime behavior.
- Do not silently fall back from CUDA to CPU when the user explicitly asked for CUDA.
- Prefer small, targeted changes over broad refactors unless the task clearly calls for one.
- Preserve public API compatibility unless the change is explicitly intended for a release-breaking update.
- Update `README.md` and `CHANGELOG.md` when behavior or release surface changes.

## Validation

- After making code changes, run `make format`.
- After formatting, run `make typecheck`.
- Run targeted tests for touched areas when possible.
- For broader validation, use `uv run pytest`.
- For GPU-path validation, use `tests/manual/test_gpu_memory.py` with `ONNX_CLIP_MODEL_DIR` pointing to a real exported model.

## Release Notes

- Keep the package version in `pyproject.toml` and `uv.lock` aligned.
- If you add or change user-facing commands, update CLI examples in `README.md`.
- If support policy changes, update classifiers and CI matrices accordingly.
