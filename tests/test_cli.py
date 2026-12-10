import argparse
import os
import sys
import tempfile
import types

import numpy as np

from onnx_clip import cli


class FakeSession:
    def __init__(self, providers: list[str]):
        self._providers = providers

    def get_providers(self) -> list[str]:
        return self._providers


class FakeModel:
    last_instance = None

    def __init__(self, model_dir: str, device: str, tokenizer_path: str | None = None, cache_dir: str | None = None):
        self.model_dir = model_dir
        self.device = device
        self.tokenizer_path = tokenizer_path
        self.cache_dir = cache_dir
        self.visual_session = FakeSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.textual_session = FakeSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.image_calls = 0
        self.text_calls = 0
        FakeModel.last_instance = self

    def get_image_embedding(self, image):
        self.image_calls += 1
        return np.array([[1.0, 0.0]], dtype=np.float32)

    def get_text_embedding(self, texts):
        self.text_calls += 1
        return np.array([[0.5, 0.5]], dtype=np.float32)


class FakeImageModule:
    @staticmethod
    def open(path: str):
        return f"opened:{path}"


def test_run_cli_passes_vocab_options(tmp_path, monkeypatch):
    vocab_path = str(tmp_path / "vocab.txt.gz")
    cache_dir = str(tmp_path / "cache")
    monkeypatch.setitem(sys.modules, "onnx_clip.model", types.SimpleNamespace(OnnxClip=FakeModel))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "onnx-clip",
            "run",
            "--model-dir",
            str(tmp_path),
            "--tokenizer-path",
            vocab_path,
            "--cache-dir",
            cache_dir,
            "--text",
            "a cat",
        ],
    )

    cli.main()

    assert FakeModel.last_instance is not None
    assert FakeModel.last_instance.tokenizer_path == vocab_path
    assert FakeModel.last_instance.cache_dir == cache_dir
    assert FakeModel.last_instance.text_calls == 1


def test_run_command_passes_device_and_prints_providers(monkeypatch, capsys):
    with tempfile.TemporaryDirectory() as tmpdir:
        image_path = os.path.join(tmpdir, "cat.jpg")
        with open(image_path, "wb") as f:
            f.write(b"test")

        fake_model_module = types.SimpleNamespace(OnnxClip=FakeModel)
        fake_pil_module = types.SimpleNamespace(Image=FakeImageModule)
        monkeypatch.setitem(sys.modules, "onnx_clip.model", fake_model_module)
        monkeypatch.setitem(sys.modules, "PIL", fake_pil_module)

        args = argparse.Namespace(
            model_dir=tmpdir,
            device="cuda",
            image=image_path,
            text="a cat",
            show_providers=True,
        )

        cli.run_command(args)

        captured = capsys.readouterr().out
        assert FakeModel.last_instance is not None
        assert FakeModel.last_instance.device == "cuda"
        assert "Requested Device: cuda" in captured
        assert "Visual Providers: CUDAExecutionProvider, CPUExecutionProvider" in captured
        assert "Text Providers: CUDAExecutionProvider, CPUExecutionProvider" in captured


def test_run_command_reuses_embeddings_for_similarity(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        image_path = os.path.join(tmpdir, "cat.jpg")
        with open(image_path, "wb") as f:
            f.write(b"test")

        fake_model_module = types.SimpleNamespace(OnnxClip=FakeModel)
        fake_pil_module = types.SimpleNamespace(Image=FakeImageModule)
        monkeypatch.setitem(sys.modules, "onnx_clip.model", fake_model_module)
        monkeypatch.setitem(sys.modules, "PIL", fake_pil_module)

        args = argparse.Namespace(
            model_dir=tmpdir,
            device="cpu",
            image=image_path,
            text="a cat",
            show_providers=False,
        )

        cli.run_command(args)

        assert FakeModel.last_instance is not None
        assert FakeModel.last_instance.image_calls == 1
        assert FakeModel.last_instance.text_calls == 1
