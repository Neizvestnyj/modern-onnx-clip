import json
import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

import onnx_clip.model as model_module
import onnx_clip.tokenizer as tokenizer_module
from onnx_clip.model import OnnxClip
from onnx_clip.tokenizer import SimpleTokenizer

pytestmark = pytest.mark.usefixtures("offline_vocab_cache")


class TestOnnxClipInit:
    """Tests for OnnxClip initialization."""

    def test_init_with_missing_dir_uses_defaults(self):
        """Test that missing config uses default values."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create minimal config
            config = {"image_size": 224, "context_length": 77}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            # This will fail to load ONNX models but should init preprocessor
            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)
            assert model.preprocessor is not None
            assert model.preprocessor.size == 224

    def test_init_sets_providers_for_cpu(self):
        """Test that CPU provider is set correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)
            assert "CPUExecutionProvider" in model.providers

    def test_init_loads_config(self):
        """Test that config is loaded correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "model_name": "ViT-B-32",
                "image_size": 224,
                "context_length": 77,
            }
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)
            assert model.config["model_name"] == "ViT-B-32"
            assert model.config["image_size"] == 224

    def test_init_preloads_cuda_dlls(self, monkeypatch: pytest.MonkeyPatch):
        """Test that CUDA init preloads runtime DLLs when supported by onnxruntime."""
        fake_ort = MagicMock()
        fake_ort.get_available_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        fake_session = MagicMock()
        fake_session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        fake_ort.InferenceSession.return_value = fake_session
        monkeypatch.setattr(model_module, "ort", fake_ort)

        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)
            open(os.path.join(tmpdir, "visual.onnx"), "wb").close()
            open(os.path.join(tmpdir, "textual.onnx"), "wb").close()

            OnnxClip(model_dir=tmpdir, device="cuda", silent=True)

        fake_ort.preload_dlls.assert_called_once_with(directory="")

    def test_init_raises_if_cuda_provider_is_unavailable(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        fake_ort = MagicMock()
        fake_ort.get_available_providers.return_value = ["CPUExecutionProvider"]
        monkeypatch.setattr(model_module, "ort", fake_ort)

        with pytest.raises(RuntimeError, match="CUDA was requested, but CUDAExecutionProvider is unavailable"):
            OnnxClip(str(tmp_path), device="cuda", silent=True)

    def test_init_raises_if_cuda_session_falls_back_to_cpu(self, monkeypatch: pytest.MonkeyPatch):
        """Test that CUDA init fails loudly when the session falls back to CPU."""
        fake_ort = MagicMock()
        fake_ort.get_available_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        fake_session = MagicMock()
        fake_session.get_providers.return_value = ["CPUExecutionProvider"]
        fake_ort.InferenceSession.return_value = fake_session
        monkeypatch.setattr(model_module, "ort", fake_ort)

        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)
            open(os.path.join(tmpdir, "visual.onnx"), "wb").close()

            with pytest.raises(RuntimeError, match="CUDA was requested"):
                OnnxClip(model_dir=tmpdir, device="cuda", silent=True)


class TestPreprocessorIntegration:
    """Tests for Preprocessor integration with OnnxClip."""

    def test_preprocessor_uses_config_size(self):
        """Test that preprocessor uses image_size from config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 336}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)
            assert model.preprocessor.size == 336

    def test_preprocessor_defaults_to_224(self):
        """Test that preprocessor defaults to 224 if not in config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)
            assert model.preprocessor.size == 224


class TestTokenizerSelection:
    """Tests for tokenizer selection logic."""

    def test_explicit_vocab_overrides_tokenizer_json(self, tmp_path: Path, vocab_data: bytes):
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        Tokenizer(WordLevel({"ab": 0})).save(str(model_dir / "tokenizer.json"))
        vocab = tmp_path / "custom.txt.gz"
        vocab.write_bytes(vocab_data)

        model = OnnxClip(str(model_dir), "cpu", True, tokenizer_path=str(vocab))

        assert isinstance(model._tokenizer, SimpleTokenizer)
        assert model._tokenizer.encode("ab") == [512]

    def test_missing_explicit_vocab_raises_even_with_local_vocab(self, tmp_path: Path, vocab_data: bytes):
        (tmp_path / "bpe_simple_vocab_16e6.txt.gz").write_bytes(vocab_data)
        missing_vocab = tmp_path / "missing.txt.gz"

        with pytest.raises(FileNotFoundError, match="missing.txt.gz"):
            OnnxClip(str(tmp_path), silent=True, tokenizer_path=str(missing_vocab))

    def test_tokenizer_json_takes_precedence_over_cache(self, tmp_path: Path):
        Tokenizer(WordLevel({"ab": 0})).save(str(tmp_path / "tokenizer.json"))
        cache_dir = tmp_path / "cache"

        model = OnnxClip(str(tmp_path), silent=True, cache_dir=str(cache_dir))

        assert isinstance(model._tokenizer, Tokenizer)
        assert not cache_dir.exists()

    def test_model_vocab_takes_precedence_over_cache(self, tmp_path: Path, vocab_data: bytes):
        (tmp_path / "bpe_simple_vocab_16e6.txt.gz").write_bytes(vocab_data)
        cache_dir = tmp_path / "cache"

        model = OnnxClip(str(tmp_path), silent=True, cache_dir=str(cache_dir))

        assert isinstance(model._tokenizer, SimpleTokenizer)
        assert model._tokenizer.encode("ab") == [512]
        assert not cache_dir.exists()

    @pytest.mark.parametrize("use_custom_cache", [False, True])
    def test_uses_cached_vocab(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vocab_data: bytes, use_custom_cache: bool
    ):
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        (cache_dir / "bpe_simple_vocab_16e6.txt.gz").write_bytes(vocab_data)
        monkeypatch.setattr(tokenizer_module, "CACHE_DIR", str(tmp_path if use_custom_cache else cache_dir))
        model_dir = tmp_path / "model"
        model_dir.mkdir()

        kwargs = {"cache_dir": str(cache_dir)} if use_custom_cache else {}
        model = OnnxClip(str(model_dir), "cpu", True, **kwargs)

        assert isinstance(model._tokenizer, SimpleTokenizer)
        assert model._tokenizer.encode("ab") == [512]

    def test_downloads_vocab_to_custom_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vocab_data: bytes):
        cache_dir = tmp_path / "cache"
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [vocab_data]
        monkeypatch.setattr(tokenizer_module.requests, "get", MagicMock(return_value=response))
        monkeypatch.setattr(tokenizer_module, "CACHE_DIR", str(tmp_path / "default_cache"))

        model = OnnxClip(str(tmp_path), silent=True, cache_dir=str(cache_dir))

        assert isinstance(model._tokenizer, SimpleTokenizer)
        assert model._tokenizer.encode("ab") == [512]
        assert (cache_dir / "bpe_simple_vocab_16e6.txt.gz").read_bytes() == vocab_data

    def test_uses_simple_tokenizer_by_default(self):
        """Test that SimpleTokenizer is used when no tokenizer.json exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)
            assert model._tokenizer_type == "simple"


class TestGetImageEmbedding:
    """Tests for get_image_embedding method."""

    def test_raises_if_visual_not_loaded(self, sample_image: Image.Image):
        """Test that error is raised if visual model not loaded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)

            with pytest.raises(RuntimeError, match="Visual model not loaded"):
                model.get_image_embedding(sample_image)

    def test_accepts_pil_image(self):
        """Test that PIL Image input is accepted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)

            # Create a mock visual session
            mock_session = MagicMock()
            mock_session.get_inputs.return_value = [MagicMock(name="image")]
            mock_session.get_outputs.return_value = [MagicMock(name="embedding")]
            mock_session.run.return_value = [np.random.randn(1, 512).astype(np.float32)]
            model.visual_session = mock_session

            img = Image.new("RGB", (256, 256), color="red")
            result = model.get_image_embedding(img)

            assert isinstance(result, np.ndarray)
            assert result.shape == (1, 512)

    def test_accepts_numpy_array(self):
        """Test that numpy array input is accepted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)

            mock_session = MagicMock()
            mock_session.get_inputs.return_value = [MagicMock(name="image")]
            mock_session.get_outputs.return_value = [MagicMock(name="embedding")]
            mock_session.run.return_value = [np.random.randn(1, 512).astype(np.float32)]
            model.visual_session = mock_session

            # Create HWC numpy array (BGR format like OpenCV)
            img_np = np.zeros((256, 256, 3), dtype=np.uint8)
            result = model.get_image_embedding(img_np)

            assert isinstance(result, np.ndarray)

    def test_normalizes_embeddings(self):
        """Test that embeddings are normalized."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)

            mock_session = MagicMock()
            mock_session.get_inputs.return_value = [MagicMock(name="image")]
            mock_session.get_outputs.return_value = [MagicMock(name="embedding")]
            # Return unnormalized embedding
            mock_session.run.return_value = [np.array([[3.0, 4.0]], dtype=np.float32)]  # norm = 5
            model.visual_session = mock_session

            img = Image.new("RGB", (256, 256), color="red")
            result = model.get_image_embedding(img)

            # Check that result is normalized (norm should be ~1)
            norm = np.linalg.norm(result, axis=1)
            np.testing.assert_array_almost_equal(norm, [1.0])


class TestGetTextEmbedding:
    """Tests for get_text_embedding method."""

    def test_raises_if_textual_not_loaded(self):
        """Test that error is raised if textual model not loaded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224, "context_length": 77}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)

            with pytest.raises(RuntimeError, match="Textual model not loaded"):
                model.get_text_embedding("hello")

    def test_accepts_single_string(self):
        """Test that single string input is accepted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224, "context_length": 77}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)

            mock_session = MagicMock()
            mock_session.get_inputs.return_value = [MagicMock(name="text")]
            mock_session.get_outputs.return_value = [MagicMock(name="embedding")]
            mock_session.run.return_value = [np.random.randn(1, 512).astype(np.float32)]
            model.textual_session = mock_session

            result = model.get_text_embedding("hello world")

            assert isinstance(result, np.ndarray)
            assert result.shape == (1, 512)

    def test_accepts_list_of_strings(self):
        """Test that list of strings input is accepted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224, "context_length": 77}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)

            mock_session = MagicMock()
            mock_session.get_inputs.return_value = [MagicMock(name="text")]
            mock_session.get_outputs.return_value = [MagicMock(name="embedding")]
            mock_session.run.return_value = [np.random.randn(3, 512).astype(np.float32)]
            model.textual_session = mock_session

            texts = ["cat", "dog", "bird"]
            result = model.get_text_embedding(texts)

            assert isinstance(result, np.ndarray)
            assert result.shape == (3, 512)

    def test_normalizes_embeddings(self):
        """Test that text embeddings are normalized."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224, "context_length": 77}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)

            mock_session = MagicMock()
            mock_session.get_inputs.return_value = [MagicMock(name="text")]
            mock_session.get_outputs.return_value = [MagicMock(name="embedding")]
            mock_session.run.return_value = [np.array([[3.0, 4.0]], dtype=np.float32)]  # norm = 5
            model.textual_session = mock_session

            result = model.get_text_embedding("test")

            norm = np.linalg.norm(result, axis=1)
            np.testing.assert_array_almost_equal(norm, [1.0])


class TestLifecycle:
    """Tests for session lifecycle helpers."""

    def test_close_releases_sessions(self):
        """Test that close clears session references."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_size": 224, "context_length": 77}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(config, f)

            model = OnnxClip(model_dir=tmpdir, device="cpu", silent=True)
            model.visual_session = MagicMock()
            model.textual_session = MagicMock()

            model.close()

            assert model.visual_session is None
            assert model.textual_session is None
