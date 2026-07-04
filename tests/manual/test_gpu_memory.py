import gc
import os
import subprocess
import time

import onnxruntime as ort
import pytest
from PIL import Image

from onnx_clip import OnnxClip

MODEL_DIR = os.environ.get("ONNX_CLIP_MODEL_DIR")
TEXT = "a photo of a cat"
ITERATIONS = int(os.environ.get("ONNX_CLIP_GPU_ITERS", "25"))
GPU_DELTA_LIMIT_MB = int(os.environ.get("ONNX_CLIP_GPU_DELTA_LIMIT_MB", "512"))


def _query_gpu_memory_mb() -> int:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    values = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not values:
        raise RuntimeError("nvidia-smi returned no GPU memory information.")
    return int(values[0])


@pytest.mark.skipif(
    not MODEL_DIR or not os.path.exists(MODEL_DIR), reason="ONNX_CLIP_MODEL_DIR not set or does not exist"
)
def test_cuda_memory_is_stable():
    ort.preload_dlls(directory="")

    baseline = _query_gpu_memory_mb()
    model = OnnxClip(model_dir=MODEL_DIR, device="cuda", silent=True)

    assert model.visual_session is not None
    assert model.textual_session is not None
    assert "CUDAExecutionProvider" in model.visual_session.get_providers()
    assert "CUDAExecutionProvider" in model.textual_session.get_providers()

    image = Image.new("RGB", (224, 224), color="white")
    model.get_image_embedding(image)
    model.get_text_embedding([TEXT])

    warm_usage = _query_gpu_memory_mb()
    peak_usage = warm_usage

    for _ in range(ITERATIONS):
        model.get_image_embedding(image)
        model.get_text_embedding([TEXT])
        peak_usage = max(peak_usage, _query_gpu_memory_mb())

    model.close()
    del model
    gc.collect()
    time.sleep(1.0)
    final_usage = _query_gpu_memory_mb()

    assert peak_usage - warm_usage <= GPU_DELTA_LIMIT_MB
    assert final_usage - baseline <= GPU_DELTA_LIMIT_MB
