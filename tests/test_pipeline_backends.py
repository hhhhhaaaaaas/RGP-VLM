import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from courtroom_bench.pipeline.backends import ROOT, LocalVLM, YoloDetector, load_task_prompts


def test_prompts_match_original_training_instructions():
    source = ROOT / "datasets/courtroom_v1/prompts.json"
    raw = json.loads(source.read_text(encoding="utf-8"))
    prompts, selected = load_task_prompts(source)
    assert len(prompts) == 8
    assert prompts["B3"] == raw["吸烟"][0]["prompt"]
    assert selected["B3"]["sha256"] == hashlib.sha256(prompts["B3"].encode()).hexdigest()
    assert selected["B6"]["variant_index"] == 0
    other, _ = load_task_prompts(source, {"B6": 1})
    assert other["B6"] == raw["喝水"][1]["prompt"]


@pytest.mark.parametrize("variants", [{"B6": -1}, {"B6": True}, {"B6": 100}, {"B9": 0}])
def test_invalid_prompt_selection_fails_at_startup(variants):
    with pytest.raises(ValueError):
        load_task_prompts(ROOT / "datasets/courtroom_v1/prompts.json", variants)


def test_missing_weights_fail_without_importing_models(tmp_path):
    with pytest.raises(FileNotFoundError):
        YoloDetector(tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        LocalVLM(tmp_path / "missing_model")
    with pytest.raises(FileNotFoundError):
        LocalVLM(tmp_path, tmp_path / "missing_adapter")


@pytest.mark.parametrize("original", [None, "GPU-test-visible-device"])
@pytest.mark.parametrize("fails", [False, True])
def test_cpu_yolo_cannot_hide_gpu_from_vlm(monkeypatch, original, fails):
    if original is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", original)

    class Model:
        def predict(self, **kwargs):
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            if fails:
                raise RuntimeError("detector failure")
            return [SimpleNamespace(boxes=None)]

    detector = object.__new__(YoloDetector)
    detector.model, detector.device = Model(), "cpu"
    detector.confidence, detector.image_size, detector.class_ids = 0.25, 640, None
    if fails:
        with pytest.raises(RuntimeError):
            detector.detect(None)
    else:
        assert detector.detect(None) == []
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == original
