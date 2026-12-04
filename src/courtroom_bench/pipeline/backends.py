"""Concrete YOLO and local Qwen/LoRA adapters; no weights bundled or downloaded."""
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

from .core import Detection, TASKS, parse_prediction

ROOT = Path(__file__).resolve().parents[3]


def local_path(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def load_task_prompts(source, variants=None):
    raw = json.loads(local_path(source).read_text(encoding="utf-8"))
    variants = variants or {}
    if any(task not in TASKS for task in variants):
        raise ValueError("Unknown task in prompt_variants")
    prompts, selection = {}, {}
    for task, name in TASKS.items():
        index = variants.get(task, 0)
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"Prompt variant for {task} must be a nonnegative integer")
        try:
            prompt = raw[name][index]["prompt"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError(f"Missing prompt variant {index} for {task}") from error
        if not isinstance(prompt, str) or "<image>" not in prompt:
            raise ValueError(f"Prompt for {task} must be a string containing <image>")
        prompts[task] = prompt
        selection[task] = {"variant_index": index, "sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    return prompts, selection


class YoloDetector:
    def __init__(self, weights, device="cpu", confidence=0.25, class_ids=None, image_size=640):
        path = local_path(weights)
        if not path.is_file():
            raise FileNotFoundError(f"Detector checkpoint must already exist: {path}")
        import torch
        from ultralytics import YOLO

        self.model = YOLO(str(path))
        value = str(device)
        if value.isdigit():
            value = "cuda:" + value
        if value != "cpu" and not (value.startswith("cuda:") and value[5:].isdigit()):
            raise ValueError("YOLO device must be cpu or one visible CUDA index, e.g. 0 or cuda:0")
        # Passing a torch.device bypasses Ultralytics' environment mutation.
        # Merely restoring the variable later is too late if CUDA was first
        # initialized while hidden during a CPU detector call.
        self.device = torch.device(value)
        self.confidence, self.class_ids = confidence, class_ids
        self.image_size = image_size

    def detect(self, image):
        # Ultralytics select_device('cpu') sets CUDA_VISIBLE_DEVICES=-1. Restore
        # the caller's device selection before loading/running the shared VLM.
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            result = self.model.predict(source=image, device=self.device, conf=self.confidence,
                                        imgsz=self.image_size, classes=self.class_ids, verbose=False)[0]
        finally:
            if visible_devices is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices
        if result.boxes is None:
            return []
        return [Detection(tuple(box), int(category), float(score))
                for box, category, score in zip(result.boxes.xyxy.cpu().tolist(),
                                                result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist())]


class LocalVLM:
    """Reuse the original LLaMA-Factory template and optional unmerged PEFT adapter."""
    def __init__(self, model_path, adapter_path=None, prompts_path="datasets/courtroom_v1/prompts.json",
                 prompt_variants=None, dtype="bfloat16", image_max_pixels=589824):
        model_path = local_path(model_path)
        if not model_path.is_dir():
            raise FileNotFoundError("VLM base-model directory must already exist on the inference server")
        if adapter_path and not (local_path(adapter_path) / "adapter_model.safetensors").is_file():
            raise FileNotFoundError("LoRA directory must contain adapter_model.safetensors")
        self.prompts, self.prompt_selection = load_task_prompts(prompts_path, prompt_variants)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("A visible CUDA GPU is required for the local VLM; check CUDA_VISIBLE_DEVICES")
        sys.path.insert(0, str(ROOT / "third_party/LLaMA-Factory/src"))
        from llamafactory.chat import ChatModel

        self.chat = ChatModel({"model_name_or_path": str(model_path), "template": "qwen3_vl_nothink",
                               "infer_dtype": dtype, "image_max_pixels": image_max_pixels,
                               "flash_attn": "sdpa", "stage": "sft", "finetuning_type": "lora",
                               "do_sample": False, "num_beams": 1, "max_new_tokens": 64,
                               "repetition_penalty": 1.0})
        if adapter_path:
            from peft import PeftModel
            self.chat.engine.model = PeftModel.from_pretrained(self.chat.engine.model, str(local_path(adapter_path)), is_trainable=False)
        model = self.chat.engine.model
        if any(str(device) in ("cpu", "disk") for device in getattr(model, "hf_device_map", {}).values()):
            raise RuntimeError("VLM was offloaded to CPU/disk; select sufficient free GPU memory before serving")
        model.eval()
        generation = model.generation_config
        generation.do_sample, generation.num_beams = False, 1
        generation.temperature, generation.top_p, generation.top_k = 1.0, 1.0, 50
        # Match the recorded evaluator: don't allow checkpoint sampling defaults to override greedy decoding.
        model.generate = functools.partial(model.generate, use_model_defaults=False)

    def predict(self, image, task):
        response = self.chat.chat([{"role": "user", "content": self.prompts[task]}], images=[image],
                                  do_sample=False, num_beams=1, max_new_tokens=64, repetition_penalty=1.0)[0]
        return parse_prediction(response.response_text)


def build_pipeline(config):
    from .core import Pipeline, PipelineSettings

    region = config["models"]["camera"]
    person = config["models"]["person"]
    vlm = config["models"]["vlm"]
    camera = YoloDetector(region["weights"], region.get("device", "cpu"), region.get("confidence", 0.25), image_size=region.get("image_size", 640))
    persons = YoloDetector(person["weights"], person.get("device", "cpu"), person.get("confidence", 0.25), class_ids=[0], image_size=person.get("image_size", 640))
    recognizer = LocalVLM(**vlm)
    pipeline = Pipeline(camera, persons, recognizer, PipelineSettings(**config.get("pipeline", {})))
    pipeline.model_metadata = {"recognizer": "local Qwen3-VL via LLaMA-Factory", "adapter_enabled": bool(vlm.get("adapter_path")),
                               "base_model": local_path(vlm["model_path"]).name,
                               "adapter_checkpoint": local_path(vlm["adapter_path"]).name if vlm.get("adapter_path") else None,
                               "prompt_selection": recognizer.prompt_selection}
    return pipeline
