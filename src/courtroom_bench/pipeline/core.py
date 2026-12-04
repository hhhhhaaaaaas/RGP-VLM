"""Request-local camera/person association and consecutive-positive confirmation."""
from dataclasses import asdict, dataclass, field
import hashlib
import json
import logging
import math
from pathlib import Path
import time

from PIL import Image, ImageDraw, ImageFont

LOG = logging.getLogger(__name__)

TASKS = {"B1": "玩手机", "B2": "打电话", "B3": "吸烟", "B4": "起身离席",
         "B5": "坐姿不端正", "B6": "喝水", "B7": "疑似瞌睡", "B8": "激烈行为"}


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    class_id: int
    score: float


@dataclass(frozen=True)
class Frame:
    image: Image.Image
    timestamp_ms: float
    name: str


@dataclass(frozen=True)
class Prediction:
    status: str
    raw_response: str = ""
    reason: str | None = None


def parse_prediction(text):
    """Invalid output is unassessable, never silently converted to absent."""
    try:
        result = json.loads(text)
    except (ValueError, TypeError):
        return Prediction("unassessable", str(text)[:4096], "invalid_json")
    if not isinstance(result, dict) or set(result) != {"是否违规"} or result["是否违规"] not in ("有违规", "无违规"):
        return Prediction("unassessable", text[:4096], "invalid_schema")
    return Prediction("present" if result["是否违规"] == "有违规" else "absent", text)


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def clipped_box(box, size):
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        return None
    w, h = size
    result = (max(0, min(w, math.floor(box[0]))), max(0, min(h, math.floor(box[1]))),
              max(0, min(w, math.ceil(box[2]))), max(0, min(h, math.ceil(box[3]))))
    return result if result[2] > result[0] and result[3] > result[1] else None


def normalized(box, size):
    return tuple(value / size[index % 2] for index, value in enumerate(box))


@dataclass(frozen=True)
class PipelineSettings:
    camera_class: int = 1
    camera_anchor: tuple[float, float] = (0.75, 0.25)
    camera_iou: float = 0.8
    person_iou: float = 0.3
    crop_margin: float = 0.1
    min_crop_side: int = 24
    max_gap_ms: float = 1500.0
    max_people: int = 8
    max_calls: int = 512

    def __post_init__(self):
        if self.camera_class not in (0, 1, 2):
            raise ValueError("camera_class must be a people-containing view: 0, 1 or 2")
        if len(self.camera_anchor) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in self.camera_anchor):
            raise ValueError("camera_anchor must contain two normalized coordinates")
        if not 0 < self.camera_iou <= 1 or not 0 < self.person_iou <= 1:
            raise ValueError("IoU thresholds must be in (0, 1]")
        if not 0 <= self.crop_margin <= 0.5 or self.min_crop_side < 1:
            raise ValueError("Invalid crop margin or minimum size")
        if not math.isfinite(self.max_gap_ms) or self.max_gap_ms <= 0 or self.max_people < 1 or self.max_calls < 1:
            raise ValueError("Invalid gap or inference budget")


@dataclass
class Run:
    count: int = 0
    evidence: list = field(default_factory=list)


@dataclass
class Track:
    identifier: int
    box: tuple
    runs: dict = field(default_factory=dict)


class Associator:
    """Only unique mutual IoU matches survive. No reidentification after a miss."""
    def __init__(self, threshold):
        self.threshold, self.tracks, self.next_id = threshold, [], 1

    def reset(self):
        self.tracks = []

    def update(self, boxes):
        edges = {j: [i for i, track in enumerate(self.tracks) if iou(track.box, box) >= self.threshold]
                 for j, box in enumerate(boxes)}
        degree = {i: sum(i in candidates for candidates in edges.values()) for i in range(len(self.tracks))}
        current = []
        for j, box in enumerate(boxes):
            candidates = edges[j]
            if len(candidates) == 1 and degree[candidates[0]] == 1:
                track = self.tracks[candidates[0]]
                track.box = box
            else:
                track = Track(self.next_id, box)
                self.next_id += 1
            current.append(track)
        self.tracks = current
        return current


def annotate(image, camera, people, status):
    image = image.copy().convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(12, min(image.size) // 50))
    except OSError:
        font = ImageFont.load_default()

    def label(box, text, color):
        draw.rectangle(box, outline=color, width=max(2, image.width // 500))
        x, y = box[:2]
        bounds = draw.textbbox((0, 0), text, font=font)
        width, height = bounds[2] + 8, bounds[3] - bounds[1] + 8
        x, y = max(0, min(x, image.width - width)), max(0, y - height)
        draw.rectangle((x, y, min(image.width, x + width), y + height), fill=color)
        draw.text((x + 4, y + 3 - bounds[1]), text, fill="black", font=font)

    if camera:
        draw.rectangle(camera, outline="cyan", width=2)
    for person in people:
        items = person["behaviors"]
        confirmed = any(v["confirmed"] for v in items.values())
        pending = any(v["status"] == "present" for v in items.values())
        unknown = any(v["status"] == "unassessable" for v in items.values())
        color = "#ff5757" if confirmed else "#ffbf47" if pending or unknown else "#71dd8a"
        terms = [f"{task}:{v['run_length']}/{v['required_frames']}" for task, v in items.items() if v["status"] == "present"]
        terms += [f"{task}:?" for task, v in items.items() if v["status"] == "unassessable"]
        label(person["box"], f"P{person['track_id']} " + (" ".join(terms) or "no target"), color)
    if not people:
        draw.rectangle((0, 0, min(500, image.width), 25), fill="black")
        draw.text((4, 4), status, fill="white", font=font)
    return image


class Pipeline:
    def __init__(self, camera_detector, person_detector, recognizer, settings=None):
        self.camera_detector = camera_detector
        self.person_detector = person_detector
        self.recognizer = recognizer
        self.settings = settings or PipelineSettings()

    def analyze(self, frames, tasks, k, destination):
        if not frames or not tasks or len(set(tasks)) != len(tasks) or any(t not in TASKS for t in tasks):
            raise ValueError("Provide frames and distinct known task IDs")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 30:
            raise ValueError("K must be an integer between 1 and 30")
        times = [f.timestamp_ms for f in frames]
        if any(not math.isfinite(t) or t < 0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Timestamps must be finite, nonnegative and strictly increasing in upload order")
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "annotated").mkdir(exist_ok=True)
        (destination / "crops").mkdir(exist_ok=True)
        associator = Associator(self.settings.person_iou)
        records, alerts, calls = [], [], 0
        previous_camera, previous_size, previous_time = None, None, None
        started = time.monotonic()
        for number, frame in enumerate(frames):
            image = frame.image.convert("RGB")
            reset_reasons = []
            camera_box, people, status = None, [], "ok"
            if previous_time is not None and frame.timestamp_ms - previous_time > self.settings.max_gap_ms:
                associator.reset()
                reset_reasons.append("timestamp_gap")
            if previous_size is not None and image.size != previous_size:
                associator.reset()
                previous_camera = None
                reset_reasons.append("image_size_changed")
            try:
                detections = self.camera_detector.detect(image)
                anchor = (image.width * self.settings.camera_anchor[0], image.height * self.settings.camera_anchor[1])
                candidates = []
                for detection in detections:
                    box = clipped_box(detection.box, image.size)
                    if (box and detection.class_id == self.settings.camera_class
                            and box[0] <= anchor[0] < box[2] and box[1] <= anchor[1] < box[3]):
                        candidates.append((detection, box))
                if len(candidates) != 1:
                    status = "camera_missing" if not candidates else "camera_ambiguous"
                else:
                    camera_detection, camera_box = candidates[0]
                    current_camera = normalized(camera_box, image.size)
                    if previous_camera is not None and iou(previous_camera, current_camera) < self.settings.camera_iou:
                        associator.reset()
                        reset_reasons.append("camera_layout_changed")
                    previous_camera = current_camera
                    tile = image.crop(camera_box)
                    person_detections = []
                    for detection in self.person_detector.detect(tile):
                        box = clipped_box(detection.box, tile.size)
                        if box and detection.class_id == 0:
                            person_detections.append((detection, box))
                    if len(person_detections) > self.settings.max_people:
                        status = "person_limit_exceeded"
                    elif not person_detections:
                        status = "person_missing"
                    else:
                        tracks = associator.update([normalized(box, tile.size) for _, box in person_detections])
                        for (detection, box), track in zip(person_detections, tracks):
                            margin_x = (box[2] - box[0]) * self.settings.crop_margin
                            margin_y = (box[3] - box[1]) * self.settings.crop_margin
                            crop_box = clipped_box((box[0] - margin_x, box[1] - margin_y, box[2] + margin_x, box[3] + margin_y), tile.size)
                            crop = tile.crop(crop_box)
                            crop_name = f"crops/frame_{number:04d}_person_{track.identifier:04d}.jpg"
                            crop.save(destination / crop_name, quality=95)
                            original_box = [box[0] + camera_box[0], box[1] + camera_box[1], box[2] + camera_box[0], box[3] + camera_box[1]]
                            evidence = {"frame_index": number, "timestamp_ms": frame.timestamp_ms, "crop": crop_name}
                            behaviors = {}
                            for task in tasks:
                                if min(crop.size) < self.settings.min_crop_side:
                                    prediction = Prediction("unassessable", reason="crop_too_small")
                                elif calls >= self.settings.max_calls:
                                    prediction = Prediction("unassessable", reason="vlm_call_limit")
                                else:
                                    calls += 1
                                    try:
                                        prediction = self.recognizer.predict(crop, task)
                                        if prediction.status not in ("present", "absent", "unassessable"):
                                            prediction = Prediction("unassessable", reason="invalid_backend_status")
                                    except Exception:
                                        LOG.exception("Recognition failed: frame=%s person=%s task=%s", number, track.identifier, task)
                                        prediction = Prediction("unassessable", reason="recognizer_error")
                                run = track.runs.setdefault(task, Run())
                                if prediction.status == "present":
                                    run.count += 1
                                    run.evidence = (run.evidence + [dict(evidence)])[-k:]
                                else:
                                    run.count, run.evidence = 0, []
                                confirmed = run.count >= k
                                behaviors[task] = {"name": TASKS[task], "status": prediction.status,
                                                   "label": {"present": "有违规", "absent": "无违规"}.get(prediction.status),
                                                   "reason": prediction.reason, "raw_response": prediction.raw_response[:4096],
                                                   "run_length": run.count, "required_frames": k, "confirmed": confirmed}
                                if run.count == k:
                                    alerts.append({"alert_id": len(alerts) + 1, "track_id": track.identifier,
                                                   "task_id": task, "task_name": TASKS[task],
                                                   "first_positive_ms": run.evidence[0]["timestamp_ms"],
                                                   "confirmed_at_ms": frame.timestamp_ms, "evidence": list(run.evidence)})
                            people.append({"track_id": track.identifier, "box": original_box,
                                           "camera_local_box": list(box), "detector_confidence": float(detection.score),
                                           "crop": crop_name, "behaviors": behaviors})
            except Exception:
                LOG.exception("Frame processing failed: frame=%s", number)
                # Detector failure is visible in the response and cannot retain a partial positive run.
                status, camera_box, people = "detector_error", None, []
                alerts = [a for a in alerts if a["confirmed_at_ms"] != frame.timestamp_ms]
            if status != "ok":
                associator.reset()
                previous_camera = None
                reset_reasons.append(status)
            filename = f"annotated/frame_{number:04d}.jpg"
            annotate(image, camera_box, people, status).save(destination / filename, quality=95)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            records.append({"frame_index": number, "source_name": frame.name, "timestamp_ms": frame.timestamp_ms,
                            "image_size": list(image.size), "image_pixel_sha256": digest,
                            "status": status, "reset_reasons": reset_reasons, "camera_box": list(camera_box) if camera_box else None,
                            "persons": people, "annotated_image": filename})
            previous_time, previous_size = frame.timestamp_ms, image.size
        result = {"schema_version": "1.0", "tasks": {t: TASKS[t] for t in tasks}, "confirmation_frames": k,
                  "settings": asdict(self.settings),
                  "frame_count": len(frames), "frames": records, "alerts": alerts,
                  "vlm_calls": calls, "elapsed_seconds": time.monotonic() - started,
                  "association": "unique mutual IoU; request-local anonymous tracks; a miss retires a track",
                  "timestamp_basis": "client-supplied milliseconds; image files do not establish capture chronology"}
        (destination / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result
