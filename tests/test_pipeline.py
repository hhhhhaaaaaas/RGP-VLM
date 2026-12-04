from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import pytest

from courtroom_bench.pipeline.core import (
    Associator, Detection, Frame, Pipeline, PipelineSettings, Prediction, parse_prediction,
)


class Detector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return self.detections


class SequenceDetector:
    def __init__(self, detections):
        self.detections = iter(detections)

    def detect(self, image):
        value = next(self.detections)
        if isinstance(value, Exception):
            raise value
        return value


class Recognizer:
    """Explicit test double, never a selectable service inference mode."""
    def __init__(self, statuses=None):
        self.statuses = iter(statuses) if statuses is not None else None
        self.inputs = []

    def predict(self, image, task):
        self.inputs.append((image.copy(), task))
        status = next(self.statuses) if self.statuses is not None else "present"
        if isinstance(status, Exception):
            raise status
        return Prediction(status)


CAMERA = Detection((0, 0, 200, 120), 1, 0.95)
PERSON = Detection((50, 20, 100, 110), 0, 0.8)


def pipeline(recognizer=None, cameras=None, persons=None, **settings):
    return Pipeline(cameras if cameras is not None else Detector([CAMERA]),
                    persons if persons is not None else Detector([PERSON]),
                    recognizer if recognizer is not None else Recognizer(), PipelineSettings(**settings))


def frames(count, timestamps=None):
    return [Frame(Image.new("RGB", (200, 120), "white"), timestamp, f"{i}.jpg")
            for i, timestamp in enumerate(timestamps or [500 * i for i in range(count)])]


@pytest.mark.parametrize("k", [1, 3, 5])
def test_confirm_once_with_exact_evidence(tmp_path, k):
    result = pipeline().analyze(frames(k + 2), ["B3"], k, tmp_path)
    assert len(result["alerts"]) == 1
    alert = result["alerts"][0]
    assert alert["confirmed_at_ms"] == (k - 1) * 500
    assert len(alert["evidence"]) == k
    assert [e["frame_index"] for e in alert["evidence"]] == list(range(k))
    assert [f["persons"][0]["behaviors"]["B3"]["confirmed"] for f in result["frames"]] == [False] * (k - 1) + [True] * 3
    assert (tmp_path / "result.json").is_file()
    for item in result["frames"]:
        with Image.open(tmp_path / item["annotated_image"]) as im:
            assert im.size == (200, 120)


@pytest.mark.parametrize("middle", ["absent", "unassessable", RuntimeError("backend down")])
def test_negative_unknown_and_backend_errors_break_sequence(tmp_path, middle):
    recognizer = Recognizer(["present", middle, "present", "present", "present"])
    result = pipeline(recognizer).analyze(frames(5), ["B3"], 3, tmp_path)
    assert len(result["alerts"]) == 1
    assert result["alerts"][0]["first_positive_ms"] == 1000
    assert result["alerts"][0]["confirmed_at_ms"] == 2000
    second = result["frames"][1]["persons"][0]["behaviors"]["B3"]
    assert second["run_length"] == 0
    if isinstance(middle, Exception):
        assert second["status"] == "unassessable" and second["reason"] == "recognizer_error"


def test_tasks_have_separate_counters(tmp_path):
    result = pipeline(Recognizer(["present", "absent"] * 3)).analyze(frames(3), ["B1", "B3"], 3, tmp_path)
    assert [a["task_id"] for a in result["alerts"]] == ["B1"]


@pytest.mark.parametrize("missing", [[], RuntimeError("detector down")])
def test_missed_person_retires_track(tmp_path, missing):
    people = SequenceDetector([[PERSON], missing, [PERSON], [PERSON]])
    result = pipeline(persons=people).analyze(frames(4), ["B3"], 3, tmp_path)
    assert not result["alerts"]
    assert result["frames"][2]["persons"][0]["track_id"] != result["frames"][0]["persons"][0]["track_id"]


def test_missing_or_ambiguous_camera_resets_and_no_full_frame_fallback(tmp_path):
    duplicate = Detection((0, 0, 195, 115), 1, 0.7)
    detector = SequenceDetector([[CAMERA], [], [CAMERA], [CAMERA, duplicate], [CAMERA]])
    recognizer = Recognizer()
    result = pipeline(recognizer, cameras=detector).analyze(frames(5), ["B3"], 2, tmp_path)
    assert not result["alerts"]
    assert len(recognizer.inputs) == 3
    assert result["frames"][1]["status"] == "camera_missing"
    assert result["frames"][3]["status"] == "camera_ambiguous"


def test_anchor_selects_target_among_identical_camera_classes(tmp_path):
    left = Detection((0, 0, 90, 120), 1, 0.99)
    right = Detection((100, 0, 200, 120), 1, 0.7)
    person = Detection((20, 20, 60, 100), 0, 0.8)
    result = pipeline(cameras=Detector([left, right]), persons=Detector([person])).analyze(frames(1), ["B3"], 1, tmp_path)
    assert result["frames"][0]["camera_box"] == [100, 0, 200, 120]
    assert result["frames"][0]["persons"][0]["box"] == [120, 20, 160, 100]


def test_layout_change_restarts_count(tmp_path):
    different = Detection((100, 0, 200, 120), 1, 0.9)
    result = pipeline(cameras=SequenceDetector([[CAMERA], [different], [different]])).analyze(frames(3), ["B3"], 3, tmp_path)
    assert not result["alerts"]
    assert "camera_layout_changed" in result["frames"][1]["reset_reasons"]


def test_timestamp_gap_restarts_count(tmp_path):
    result = pipeline(max_gap_ms=600).analyze(frames(3, [0, 500, 2000]), ["B3"], 3, tmp_path)
    assert not result["alerts"]
    assert "timestamp_gap" in result["frames"][2]["reset_reasons"]


def test_different_image_size_restarts_count(tmp_path):
    sequence = frames(2)
    sequence[1] = Frame(Image.new("RGB", (210, 130)), 500, "new_size.jpg")
    result = pipeline().analyze(sequence, ["B3"], 2, tmp_path)
    assert not result["alerts"]
    assert "image_size_changed" in result["frames"][1]["reset_reasons"]


def test_multiple_people_never_share_counts(tmp_path):
    second = Detection((125, 20, 175, 110), 0, 0.8)
    result = pipeline(persons=Detector([PERSON, second])).analyze(frames(3), ["B3"], 3, tmp_path)
    assert len(result["alerts"]) == 2
    assert len({a["track_id"] for a in result["alerts"]}) == 2
    assert all(len(a["evidence"]) == 3 for a in result["alerts"])


def test_ambiguous_person_association_creates_new_tracks():
    associator = Associator(0.2)
    initial = associator.update([(0, 0, 0.6, 1), (0.4, 0, 1, 1)])
    current = associator.update([(0.2, 0, 0.8, 1)])
    assert current[0].identifier not in {t.identifier for t in initial}


def test_detection_order_can_change_without_swapping_person_identity():
    associator = Associator(0.3)
    a, b = (0, 0, 0.3, 1), (0.7, 0, 1, 1)
    first = associator.update([a, b])
    second = associator.update([b, a])
    assert [t.identifier for t in second] == [first[1].identifier, first[0].identifier]


def test_small_crop_and_budget_are_unassessable(tmp_path):
    small = Detection((2, 2, 8, 8), 0, 0.9)
    result = pipeline(persons=Detector([small])).analyze(frames(1), ["B3"], 1, tmp_path / "small")
    assert result["vlm_calls"] == 0 and not result["alerts"]
    result = pipeline(max_calls=1).analyze(frames(3), ["B3"], 3, tmp_path / "budget")
    assert result["vlm_calls"] == 1 and not result["alerts"]
    assert result["frames"][1]["persons"][0]["behaviors"]["B3"]["reason"] == "vlm_call_limit"


def test_person_limit_resets_instead_of_dropping_people(tmp_path):
    result = pipeline(persons=Detector([PERSON, PERSON]), max_people=1).analyze(frames(1), ["B3"], 1, tmp_path)
    assert result["frames"][0]["status"] == "person_limit_exceeded"
    assert not result["alerts"] and not result["frames"][0]["persons"]


@pytest.mark.parametrize("value", ["not json", '{"是否违规":"疑似"}', '{"是否违规":"无违规","other":1}', '[]', 'null'])
def test_invalid_model_output_is_unknown(value):
    assert parse_prediction(value).status == "unassessable"


@pytest.mark.parametrize("value,status", [('有违规', 'present'), ('无违规', 'absent')])
def test_valid_model_output(value, status):
    assert parse_prediction(json.dumps({"是否违规": value})).status == status


@pytest.mark.parametrize("times", [[0, 0], [10, 0], [0, float('inf')], [0, float('nan')], [-1, 0]])
def test_invalid_timestamps_rejected_before_inference(tmp_path, times):
    with pytest.raises(ValueError):
        pipeline().analyze(frames(2, times), ["B3"], 3, tmp_path)


def test_pipeline_calls_do_not_share_temporal_state(tmp_path):
    p = pipeline()
    assert not p.analyze(frames(2), ["B3"], 3, tmp_path / "one")["alerts"]
    assert not p.analyze(frames(2), ["B3"], 3, tmp_path / "two")["alerts"]
