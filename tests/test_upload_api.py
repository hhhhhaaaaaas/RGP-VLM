from io import BytesIO
import json
import threading
import zipfile

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from courtroom_bench.pipeline.api import create_app
from courtroom_bench.pipeline.core import Prediction
from test_pipeline import pipeline, Recognizer


def image_bytes():
    data = BytesIO()
    Image.new("RGB", (200, 120), "white").save(data, format="PNG")
    return data.getvalue()


def upload(client, count=3, **overrides):
    files = [("files", (f"{i}.png", image_bytes(), "image/png")) for i in range(count)]
    data = {"timestamps_ms": json.dumps([i * 500 for i in range(count)]), "tasks": "B3", "k": "3"}
    data.update(overrides)
    return client.post("/api/analyze", files=files, data=data)


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app({"output_dir": str(tmp_path)}, pipeline())) as client:
        yield client


def test_full_upload_annotations_crops_json_and_download(client):
    assert client.get("/").status_code == 200
    assert client.get("/health").json()["status"] == "ready"
    response = upload(client)
    assert response.status_code == 200, response.text
    result = response.json()
    assert len(result["alerts"]) == 1
    assert result["alerts"][0]["confirmed_at_ms"] == 1000
    assert len(result["request_id"]) == 32
    for frame in result["frames"]:
        annotated = client.get(frame["annotated_url"])
        assert annotated.status_code == 200
        with Image.open(BytesIO(annotated.content)) as im:
            assert im.size == (200, 120)
        assert client.get(frame["persons"][0]["crop_url"]).status_code == 200
    bundle = client.get(result["download_url"])
    assert bundle.status_code == 200
    with zipfile.ZipFile(BytesIO(bundle.content)) as archive:
        assert len(archive.namelist()) == 7
        assert json.loads(archive.read("result.json"))["request_id"] == result["request_id"]
        assert all(not p.startswith("/") and ".." not in p for p in archive.namelist())


@pytest.mark.parametrize("overrides", [{"timestamps_ms": "[500,0,1000]"}, {"timestamps_ms": "[0,0,0]"},
                                      {"timestamps_ms": "[]"}, {"timestamps_ms": "null"},
                                      {"timestamps_ms": "[0,true,1000]"}, {"timestamps_ms": "[0,NaN,1000]"},
                                      {"timestamps_ms": json.dumps([0, 1, 10**1000])},
                                      {"tasks": "B9"}, {"tasks": "B3,B3"}, {"k": "0"}, {"k": "31"}])
def test_request_validation(client, overrides):
    assert upload(client, **overrides).status_code == 422


def test_request_runs_are_isolated(client):
    one, two = upload(client, count=2).json(), upload(client, count=2).json()
    assert one["request_id"] != two["request_id"]
    assert not one["alerts"] and not two["alerts"]


def test_broken_image(client):
    response = client.post("/api/analyze", files=[("files", ("bad.png", b"not an image", "image/png"))],
                           data={"timestamps_ms": "[0]", "tasks": "B3"})
    assert response.status_code == 422


def test_frame_byte_and_pixel_limits(tmp_path):
    for limits, status in [({"max_frames": 1}, 422), ({"max_file_bytes": 5}, 413),
                           ({"max_total_bytes": len(image_bytes()) + 1}, 413), ({"max_pixels": 100}, 422)]:
        with TestClient(create_app({"output_dir": str(tmp_path), "limits": limits}, pipeline())) as client:
            assert upload(client, count=2).status_code == status


def test_auth_applies_to_results_too(tmp_path, monkeypatch):
    monkeypatch.setenv("RGP_TEST_KEY", "local-test-secret")
    with TestClient(create_app({"output_dir": str(tmp_path), "api_key_env": "RGP_TEST_KEY"}, pipeline())) as client:
        assert upload(client).status_code == 401
        client.headers["X-API-Key"] = "local-test-secret"
        result = upload(client).json()
        client.headers.pop("X-API-Key")
        assert client.get(result["download_url"]).status_code == 401


def test_uploaded_filename_is_not_a_filesystem_path(client, tmp_path):
    response = client.post("/api/analyze", files=[("files", ("../../outside.png", image_bytes(), "image/png"))],
                           data={"timestamps_ms": "[0]", "tasks": "B3"})
    result = response.json()
    assert response.status_code == 200
    assert result["frames"][0]["source_name"] == "outside.png"
    assert client.get("/api/results/not-a-request/result.json").status_code == 404
    assert client.get(f"/api/results/{result['request_id']}/%2e%2e/other/result.json").status_code == 404


def test_busy_worker_rejects_parallel_analysis(tmp_path):
    entered, released = threading.Event(), threading.Event()

    class Blocking(Recognizer):
        def predict(self, image, task):
            entered.set()
            assert released.wait(timeout=8)
            return Prediction("present")

    with TestClient(create_app({"output_dir": str(tmp_path)}, pipeline(Blocking()))) as client:
        responses = []
        worker = threading.Thread(target=lambda: responses.append(upload(client, count=1)))
        worker.start()
        try:
            assert entered.wait(timeout=5)
            assert upload(client, count=1).status_code == 429
        finally:
            released.set()
            worker.join(timeout=8)
        assert responses[0].status_code == 200
