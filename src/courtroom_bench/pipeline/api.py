"""Bounded multipart uploads, annotated evidence and per-request result bundles."""
import asyncio
from contextlib import asynccontextmanager
import hmac
from io import BytesIO
import json
import logging
import math
import os
from pathlib import Path
import shutil
import uuid
import warnings
import zipfile

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .backends import ROOT, build_pipeline, local_path
from .core import Frame, TASKS

LOG = logging.getLogger(__name__)


def load_config(path):
    import yaml
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Pipeline configuration must be a YAML mapping")
    return config


def valid_timestamp(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def create_app(config=None, pipeline=None):
    if config is None:
        config = load_config(os.environ.get("RGP_CONFIG", ROOT / "configs/pipeline.example.yaml"))
    limits = {"max_frames": 30, "max_file_bytes": 12 * 1024 * 1024,
              "max_total_bytes": 64 * 1024 * 1024, "max_pixels": 20_000_000}
    limits.update(config.get("limits", {}))
    if any(not isinstance(v, int) or v < 1 for v in limits.values()):
        raise ValueError("Upload limits must be positive integers")
    output = local_path(config.get("output_dir", "outputs/pipeline"))
    api_key = os.environ.get(config.get("api_key_env", "RGP_API_KEY"))
    gate = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app):
        output.mkdir(parents=True, exist_ok=True)
        # Load once; serving before model loading succeeds is intentionally disabled.
        app.state.pipeline = pipeline if pipeline is not None else await run_in_threadpool(build_pipeline, config)
        yield

    app = FastAPI(title="RGP-VLM consecutive-frame analysis", lifespan=lifespan)

    def authorize(x_api_key: str | None = Header(default=None)):
        if api_key and (not x_api_key or not hmac.compare_digest(api_key.encode(), x_api_key.encode())):
            raise HTTPException(401, "A valid X-API-Key header is required")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (Path(__file__).parent / "upload.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        return {"status": "ready", "tasks": TASKS, "max_frames": limits["max_frames"]}

    @app.post("/api/analyze", dependencies=[Depends(authorize)])
    async def analyze(files: list[UploadFile] = File(...), timestamps_ms: str = Form(...),
                      tasks: str = Form("B1,B2,B3,B4,B5,B6,B7,B8"), k: int = Form(3)):
        if gate.locked():
            for upload in files:
                await upload.close()
            raise HTTPException(429, "The inference worker is busy; retry after this request finishes")
        async with gate:
            directory = None
            try:
                if not 1 <= len(files) <= limits["max_frames"]:
                    raise HTTPException(422, f"Upload between 1 and {limits['max_frames']} frames")
                selected = [t.strip() for t in tasks.split(",") if t.strip()]
                if not selected or len(set(selected)) != len(selected) or any(t not in TASKS for t in selected) or not 1 <= k <= 30:
                    raise HTTPException(422, "Invalid task list or K; K must be between 1 and 30")
                try:
                    timestamps = json.loads(timestamps_ms)
                except ValueError:
                    raise HTTPException(422, "timestamps_ms must be a JSON array")
                if (not isinstance(timestamps, list) or len(timestamps) != len(files)
                        or any(not valid_timestamp(t) for t in timestamps)
                        or any(b <= a for a, b in zip(timestamps, timestamps[1:]))):
                    raise HTTPException(422, "Provide one finite, strictly increasing timestamp per uploaded frame")
                frames, total = [], 0
                for upload, timestamp in zip(files, timestamps):
                    data = await upload.read(limits["max_file_bytes"] + 1)
                    total += len(data)
                    if len(data) > limits["max_file_bytes"] or total > limits["max_total_bytes"]:
                        raise HTTPException(413, "Image upload byte limit exceeded")
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("error", Image.DecompressionBombWarning)
                            with Image.open(BytesIO(data)) as source:
                                if source.format not in ("JPEG", "PNG", "WEBP") or source.width * source.height > limits["max_pixels"]:
                                    raise HTTPException(422, "Use JPEG/PNG/WebP within the configured pixel limit")
                                source.load()
                                image = ImageOps.exif_transpose(source).convert("RGB")
                    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombWarning, Image.DecompressionBombError):
                        raise HTTPException(422, "An uploaded file is not a supported, readable image")
                    name = (upload.filename or "frame").replace("\\", "/").rsplit("/", 1)[-1][:150]
                    frames.append(Frame(image, float(timestamp), name))
                request_id = uuid.uuid4().hex
                directory = output / request_id
                result = await run_in_threadpool(app.state.pipeline.analyze, frames, selected, k, directory)
                result["request_id"] = request_id
                result["model"] = getattr(app.state.pipeline, "model_metadata", {})
                result["download_url"] = f"/api/results/{request_id}/bundle.zip"
                for frame in result["frames"]:
                    frame["annotated_url"] = f"/api/results/{request_id}/" + frame["annotated_image"]
                    for person in frame["persons"]:
                        person["crop_url"] = f"/api/results/{request_id}/" + person["crop"]
                (directory / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                with zipfile.ZipFile(directory / "bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                    for path in sorted(directory.rglob("*")):
                        if path.is_file() and path.name != "bundle.zip":
                            bundle.write(path, path.relative_to(directory).as_posix())
                return result
            except HTTPException:
                raise
            except Exception:
                LOG.exception("Analysis request failed")
                if directory is not None and directory.exists():
                    shutil.rmtree(directory)
                raise HTTPException(500, "Analysis failed; inspect the server log")
            finally:
                for upload in files:
                    await upload.close()

    @app.get("/api/results/{request_id}/{asset:path}", dependencies=[Depends(authorize)])
    def artifact(request_id: str, asset: str):
        if len(request_id) != 32 or any(c not in "0123456789abcdef" for c in request_id):
            raise HTTPException(404, "Result not found")
        relative = Path(asset)
        if relative.is_absolute() or ".." in relative.parts or "\\" in asset:
            raise HTTPException(404, "Result not found")
        folder = (output / request_id).resolve()
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise HTTPException(404, "Result not found")
        return FileResponse(path, filename=path.name)

    return app
