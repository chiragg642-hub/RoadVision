from __future__ import annotations

import asyncio
import csv
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Annotated

import cv2
import imageio_ffmpeg
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("ROADVISION_DATA_DIR", BASE_DIR / "data")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
for directory in (UPLOAD_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / ".." / "models" / "best.pt"))).expanduser()
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
SAMPLE_FPS = float(os.getenv("VIDEO_SAMPLE_FPS", "5"))
MAX_VIDEO_SECONDS = int(os.getenv("MAX_VIDEO_SECONDS", "600"))
ALLOWED_SUFFIXES = {".mp4", ".mov", ".webm", ".jpg", ".jpeg", ".png", ".webp"}

app = FastAPI(title="RoadVision API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/media", StaticFiles(directory=OUTPUT_DIR), name="media")
_model = None
_progress: dict[str, tuple[float, dict[str, int | str | None]]] = {}
_progress_lock = threading.Lock()
_PROGRESS_TTL_SECONDS = 1800


def get_model():
    global _model
    if not MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Model weights not found at {MODEL_PATH}. Set MODEL_PATH to your trained best.pt file.",
        )
    if _model is None:
        try:
            from ultralytics import YOLO

            _model = YOLO(str(MODEL_PATH))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Could not load model weights: {exc}") from exc
    return _model


@app.get("/api/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.is_file(), "model_path_configured": str(MODEL_PATH)}


@app.get("/api/progress/{inspection_id}")
def inspection_progress(inspection_id: str):
    try:
        inspection_id = uuid.UUID(hex=inspection_id).hex
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid inspection id.") from exc

    now = time.monotonic()
    with _progress_lock:
        entry = _progress.get(inspection_id)
        if entry is not None and now - entry[0] > _PROGRESS_TTL_SECONDS:
            del _progress[inspection_id]
            entry = None
    if entry is None:
        raise HTTPException(status_code=404, detail="Inspection progress not found.")
    return entry[1]


def _set_progress(
    inspection_id: str,
    stage: str,
    percent: int | None,
    processed_frames: int | None = None,
    total_frames: int | None = None,
) -> None:
    now = time.monotonic()
    state = {
        "stage": stage,
        "percent": percent,
        "processed_frames": processed_frames,
        "total_frames": total_frames,
    }
    with _progress_lock:
        expired = [
            key for key, (updated_at, _) in _progress.items()
            if now - updated_at > _PROGRESS_TTL_SECONDS
        ]
        for key in expired:
            del _progress[key]
        _progress[inspection_id] = (now, state)


@app.post("/api/analyze")
async def analyze(
    file: Annotated[UploadFile, File()],
    conf: Annotated[float, Form()] = 0.35,
    inspection_id: Annotated[str | None, Form()] = None,
):
    suffix = Path(file.filename or "upload").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Use an MP4, MOV, WEBM, JPG, PNG, or WEBP file.")
    if not 0.05 <= conf <= 0.95:
        raise HTTPException(status_code=422, detail="Confidence must be between 0.05 and 0.95.")
    try:
        inspection_id = uuid.UUID(hex=inspection_id).hex if inspection_id else uuid.uuid4().hex
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid inspection id.") from exc
    input_path = UPLOAD_DIR / f"{inspection_id}{suffix}"
    output_ext = ".mp4" if suffix in {".mp4", ".mov", ".webm"} else ".jpg"
    output_path = OUTPUT_DIR / f"{inspection_id}{output_ext}"
    size = 0
    _set_progress(inspection_id, "preparing", None)
    try:
        with input_path.open("wb") as target:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.")
                target.write(chunk)
        _set_progress(inspection_id, "loading_model", None)
        await asyncio.sleep(0)
        model = get_model()
        started = time.perf_counter()
        detections: list[dict] = []
        frames_processed = 0
        if output_ext == ".jpg":
            _set_progress(inspection_id, "processing", None)
            image = cv2.imread(str(input_path))
            if image is None:
                raise HTTPException(status_code=400, detail="The uploaded image could not be read.")
            result = model.predict(image, conf=conf, verbose=False)[0]
            frames_processed = 1
            _collect_detections(result, detections, 0, 0.0)
            cv2.imwrite(str(output_path), result.plot())
            duration = 0.0
            _set_progress(inspection_id, "finalizing", None, 1, 1)
        else:
            capture = cv2.VideoCapture(str(input_path))
            if not capture.isOpened():
                raise HTTPException(status_code=400, detail="The uploaded video could not be opened.")
            fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            total_frames = frame_count or None
            duration = frame_count / fps if frame_count else 0.0
            if duration > MAX_VIDEO_SECONDS:
                capture.release()
                raise HTTPException(status_code=413, detail=f"Video exceeds the {MAX_VIDEO_SECONDS // 60}-minute limit.")
            width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            _set_progress(inspection_id, "processing", 0, 0, total_frames)
            video_writer = imageio_ffmpeg.write_frames(
                str(output_path),
                (width, height),
                pix_fmt_in="bgr24",
                pix_fmt_out="yuv420p",
                fps=fps,
                bitrate="12M",
                codec="libx264",
                macro_block_size=2,
                ffmpeg_log_level="error",
                output_params=["-preset", "veryfast", "-movflags", "+faststart"],
            )
            interval = max(1, round(fps / max(SAMPLE_FPS, 0.1)))
            frame_index = 0
            try:
                video_writer.send(None)
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if frame_index % interval == 0:
                        result = model.predict(frame, conf=conf, verbose=False)[0]
                        _collect_detections(result, detections, frame_index, frame_index / fps)
                        frame = result.plot()
                        frames_processed += 1
                    video_writer.send(frame.tobytes())
                    frame_index += 1
                    percent = min(99, int(frame_index * 100 / frame_count)) if frame_count else None
                    _set_progress(inspection_id, "processing", percent, frame_index, total_frames)
                    await asyncio.sleep(0)
                _set_progress(inspection_id, "finalizing", 99, frame_index, total_frames)
            finally:
                capture.release()
                video_writer.close()
        elapsed = time.perf_counter() - started
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        report_path = OUTPUT_DIR / f"{inspection_id}.csv"
        with report_path.open("w", newline="", encoding="utf-8") as report_file:
            writer = csv.DictWriter(report_file, fieldnames=["class_name", "confidence", "frame", "timestamp"])
            writer.writeheader()
            writer.writerows(detections)
        if output_ext == ".jpg":
            _set_progress(inspection_id, "complete", 100, 1, 1)
        else:
            _set_progress(inspection_id, "complete", 100, frame_index, total_frames)
        return {
            "inspection_id": inspection_id,
            "output_url": f"/media/{output_path.name}",
            "frames_processed": frames_processed,
            "duration_seconds": round(duration, 2),
            "processing_seconds": round(elapsed, 2),
            "detections": detections,
        }
    except HTTPException:
        _set_progress(inspection_id, "failed", None)
        raise
    finally:
        await file.close()
        input_path.unlink(missing_ok=True)


def _collect_detections(result, output: list[dict], frame: int, seconds: float) -> None:
    names = result.names
    boxes = result.boxes
    if boxes is None:
        return
    for box in boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        output.append({
            "class_name": str(names[class_id]),
            "confidence": round(confidence, 4),
            "frame": frame,
            "timestamp": f"{int(seconds // 60):02d}:{seconds % 60:05.2f}",
        })


@app.get("/api/export/{inspection_id}")
def export_report(inspection_id: str):
    if not inspection_id.isalnum():
        raise HTTPException(status_code=400, detail="Invalid inspection id.")
    report = OUTPUT_DIR / f"{inspection_id}.csv"
    if not report.is_file():
        raise HTTPException(status_code=404, detail="Inspection report not found. Run the inspection again to export it.")
    return FileResponse(report, media_type="text/csv", filename=f"roadvision-{inspection_id}.csv")
