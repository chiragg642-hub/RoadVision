# RoadVision inspection studio

A local demo interface for reviewing road photos and videos with the trained YOLO11 model. The React app uploads media to a FastAPI service, which samples video frames, detects defects, produces annotated media, and provides a CSV report with confidence and timestamps. Findings are intended for human review.

## Requirements

- Python 3.10+
- Node.js 18+
- Trained Ultralytics weights (`best.pt`)

## Configure the model

Put the trained checkpoint at `models/best.pt`, or set `MODEL_PATH` in `backend/.env` to its full path. Start from `backend/.env.example`.

## Start the API

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --port 8000
```

The API documentation is available at `http://localhost:8000/docs`.

## Start the web app

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite forwards API and annotated-media requests to FastAPI on port 8000.

## Notes

- Video inference samples frames at 5 frames per second by default and writes an H.264-encoded MP4 for browser playback. The `imageio-ffmpeg` dependency provides the encoder. During analysis, the frontend shows progress based on processed video frames. Change `VIDEO_SAMPLE_FPS` in `backend/.env` to adjust sampling.
- Upload size defaults to 500 MB and video duration to 10 minutes. Configure `MAX_UPLOAD_MB` and `MAX_VIDEO_SECONDS` for the machine running the API.
- Analysis output is stored in `backend/data/outputs` so the result can be previewed and its CSV downloaded. Uploaded source files are removed after each request.
- For local GPU inference, install the PyTorch build appropriate for the machine before installing Ultralytics, following the PyTorch installation selector.
