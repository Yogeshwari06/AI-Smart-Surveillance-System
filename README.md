# AI Smart Surveillance System

A starter project for an AI-powered surveillance system using:
- Frontend: HTML, CSS, JavaScript
- Backend: Python Flask
- AI: YOLOv8 and OpenCV

## Features

- Real-time person detection using YOLOv8
- Live video streaming with bounding boxes
- Web-based interface
- Lightweight and beginner-friendly implementation

## Folder structure

- `frontend/`: static client UI
  - `css/styles.css`
  - `js/app.js`
  - `index.html`
- `backend/`: Flask application and detection helper code
  - `app.py`
  - `detection.py`
  - `videos/`: sample video files
    - `sample.mp4`: place your CCTV sample video here
- `ai/`: YOLOv8 and OpenCV AI helpers
  - `yolo_handler.py`
  - `video_processor.py`
  - `models/`: YOLO weights location
- `requirements.txt`: Python dependencies
- `.gitignore`

## Installation

Open a terminal in the project root and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the backend

```powershell
python .\backend\app.py
```

Then open `http://localhost:5000/` in your browser.

**Note**: Place a sample CCTV video file named `sample.mp4` in `backend/videos/` before running. The video will loop continuously with person detection applied.

The app will automatically start processing the video and display detected persons with bounding boxes.

## YOLOv8 model weights

The yolov8n.pt model is automatically downloaded on first run to `ai/models/yolov8n.pt`.

## Standalone video processing

For testing detection without the web interface:

```powershell
python .\ai\video_processor.py
```

This will process the `backend/videos/sample.mp4` file in a loop. Press 'q' to quit the OpenCV window.

## Notes

- The system detects only persons (class 0 in COCO dataset).
- Video feed is streamed as MJPEG for real-time display.
- Ensure camera permissions are granted for video access.
