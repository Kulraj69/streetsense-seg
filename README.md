# Streetsense

Instance segmentation on live public traffic cameras. YOLOv8n-seg (ONNX) runs on CPU through onnxruntime and OpenCV, no torch at runtime, about 100 ms per frame.

Feeds: the NYC DOT public camera API (https://webcams.nyctmc.org/api/cameras). The API needs no key or login, but NYC DOT says developers using the cameras through a data feed must sign its data-sharing agreement (https://webcams.nyctmc.org/subscribers). Read NOTICE before running this or publishing any frames. Polite polling: about 1 frame per second per camera. Nothing is recorded; frames are processed in memory.

## Run
    python -m venv .venv && . .venv/bin/activate
    pip install onnxruntime opencv-python-headless numpy pytest
    python -m streetsense.scan            # freshness + ranking of all online cameras -> scan.json (~85 s)
    python -m streetsense.server 8092 6   # live dashboard for the 6 busiest cameras
    python -m streetsense.reel 30         # vertical 1080x1920 clip for a reel -> out/reel.mp4
    python -m pytest tests               # vehicle tests need your own street-scene JPEG at tests/sample.jpg (gitignored)

## Notes
- "Online" in the DOT list is not "fresh": scan.py fetches every camera twice 20 s apart and keeps only cameras whose frame changed.
- The reel leaves the top half empty for a talking head.
- Model: models/yolov8n-seg.onnx, exported from Ultralytics YOLOv8n-seg (COCO). Ultralytics models are AGPL-3.0, so keep this repo's source open if you ever host it publicly.
- Camera frames and the out/ folder are not part of this repo. Do not commit DOT frames.
- Not for identifying people. Detection only; no tracking, faces or plates.
