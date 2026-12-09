# Streetsense

Instance segmentation on live public traffic cameras. YOLOv8n-seg (ONNX) runs on CPU through onnxruntime and OpenCV, no torch at runtime, about 100 ms per frame.

Feeds: Singapore LTA traffic images via data.gov.sg (Singapore Open Data Licence v1.0, attribution shown in the dashboard footer), plus upload / camera-URL mode and a CC0 sample clip. Nothing is recorded; frames are processed in memory. An optional NYC DOT mode (SOURCE=nyc) exists for local use only and is not used in the public demo.

## Run
    python -m venv .venv && . .venv/bin/activate
    pip install onnxruntime opencv-python-headless numpy pytest
    python -m streetsense.scan            # freshness + ranking of all online cameras -> scan.json (~85 s)
    python -m streetsense.server 8092 6   # live dashboard for the 6 busiest cameras
    python -m streetsense.reel 30         # vertical 1080x1920 clip for a reel -> out/reel.mp4
    python -m pytest tests               # vehicle tests need your own street-scene JPEG at tests/sample.jpg (gitignored); they skip without it

## Notes
- "Online" in the DOT list is not "fresh": scan.py fetches every camera twice 20 s apart and keeps only cameras whose frame changed.
- The reel leaves the top half empty for a talking head.
- Model: models/yolov8n-seg.onnx, exported from Ultralytics YOLOv8n-seg (COCO). Ultralytics models are AGPL-3.0, so keep this repo's source open if you ever host it publicly.
- Camera frames and the out/ folder are not part of this repo. Do not commit camera frames.
- Not for identifying people. Detection only; no tracking, faces or plates.

## Deploy
- Static, free: copy `space/index.html` and `models/yolov8n-seg.onnx` to a Hugging Face static Space (sdk: static). The page runs the model in the browser with onnxruntime-web. Model load order: jsDelivr mirror of this repo, then the Space's own copy.
- Server version (Docker, `SOURCE=sg` default): `docker build -t streetsense . && docker run -p 7860:7860 streetsense`. Hugging Face Docker Spaces need a paid plan; any free container host works.

## Privacy
The browser version processes images on the visitor's device and sends nothing to a server. No cookies, no analytics. The server version keeps frames in memory only.

## Licences and attribution
Code and model: AGPL-3.0 (YOLOv8, Ultralytics). Singapore LTA images: Singapore Open Data Licence v1.0, attribution shown. Sample clip: CC0, "Dashcam Recording (urban)" by Fernost, Wikimedia Commons.
