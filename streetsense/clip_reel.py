"""Segment a rights-clear video clip and compose a vertical reel (top half left for a talking head)."""
import sys, subprocess, os
import cv2, numpy as np
from .seg import Segmenter, draw, counts, GROUP

def main(src, out, credit, stride=1):
    seg = Segmenter('models/yolov8n-seg.onnx')
    cap = cv2.VideoCapture(src); fps = cap.get(cv2.CAP_PROP_FPS) or 12
    os.makedirs('out/clip_frames', exist_ok=True)
    W, H = 1080, 1920; hist = []; n = 0
    while True:
        ok, im = cap.read()
        if not ok: break
        d = seg(im); ann = draw(im, d, boxes=False)
        cnt = counts(d); hist.append(len(d))
        feed = cv2.resize(ann, (W, int(W * ann.shape[0] / ann.shape[1])), interpolation=cv2.INTER_CUBIC)
        c = np.full((H, W, 3), (16, 13, 11), np.uint8)
        y0 = H - feed.shape[0] - 300; c[y0:y0 + feed.shape[0]] = feed
        cv2.putText(c, 'YOLOv8n-seg | CPU | live segmentation', (40, y0 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (125, 138, 151), 2, cv2.LINE_AA)
        x = 40
        for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])[:4]:
            t = f'{v} {k}'; cv2.putText(c, t, (x, y0 + feed.shape[0] + 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, GROUP.get(k, (200, 200, 200)), 3, cv2.LINE_AA); x += 50 + 24 * len(t)
        m = max(8, max(hist)); pts = [(40 + int(i * (W - 80) / max(len(hist) - 1, 1)), H - 150 - int(v / m * 70)) for i, v in enumerate(hist)]
        if len(pts) > 1: cv2.polylines(c, [np.array(pts)], False, (46, 176, 255), 3, cv2.LINE_AA)
        cv2.putText(c, credit, (40, H - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (125, 138, 151), 1, cv2.LINE_AA)
        cv2.imwrite(f'out/clip_frames/c{n:04d}.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 90]); n += 1
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', f'{fps}', '-i', 'out/clip_frames/c%04d.jpg', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', out], check=True)
    print(out, n, 'frames')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
