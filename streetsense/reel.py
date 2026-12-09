"""Vertical 1080x1920 reel clip: top half left empty for a talking head, bottom half = live segmentation + HUD."""
import json, sys, time, subprocess, os
import cv2, numpy as np
from .feeds import grab, SOURCE
from .seg import Segmenter, draw, counts, GROUP

def main(seconds=30, cam_rank=0, out=None):
    out = out or ('out/reel-sg.mp4' if SOURCE == 'sg' else 'out/reel.mp4')
    cams = json.load(open('scan.json'))['cameras']
    cam = cams[cam_rank]
    seg = Segmenter('models/yolov8n-seg.onnx')
    os.makedirs('out/reel_frames', exist_ok=True)
    W, H = 1080, 1920
    hist, n, last, t0 = [], 0, None, time.time()
    while time.time() - t0 < seconds:
        tf = time.time()
        im = grab(cam)
        d = seg(im); ann = draw(im, d)
        cnt = counts(d); tot = sum(cnt.values()); hist.append(tot)
        feed = cv2.resize(ann, (W, int(W * ann.shape[0] / ann.shape[1])), interpolation=cv2.INTER_CUBIC)
        canvas = np.full((H, W, 3), (16, 13, 11), np.uint8)
        y0 = H - feed.shape[0] - 260
        canvas[y0:y0 + feed.shape[0]] = feed
        cv2.putText(canvas, 'LIVE', (W - 200, y0 + 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 240, 120), 3, cv2.LINE_AA)
        cv2.putText(canvas, cam['name'][:34], (40, y0 + feed.shape[0] + 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 235, 235), 2, cv2.LINE_AA)
        x = 40
        for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])[:4]:
            txt = f'{v} {k}'
            cv2.putText(canvas, txt, (x, y0 + feed.shape[0] + 130), cv2.FONT_HERSHEY_SIMPLEX, 1.1, GROUP.get(k, (200, 200, 200)), 2, cv2.LINE_AA)
            x += 40 + 22 * len(txt)
        # sparkline of objects-in-view over the clip
        if len(hist) > 1:
            m = max(6, max(hist)); pts = [(40 + int(i * (W - 80) / max(len(hist) - 1, 1)), H - 40 - int(v / m * 70)) for i, v in enumerate(hist)]
            cv2.polylines(canvas, [np.array(pts)], False, (46, 176, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, 'YOLOv8n-seg | live public traffic cam | CPU', (40, y0 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (125, 138, 151), 2, cv2.LINE_AA)
        if SOURCE == 'sg':
            cv2.putText(canvas, 'Singapore LTA traffic images via data.gov.sg (Open Data Licence v1.0)', (40, H - 120), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (125, 138, 151), 1, cv2.LINE_AA)
        cv2.imwrite(f'out/reel_frames/r{n:03d}.png', canvas); n += 1
        time.sleep(max(0, 1.0 - (time.time() - tf)))
    fps_in = n / (time.time() - t0)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', f'{fps_in:.3f}', '-i', 'out/reel_frames/r%03d.png',
                    '-vf', 'minterpolate=fps=24:mi_mode=blend,format=yuv420p', '-c:v', 'libx264', '-crf', '22', out], check=True)
    print('reel', out, n, 'frames', f'{fps_in:.2f} src fps', 'cam', cam['name'])

if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
