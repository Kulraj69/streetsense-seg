"""Live dashboard: polls N public cameras ~1 frame/s each, segments, serves results."""
import json, sys, threading, time, collections
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import cv2
from .feeds import grab
from .seg import Segmenter, draw, counts

STATE = {'cams': {}, 'started': time.time(), 'frames': 0, 'infer_ms': collections.deque(maxlen=50)}
FRAMES = {}
LOCK = threading.Lock()


def worker(cams, model, period=1.0):
    seg = Segmenter(model)
    while True:
        for c in cams:
            t0 = time.time()
            try:
                im = grab(c)
                ti = time.time(); d = seg(im); ms = (time.time() - ti) * 1000
                ann = draw(im, d)
                ann = cv2.resize(ann, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                ok, jpg = cv2.imencode('.jpg', ann, [cv2.IMWRITE_JPEG_QUALITY, 85])
                n = counts(d)
                with LOCK:
                    FRAMES[c['id']] = jpg.tobytes()
                    s = STATE['cams'].setdefault(c['id'], {'name': c['name'], 'area': c.get('area'), 'history': []})
                    s['counts'] = n; s['updated'] = time.time(); s['total'] = sum(n.values()); s['error'] = None
                    s['history'] = (s['history'] + [sum(n.values())])[-60:]
                    STATE['frames'] += 1; STATE['infer_ms'].append(ms)
            except Exception as e:
                with LOCK:
                    STATE['cams'].setdefault(c['id'], {'name': c['name'], 'area': c.get('area'), 'history': []})['error'] = str(e)[:80]
            time.sleep(max(0, period / len(cams) - (time.time() - t0)) if len(cams) > 1 else period)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body, ctype):
        self.send_response(code); self.send_header('content-type', ctype); self.send_header('cache-control', 'no-store')
        self.send_header('content-length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        p = self.path.split('?')[0]
        if p == '/':
            return self.send(200, open('streetsense/dashboard.html', 'rb').read(), 'text/html; charset=utf-8')
        if p == '/api/state':
            with LOCK:
                inf = list(STATE['infer_ms'])
                out = {'uptime_s': round(time.time() - STATE['started']), 'frames': STATE['frames'],
                       'infer_ms_avg': round(sum(inf) / len(inf), 1) if inf else None, 'cams': STATE['cams'], 'order': ORDER}
            return self.send(200, json.dumps(out).encode(), 'application/json')
        if p.startswith('/frame/'):
            with LOCK:
                b = FRAMES.get(p[7:-4])
            return self.send(200, b, 'image/jpeg') if b else self.send(404, b'no frame yet', 'text/plain')
        self.send(404, b'not found', 'text/plain')


ORDER = []
if __name__ == '__main__':
    scan = json.load(open('scan.json'))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    cams = scan['cameras'][:n]
    ORDER[:] = [c['id'] for c in cams]
    threading.Thread(target=worker, args=(cams, 'models/yolov8n-seg.onnx'), daemon=True).start()
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8092
    print(f'streetsense live on http://127.0.0.1:{port}  ({n} public NYC DOT cameras)', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
