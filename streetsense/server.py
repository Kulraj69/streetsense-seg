"""Live dashboard: polls N public cameras ~1 frame/s each, segments, serves results."""
import json, sys, threading, time, collections
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import cv2
from .feeds import grab, META
from .byo import fetch_image
from .feeds import decode
from .seg import Segmenter, draw, counts

STATE = {'cams': {}, 'started': time.time(), 'frames': 0, 'infer_ms': collections.deque(maxlen=50)}
FRAMES = {}
LOCK = threading.Lock()


def worker(cams, model, period=1.0):
    seg = Segmenter(model)
    while True:
        if not cams:
            time.sleep(1); continue
        for c in list(cams):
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
            time.sleep(max(0, period / max(len(cams), 1) - (time.time() - t0)))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body, ctype):
        self.send_response(code); self.send_header('content-type', ctype); self.send_header('cache-control', 'no-store')
        self.send_header('content-length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        p = self.path.split('?')[0]
        try:
            n = int(self.headers.get('content-length') or 0)
            if n > 4_500_000:
                return self.send(413, b'{"error":"Image larger than 4 MB"}', 'application/json')
            body = self.rfile.read(n)
            if p == '/api/analyze':
                out = analyze(decode(body))
            elif p == '/api/analyze-url':
                out = analyze(fetch_image(json.loads(body or b'{}').get('url', '')))
            else:
                return self.send(404, b'not found', 'text/plain')
            return self.send(200, json.dumps(out).encode(), 'application/json')
        except Exception as e:
            return self.send(400, json.dumps({'error': str(e)[:160]}).encode(), 'application/json')

    def do_GET(self):
        p = self.path.split('?')[0]
        if p == '/':
            return self.send(200, open('streetsense/dashboard.html', 'rb').read(), 'text/html; charset=utf-8')
        if p == '/static/sample.mp4':
            return self.send(200, open('static/sample.mp4', 'rb').read(), 'video/mp4')
        if p == '/api/state':
            with LOCK:
                inf = list(STATE['infer_ms'])
                out = {'uptime_s': round(time.time() - STATE['started']), 'frames': STATE['frames'],
                       'infer_ms_avg': round(sum(inf) / len(inf), 1) if inf else None, 'cams': STATE['cams'], 'order': ORDER, 'board': BOARD, 'meta': META}
            return self.send(200, json.dumps(out).encode(), 'application/json')
        if p.startswith('/frame/'):
            with LOCK:
                b = FRAMES.get(p[7:-4])
            return self.send(200, b, 'image/jpeg') if b else self.send(404, b'no frame yet', 'text/plain')
        self.send(404, b'not found', 'text/plain')


ORDER = []
CAMS = []
BYO_SEG = None
BYO_LOCK = threading.Lock()


def analyze(im):
    global BYO_SEG
    with BYO_LOCK:
        if BYO_SEG is None:
            BYO_SEG = Segmenter('models/yolov8n-seg.onnx')
        if im.shape[1] > 960:
            r = 960 / im.shape[1]; im = cv2.resize(im, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
        d = BYO_SEG(im)
    ok, jpg = cv2.imencode('.jpg', draw(im, d), [cv2.IMWRITE_JPEG_QUALITY, 85])
    import base64
    return {'counts': counts(d), 'total': len(d), 'image': 'data:image/jpeg;base64,' + base64.b64encode(jpg.tobytes()).decode()}

BOARD = {'leaders': [], 'at': None, 'fresh': 0}


def set_board(rows, fresh=None):
    BOARD['leaders'] = [{'id': r['id'], 'name': r['name'], 'area': r.get('area'), 'score': r['score'], 'counts': r['counts']} for r in rows[:10]]
    BOARD['at'] = time.time(); BOARD['fresh'] = fresh or len(rows)


def rescan_loop(n, every_s=1800, model='models/yolov8n-seg.onnx'):
    """Pick the n busiest *fresh* cameras, then re-pick every half hour."""
    from .scan import scan
    first = True
    while True:
        try:
            allrows = scan(model, budget_s=45)
            set_board(allrows)
            rows = allrows[:n]
            with LOCK:
                CAMS[:] = rows; ORDER[:] = [c['id'] for c in rows]
                keep = set(ORDER)
                for k in list(STATE['cams']):
                    if k not in keep:
                        STATE['cams'].pop(k); FRAMES.pop(k, None)
        except Exception as e:
            print('scan failed:', e, flush=True)
        time.sleep(every_s if CAMS else 60)


if __name__ == '__main__':
    import os
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get('PORT', 8092))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    host = os.environ.get('HOST', '127.0.0.1')
    if os.path.exists('scan.json') and not os.environ.get('RESCAN'):
        allrows = json.load(open('scan.json'))['cameras']; set_board(allrows)
        rows = allrows[:n]
        CAMS[:] = rows; ORDER[:] = [c['id'] for c in rows]
    else:
        threading.Thread(target=rescan_loop, args=(n,), daemon=True).start()
    threading.Thread(target=worker, args=(CAMS, 'models/yolov8n-seg.onnx'), daemon=True).start()
    print(f'streetsense live on http://{host}:{port}  ({n} public NYC DOT cameras)', flush=True)
    ThreadingHTTPServer((host, port), H).serve_forever()
