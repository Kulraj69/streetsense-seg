"""YOLOv8n-seg inference with onnxruntime + OpenCV only (no torch at runtime)."""
import cv2
import numpy as np
import onnxruntime as ort

COCO = ['person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair','couch','potted plant','bed','dining table','toilet','tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven','toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear','hair drier','toothbrush']
# BGR colours per group, so masks read at a glance
GROUP = {'person': (60, 90, 255), 'bicycle': (0, 200, 255), 'motorcycle': (0, 200, 255),
         'car': (255, 160, 40), 'bus': (80, 220, 80), 'truck': (200, 80, 220)}
DEFAULT = (200, 200, 200)


class Segmenter:
    def __init__(self, path, conf=0.30, iou=0.5, size=640):
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        self.s = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
        self.name = self.s.get_inputs()[0].name
        self.conf, self.iou, self.size = conf, iou, size

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        r = self.size / max(h, w)
        nh, nw = round(h * r), round(w * r)
        img = np.full((self.size, self.size, 3), 114, np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        img[top:top + nh, left:left + nw] = cv2.resize(bgr, (nw, nh))
        blob = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        out, protos = self.s.run(None, {self.name: blob})
        pred = out[0].T  # (8400, 116)
        scores = pred[:, 4:84]
        cls = scores.argmax(1); conf = scores.max(1)
        keep = conf > self.conf
        pred, cls, conf = pred[keep], cls[keep], conf[keep]
        if not len(pred):
            return []
        boxes = pred[:, :4].copy()
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1)
        idx = cv2.dnn.NMSBoxes([[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy],
                               conf.tolist(), self.conf, self.iou)
        idx = np.array(idx).reshape(-1)
        res = []
        P = protos[0].reshape(32, -1)
        for i in idx:
            m = 1 / (1 + np.exp(-(pred[i, 84:] @ P).reshape(160, 160)))
            m = cv2.resize(m, (self.size, self.size))[top:top + nh, left:left + nw]
            m = cv2.resize(m, (w, h)) > 0.5
            x1, y1, x2, y2 = xyxy[i]
            x1 = int(np.clip((x1 - left) / r, 0, w)); x2 = int(np.clip((x2 - left) / r, 0, w))
            y1 = int(np.clip((y1 - top) / r, 0, h)); y2 = int(np.clip((y2 - top) / r, 0, h))
            mm = np.zeros_like(m); mm[y1:y2, x1:x2] = m[y1:y2, x1:x2]  # clip mask to its box
            res.append({'label': COCO[cls[i]], 'conf': float(conf[i]), 'box': (x1, y1, x2, y2), 'mask': mm})
        return res


def draw(bgr, dets, alpha=0.45, boxes=True):
    out = bgr.copy()
    ov = bgr.copy()
    for d in dets:
        ov[d['mask']] = GROUP.get(d['label'], DEFAULT)
    out = cv2.addWeighted(ov, alpha, out, 1 - alpha, 0)
    for d in dets:
        col = GROUP.get(d['label'], DEFAULT)
        cnts, _ = cv2.findContours(d['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, col, 1, cv2.LINE_AA)
        if boxes:
            x1, y1, x2, y2 = d['box']
            cv2.putText(out, f"{d['label']} {d['conf']:.0%}", (x1, max(10, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    return out


def counts(dets):
    c = {}
    for d in dets:
        c[d['label']] = c.get(d['label'], 0) + 1
    return c
