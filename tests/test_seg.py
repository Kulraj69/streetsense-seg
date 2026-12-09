import cv2, numpy as np, os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from streetsense.seg import Segmenter, draw, counts

SEG = Segmenter(os.path.join(os.path.dirname(__file__), '..', 'models', 'yolov8n-seg.onnx'))
# Put any street-scene JPEG at tests/sample.jpg to run the vehicle tests. It is
# gitignored: camera frames are not redistributed with this repo (see NOTICE).
IM = cv2.imread(os.path.join(os.path.dirname(__file__), 'sample.jpg'))
needs_sample = pytest.mark.skipif(IM is None, reason='tests/sample.jpg not present')

@needs_sample
def test_finds_vehicles_with_masks():
    d = SEG(IM)
    assert any(x['label'] in ('car', 'truck', 'bus') for x in d)
    assert all(x['mask'].shape == IM.shape[:2] and x['mask'].any() for x in d)

@needs_sample
def test_masks_stay_inside_boxes():
    for x in SEG(IM):
        x1, y1, x2, y2 = x['box']; m = x['mask'].copy(); m[y1:y2, x1:x2] = False
        assert not m.any()

def test_blank_frame_is_quiet():
    assert SEG(np.zeros((240, 352, 3), np.uint8)) == []

@needs_sample
def test_draw_changes_pixels_and_counts_add_up():
    d = SEG(IM); out = draw(IM, d)
    assert out.shape == IM.shape and (out != IM).any()
    assert sum(counts(d).values()) == len(d)
