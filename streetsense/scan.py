"""Scan every online camera once, rank by how much is going on."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from .feeds import online_cameras, grab, SOURCE
from .seg import Segmenter, counts

def scan(model, out='scan.json', limit=None, workers=16, recheck_s=20, budget_s=55, max_age_s=600):
    """"Online" in the DOT list does not mean fresh: many cameras serve a frozen
    frame. Fetch every camera twice, recheck_s apart, and keep only the ones
    whose image actually changed (byte-different), so a ranked list is live."""
    cams = online_cameras()[:limit]
    seg = Segmenter(model)
    def one(c):
        try:
            return c, grab(c)
        except Exception:
            return c, None
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        first = dict((c['id'], im) for c, im in ex.map(one, cams))
    if SOURCE == 'sg':  # few cameras, refreshed slowly by the agency: skip the frozen-frame check
        recheck_s = 0
    time.sleep(max(0, recheck_s - (time.time() - t0)))
    rows = []
    stale = 0
    stale_by_age = 0
    skipped_budget = False
    with ThreadPoolExecutor(workers) as ex:
        for c, im in ex.map(one, cams):
            if im is None or first.get(c['id']) is None:
                continue
            a = first[c['id']]
            if SOURCE != 'sg' and (a.shape != im.shape or float(abs(a.astype('int16') - im.astype('int16')).mean()) < 0.05):
                stale += 1
                continue
            if time.time() - t0 > recheck_s + 10 + budget_s:
                skipped_budget = True
                continue
            age = None
            if c.get('ts'):
                try:
                    from datetime import datetime, timezone
                    age = int(time.time() - datetime.fromisoformat(c['ts']).timestamp())
                except Exception:
                    age = None
            if age is not None and age > max_age_s:
                stale_by_age += 1
                continue
            d = seg(im)
            n = counts(d)
            rows.append({'id': c['id'], 'frame_age_s': age, 'name': c['name'], 'area': c.get('area'), 'lat': c['latitude'], 'lon': c['longitude'],
                         'imageUrl': c['imageUrl'], 'counts': n, 'score': sum(n.values()), 'shape': im.shape[:2]})
    rows.sort(key=lambda r: -r['score'])
    json.dump({'scanned': len(cams), 'stale_skipped': stale, 'stale_by_age': stale_by_age, 'max_age_s': max_age_s, 'fresh_segmented': len(rows), 'budget_cut': skipped_budget, 'seconds': round(time.time() - t0, 1), 'cameras': rows}, open(out, 'w'))
    return rows

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('model', nargs='?', default='models/yolov8n-seg.onnx')
    ap.add_argument('--max-age', type=int, default=600)
    a = ap.parse_args()
    r = scan(a.model, max_age_s=a.max_age)
    print(len(r), 'fresh cameras; top:', [(x['name'][:28], x['score']) for x in r[:8]])
