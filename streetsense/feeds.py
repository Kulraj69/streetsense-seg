"""NYC DOT public traffic cameras (official open-data feed, no key, no login)."""
import json, urllib.request
import cv2
import numpy as np

LIST_URL = 'https://webcams.nyctmc.org/api/cameras'
UA = {'User-Agent': 'streetsense-demo/0.1 (research demo; polite 1 req/s per camera)'}


def fetch_json(url=LIST_URL, timeout=30):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout))


def online_cameras():
    return [c for c in fetch_json() if str(c.get('isOnline')).lower() == 'true']


def grab(cam, timeout=12):
    b = urllib.request.urlopen(urllib.request.Request(cam['imageUrl'], headers=UA), timeout=timeout).read()
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError('bad jpeg')
    return im
