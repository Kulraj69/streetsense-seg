"""Camera sources.

SOURCE=nyc  NYC DOT public camera API. PRIVATE USE ONLY: NYC DOT's terms ask feed
            users to sign a data-sharing agreement (credit DOT, no copying feed
            content to your own site, no marketing use). Do not host publicly.
SOURCE=sg   Singapore LTA traffic images via data.gov.sg, under the Singapore Open
            Data Licence v1.0 (commercial use, redistribution and modification
            allowed with a conspicuous attribution notice). Safe for a public demo.
"""
import json, os, time, urllib.request
import cv2
import numpy as np

SOURCE = os.environ.get('SOURCE', 'sg')
UA = {'User-Agent': 'streetsense-demo/0.1 (research demo; polite polling)'}

META = {
    'nyc': {'city': 'New York', 'label': 'NYC DOT public cameras', 'public_ok': False,
            'attribution': 'Camera data: NYC DOT public camera API (private demo).'},
    'sg': {'city': 'Singapore', 'label': 'Singapore LTA traffic cameras', 'public_ok': True,
           'attribution': 'Contains information from Traffic Images (Land Transport Authority) accessed from data.gov.sg, made available under the terms of the Singapore Open Data Licence version 1.0 (https://data.gov.sg/open-data-licence).'},
}[SOURCE]

NYC_LIST = 'https://webcams.nyctmc.org/api/cameras'
SG_API = 'https://api.data.gov.sg/v1/transport/traffic-images'
_sg_cache = {'t': 0, 'cams': {}}


def _json(url, timeout=30):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout))


def _sg_cams():
    if time.time() - _sg_cache['t'] > 10:
        d = _json(SG_API)
        cams = {}
        for c in d['items'][0]['cameras']:
            cams[c['camera_id']] = {'id': 'sg' + c['camera_id'], 'name': f"Singapore camera {c['camera_id']}", 'area': 'Singapore',
                                    'latitude': c['location']['latitude'], 'longitude': c['location']['longitude'],
                                    'imageUrl': c['image'], 'ts': c['timestamp']}
        _sg_cache.update(t=time.time(), cams=cams)
    return _sg_cache['cams']


def online_cameras():
    if SOURCE == 'sg':
        return list(_sg_cams().values())
    return [c for c in _json(NYC_LIST) if str(c.get('isOnline')).lower() == 'true']


def decode(b):
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError('bad image')
    return im


def grab(cam, timeout=12):
    url = cam['imageUrl']
    if SOURCE == 'sg':  # image URLs change with every capture: look the camera up again
        fresh = _sg_cams().get(cam['id'][2:])
        if fresh:
            url = fresh['imageUrl']
    im = decode(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read())
    if im.shape[1] > 960:  # Singapore frames are 1920x1080: shrink, keeps CPU inference fast
        r = 960 / im.shape[1]
        im = cv2.resize(im, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
    return im
