"""Generate reference skeleton images for every label from the dataset itself (no downloads).

For each label: take the TRAINING-partition frames, normalise them with HandNormalizer
(wrist at origin, palm-length scale, left hands mirrored), find the class median, pick the
real training frame closest to that median and draw its 21-point skeleton.

    python -m arena.build_refs            # writes arena/static/refs/<LABEL>.png and index.json

Read-only on data/ and prepared/; writes only inside arena/static/refs/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import load_prepared
from features import HandNormalizer

OUT = Path(__file__).resolve().parent / 'static' / 'refs'

# MediaPipe hand connections (same as mediapipe.solutions.hands.HAND_CONNECTIONS)
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
               (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
               (17, 18), (18, 19), (19, 20)]
FINGER_OF = {**{i: 0 for i in (1, 2, 3, 4)}, **{i: 1 for i in (5, 6, 7, 8)}, **{i: 2 for i in (9, 10, 11, 12)},
             **{i: 3 for i in (13, 14, 15, 16)}, **{i: 4 for i in (17, 18, 19, 20)}, 0: 5}
COLORS = ['#f2994a', '#2f80ed', '#27ae60', '#9b51e0', '#eb5757', '#4f4f4f']   # thumb..little, wrist


def representative(features, labels, label):
    """Index (into features) of the frame closest to the class median."""
    rows = np.flatnonzero(labels == label)
    block = features[rows]
    median = np.median(block, axis=0)
    return int(rows[np.argmin(np.linalg.norm(block - median, axis=1))])


def draw(points, label, size=360, pad=36):
    """points: (21, 3) normalised hand. Image y grows downward like MediaPipe."""
    img = Image.new('RGB', (size, size), '#ffffff')
    d = ImageDraw.Draw(img)
    xy = points[:, :2]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    scale = (size - 2 * pad) / max(float((hi - lo).max()), 1e-6)
    centre = (lo + hi) / 2
    px = (xy - centre) * scale + size / 2
    z = points[:, 2]
    for a, b in CONNECTIONS:
        colour = COLORS[FINGER_OF[b] if b else FINGER_OF[a]]
        d.line([tuple(px[a]), tuple(px[b])], fill=colour, width=7)
    # nearer points (smaller z) drawn last and slightly larger
    for i in np.argsort(-z):
        r = 7 if i in (4, 8, 12, 16, 20) else 6
        x, y = px[i]
        d.ellipse([x - r, y - r, x + r, y + r], fill=COLORS[FINGER_OF[i]], outline='#ffffff', width=2)
    try:
        font = ImageFont.truetype('arialbd.ttf', 34)
    except OSError:
        font = ImageFont.load_default()
    d.text((14, 8), label, fill='#222222', font=font)
    return img


def build(out=OUT):
    X, y, ids, _t, _groups, _keep, train, _val, _test, _meta = load_prepared()
    features = HandNormalizer().transform(X[train])
    labels = y[train]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for label in sorted(set(labels.tolist())):
        k = representative(features, labels, label)
        draw(features[k].reshape(21, 3), label).save(out / f'{label}.png', optimize=True)
        index[label] = {'file': f'{label}.png', 'sample_id': str(ids[train][k])}
    (out / 'index.json').write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
    return index


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=OUT)
    a = p.parse_args()
    idx = build(a.out)
    print(f'Wrote {len(idx)} reference images to {a.out}')
