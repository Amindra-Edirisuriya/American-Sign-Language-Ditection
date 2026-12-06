import json
from pathlib import Path

import numpy as np

from arena.build_refs import representative, OUT


def test_representative_picks_frame_closest_to_median():
    f = np.array([[0.0, 0.0], [1.0, 1.0], [10.0, 10.0], [2.0, 2.0], [5.0, 5.0]])
    labels = np.array(['A', 'A', 'A', 'B', 'B'])
    assert representative(f, labels, 'A') == 1
    assert representative(f, labels, 'B') in (3, 4)


def test_reference_images_exist_for_every_class():
    meta = json.loads((Path(OUT).parents[2] / 'prepared/metadata.json').read_text(encoding='utf-8'))
    index = json.loads((Path(OUT) / 'index.json').read_text(encoding='utf-8'))
    assert sorted(index) == sorted(meta['classes'])
    for label in meta['classes']:
        assert (Path(OUT) / f'{label}.png').stat().st_size > 1000
