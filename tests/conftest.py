"""Shared fixtures. Real frames come ONLY from the test partition of data/processed/split.npz (read-only)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import load_prepared  # noqa: E402
from src.api.model import ModelService  # noqa: E402
from src.api.recognizer import DEFAULT_MARGIN  # noqa: E402


@pytest.fixture(scope='session')
def service():
    return ModelService()


@pytest.fixture(scope='session')
def test_partition():
    X, y, _ids, _t, _g, _k, _train, _val, test, _meta = load_prepared()
    return X[test], y[test]


@pytest.fixture(scope='session')
def real_frame(service, test_partition):
    """real_frame('A') -> a test-partition frame (list of 63 floats) that the saved model
    already labels correctly with a clear margin, so tests exercise the app logic, not
    model accuracy."""
    X, y = test_partition
    cache = {}

    def get(label):
        if label not in cache:
            rows = np.flatnonzero(y == label)
            assert len(rows), f'no test frames for {label}'
            for start in range(0, len(rows), 25):
                chunk = rows[start:start + 25]
                scores = np.array([service.scores(row.tolist()) for row in X[chunk]])
                top = np.sort(scores, axis=1)
                good = (np.array(service.classes)[scores.argmax(axis=1)] == label) &                        (top[:, -1] - top[:, -2] >= DEFAULT_MARGIN[service.kind])
                hits = chunk[good]
                if len(hits):
                    cache[label] = X[hits[0]].tolist()
                    break
            else:
                raise AssertionError(f'model never predicts {label} on its test frames')
        return cache[label]
    return get
