"""Read-only access to a saved pipeline: 63 landmark floats in, one score per class out."""
import json
import math
from pathlib import Path

import joblib
import numpy as np

from common import ROOT, MODEL_NAMES


class ModelService:
    """Loads results/<model>/pipeline.joblib once and scores single frames.

    kind is 'prob' when the final estimator has predict_proba, otherwise 'score'
    (SVM decision values, as in live_predict.top_three).
    """

    def __init__(self, name=None, root=ROOT):
        root = Path(root)
        if name is None:
            name = json.loads((root / 'results/selection.json').read_text(encoding='utf-8'))['model']
        if name not in MODEL_NAMES:
            raise ValueError(f'Unknown model {name!r}; choose one of {MODEL_NAMES}')
        meta = json.loads((root / 'prepared/metadata.json').read_text(encoding='utf-8'))
        metrics = json.loads((root / 'results' / name / 'metrics.json').read_text(encoding='utf-8'))
        if metrics.get('fingerprint') != meta['fingerprint']:
            raise ValueError(f'{name}: saved model belongs to an older data split')
        self.name = name
        self.pipeline = joblib.load(root / 'results' / name / 'pipeline.joblib')
        self.classes = [str(c) for c in self.pipeline.classes_]
        final = self.pipeline.named_steps['model']
        self.kind = 'prob' if hasattr(final, 'predict_proba') else 'score'

    @staticmethod
    def check(lm):
        """Validate a frame: 63 finite numbers. Returns a (1, 63) array or raises ValueError."""
        if not isinstance(lm, (list, tuple)) or len(lm) != 63:
            raise ValueError('lm must be a list of 63 numbers')
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in lm):
            raise ValueError('lm must contain only finite numbers')
        return np.asarray(lm, dtype=float).reshape(1, 63)

    def scores(self, lm):
        row = self.check(lm)
        if self.kind == 'prob':
            return self.pipeline.predict_proba(row)[0]
        return self.pipeline.decision_function(row)[0]
