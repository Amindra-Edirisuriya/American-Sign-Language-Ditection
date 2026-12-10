"""ASL hand-landmark classification: data, features, models, training, evaluation, prediction and the UnMuted app."""
import sys as _sys

from src.features import hand_normalizer as _hand_normalizer

# The saved v2 pipelines (models/*/pipeline.joblib) were pickled when HandNormalizer lived in a
# top-level module called `features`. This alias lets joblib find it, so the frozen models load
# unchanged and need no retraining.
_sys.modules.setdefault('features', _hand_normalizer)
