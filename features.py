"""Shared feature step for every model (v2).

HandNormalizer makes the 63 coordinates describe the hand SHAPE instead of where
the hand sat in the camera picture:
  1. move the wrist (landmark 0) to the origin,
  2. divide by palm length (wrist -> middle-finger base, landmark 9, in X/Y),
  3. mirror left hands so every hand looks like a right hand.

It uses only each frame's own 21 landmarks and learns nothing from other rows,
so it cannot leak information between training, validation and test.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class HandNormalizer(BaseEstimator, TransformerMixin):
    def __init__(self, mirror=True):
        self.mirror = mirror

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        P = np.asarray(X, dtype=float).reshape(-1, 21, 3).copy()
        P -= P[:, :1]                                   # wrist -> (0, 0, 0)
        palm = np.linalg.norm(P[:, 9, :2], axis=1)      # palm length in the image plane
        P /= np.where(palm > 0, palm, 1.0)[:, None, None]
        if self.mirror:
            # Sign of the cross product index-base (5) x little-base (17) tells left from right.
            side = P[:, 5, 0] * P[:, 17, 1] - P[:, 5, 1] * P[:, 17, 0]
            P[side < 0, :, 0] *= -1
        return P.reshape(len(P), -1)
