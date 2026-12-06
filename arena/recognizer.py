"""Turns a stream of per-frame class scores into stable, confirmed signs.

Pure Python plus numpy; it never touches a camera or a model, so it can be tested with
fake score sequences.

States returned by Recognizer.update:
  NO_HAND    no landmarks this frame
  UNSURE     top-1 vs top-2 margin below the threshold (streak resets)
  HOLDING    top-1 is confident and building up its hold streak
  CONFIRMED  the streak just reached `hold` frames: emitted exactly once
  LOCKED     the confirmed label is still being held; it cannot confirm again until the
             hand disappears or a different label is seen confidently for `release` frames
"""
from dataclasses import dataclass

import numpy as np

# SVM (ovr) decision values are vote counts plus a confidence term smaller than 1/3, so a
# margin of 0.5 means "at least one pairwise vote ahead". Measured on test frames: 1.0 would
# reject ~18% of correctly classified frames; 0.5 keeps 99.9% of them.
DEFAULT_MARGIN = {'prob': 0.15, 'score': 0.5}


@dataclass
class RecognizerConfig:
    hold: int = 8          # consecutive confident top-1 frames needed (8 frames ~ 0.67 s at 12 fps)
    margin: float = None   # None -> DEFAULT_MARGIN[kind]
    release: int = 3       # confident frames of another label that unlock a confirmed label


class Recognizer:
    def __init__(self, classes, kind='score', config=None):
        if kind not in DEFAULT_MARGIN:
            raise ValueError("kind must be 'prob' or 'score'")
        self.classes = [str(c) for c in classes]
        self.index = {c: i for i, c in enumerate(self.classes)}
        self.kind = kind
        self.config = config or RecognizerConfig()
        if self.config.hold < 1 or self.config.release < 1:
            raise ValueError('hold and release must be at least 1')
        self.threshold = DEFAULT_MARGIN[kind] if self.config.margin is None else float(self.config.margin)
        self.target = None
        self.reset()

    def reset(self):
        self.streak_label = None
        self.streak = 0
        self.locked = None
        self.other = 0

    def set_target(self, target):
        if target is not None and target not in self.index:
            raise ValueError(f'Unknown target {target!r}')
        self.target = target

    def update(self, scores):
        """Feed one frame's scores (len(classes) numbers) or None when no hand is visible."""
        hold = self.config.hold
        if scores is None:
            self.reset()
            return self._result('NO_HAND', [], None, None)
        s = np.asarray(scores, dtype=float)
        if s.shape != (len(self.classes),):
            raise ValueError(f'expected {len(self.classes)} scores, got shape {s.shape}')
        order = np.argsort(-s, kind='stable')
        top3 = [{'label': self.classes[i], 'score': round(float(s[i]), 4)} for i in order[:3]]
        top = self.classes[order[0]]
        margin = float(s[order[0]] - s[order[1]]) if len(s) > 1 else float('inf')
        target_info = self._target_info(s, order)

        if margin < self.threshold:
            self.streak_label, self.streak = None, 0
            return self._result('UNSURE', top3, margin, target_info)

        if top == self.streak_label:
            self.streak += 1
        else:
            self.streak_label, self.streak = top, 1

        if self.locked is not None:
            if top == self.locked:
                self.other = 0
                return self._result('LOCKED', top3, margin, target_info)
            self.other += 1
            if self.other >= self.config.release:
                self.locked, self.other = None, 0

        if self.streak >= hold and self.locked is None:
            self.locked, self.other = top, 0
            return self._result('CONFIRMED', top3, margin, target_info, confirmed=top)
        return self._result('HOLDING', top3, margin, target_info)

    def _target_info(self, s, order):
        if self.target is None:
            return None
        t = self.index[self.target]
        rank = int(np.where(order == t)[0][0]) + 1
        best_other = float(np.max(np.delete(s, t))) if len(s) > 1 else float(s[t])
        return {'target': self.target, 'target_rank': rank, 'target_margin': round(float(s[t]) - best_other, 4)}

    def _result(self, state, top3, margin, target_info, confirmed=None):
        hold = self.config.hold
        if state == 'LOCKED':
            progress = 1.0
        elif state in ('HOLDING', 'CONFIRMED'):
            progress = min(self.streak, hold) / hold
        else:
            progress = 0.0
        out = {
            'top3': top3,
            'stable': self.locked if state == 'LOCKED' else self.streak_label,
            'state': state,
            'hold': round(progress, 3),
            'margin': None if margin is None else round(margin, 4),
            'confirmed': confirmed,
            'target': self.target,
            'target_rank': None,
            'target_margin': None,
        }
        if target_info:
            out.update(target_info)
        return out
