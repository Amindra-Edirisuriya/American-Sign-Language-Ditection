"""Recognizer fed by the real saved pipeline on TEST-partition frames."""
import pytest

from src.api.recognizer import Recognizer
from src.api.model import ModelService


@pytest.mark.parametrize('label', ['A', 'B', 'L', 'V', 'Y', 'Space', 'Confirm'])
def test_ten_identical_real_frames_confirm_that_label(service, real_frame, label):
    rec = Recognizer(service.classes, service.kind)
    frame = real_frame(label)
    out = [rec.update(service.scores(frame)) for _ in range(10)]
    confirmed = [o['confirmed'] for o in out if o['confirmed']]
    assert confirmed == [label]
    assert out[-1]['state'] == 'LOCKED'


def test_real_frame_target_rank(service, real_frame):
    rec = Recognizer(service.classes, service.kind)
    rec.set_target('B')
    out = rec.update(service.scores(real_frame('B')))
    assert out['target_rank'] == 1 and out['target_margin'] > 0
    rec.set_target('Y')
    out = rec.update(service.scores(real_frame('B')))
    assert out['target_rank'] > 1 and out['target_margin'] < 0


def test_service_metadata_and_validation(service):
    assert service.name == 'svm' and service.kind == 'score' and len(service.classes) == 28
    for bad in ([0.0] * 62, [float('nan')] + [0.0] * 62, 'x' * 63, [True] * 63):
        with pytest.raises(ValueError):
            ModelService.check(bad)
