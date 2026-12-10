import pytest

from src.api.recognizer import Recognizer, RecognizerConfig

CLASSES = ['A', 'B', 'C', 'D']


def onehot(label, high=10.0, low=0.0, second=None, second_score=None):
    s = [low] * len(CLASSES)
    s[CLASSES.index(label)] = high
    if second:
        s[CLASSES.index(second)] = second_score
    return s


def feed(rec, frames):
    return [rec.update(f) for f in frames]


def test_hold_to_confirm_after_exactly_n_frames():
    rec = Recognizer(CLASSES, 'score', RecognizerConfig(hold=8))
    out = feed(rec, [onehot('A')] * 8)
    assert [o['state'] for o in out[:7]] == ['HOLDING'] * 7
    assert out[6]['hold'] == pytest.approx(7 / 8)
    assert out[7]['state'] == 'CONFIRMED' and out[7]['confirmed'] == 'A'
    assert all(o['confirmed'] is None for o in out[:7])


def test_streak_resets_when_top1_changes():
    rec = Recognizer(CLASSES, 'score', RecognizerConfig(hold=4))
    out = feed(rec, [onehot('A')] * 3 + [onehot('B')] + [onehot('A')] * 3)
    assert all(o['state'] != 'CONFIRMED' for o in out)
    assert rec.update(onehot('A'))['confirmed'] == 'A'


def test_no_repeat_until_hand_changes_or_disappears():
    rec = Recognizer(CLASSES, 'score', RecognizerConfig(hold=3, release=2))
    out = feed(rec, [onehot('A')] * 20)
    assert sum(o['state'] == 'CONFIRMED' for o in out) == 1
    assert all(o['state'] == 'LOCKED' and o['stable'] == 'A' for o in out[3:])
    # one stray frame of another label does not unlock
    out = feed(rec, [onehot('B')] + [onehot('A')] * 5)
    assert all(o['state'] != 'CONFIRMED' for o in out)
    # hand disappears -> the same letter may confirm again (double letters, e.g. "LL")
    assert rec.update(None)['state'] == 'NO_HAND'
    out = feed(rec, [onehot('A')] * 3)
    assert out[-1]['confirmed'] == 'A'


def test_changing_hand_unlocks_and_confirms_new_label_then_old_again():
    rec = Recognizer(CLASSES, 'score', RecognizerConfig(hold=3, release=2))
    feed(rec, [onehot('A')] * 3)
    out = feed(rec, [onehot('B')] * 3)
    assert out[-1]['confirmed'] == 'B'
    out = feed(rec, [onehot('A')] * 3)
    assert out[-1]['confirmed'] == 'A'


def test_unsure_when_margin_small_and_it_resets_streak():
    rec = Recognizer(CLASSES, 'score', RecognizerConfig(hold=3))
    close = onehot('A', high=10.0, second='B', second_score=9.7)   # margin 0.3 < 0.5 default
    out = feed(rec, [onehot('A')] * 2 + [close] + [onehot('A')] * 2)
    assert out[2]['state'] == 'UNSURE' and out[2]['hold'] == 0
    assert all(o['state'] != 'CONFIRMED' for o in out)
    assert rec.update(onehot('A'))['state'] == 'CONFIRMED'


def test_separate_default_margins_for_probabilities_and_scores():
    assert Recognizer(CLASSES, 'prob').threshold == pytest.approx(0.15)
    assert Recognizer(CLASSES, 'score').threshold == pytest.approx(0.5)
    probs = [0.5, 0.4, 0.05, 0.05]          # margin 0.1 < 0.15
    assert Recognizer(CLASSES, 'prob').update(probs)['state'] == 'UNSURE'
    custom = Recognizer(CLASSES, 'prob', RecognizerConfig(margin=0.05))
    assert custom.update(probs)['state'] == 'HOLDING'


def test_target_rank_and_margin():
    rec = Recognizer(CLASSES, 'score')
    rec.set_target('C')
    out = rec.update([5.0, 9.0, 7.0, 1.0])
    assert out['target'] == 'C' and out['target_rank'] == 2 and out['target_margin'] == pytest.approx(-2.0)
    out = rec.update([5.0, 6.0, 9.0, 1.0])
    assert out['target_rank'] == 1 and out['target_margin'] == pytest.approx(3.0)
    rec.set_target(None)
    assert rec.update([5.0, 6.0, 9.0, 1.0])['target_rank'] is None
    with pytest.raises(ValueError):
        rec.set_target('Z')


def test_top3_order_and_bad_input():
    rec = Recognizer(CLASSES, 'score')
    out = rec.update([1.0, 4.0, 3.0, 2.0])
    assert [t['label'] for t in out['top3']] == ['B', 'C', 'D']
    with pytest.raises(ValueError):
        rec.update([1.0, 2.0])
