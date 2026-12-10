from src.api.learn import judge, tip, TIPS, LEARNED_AFTER


def test_tips_for_known_confusions_in_both_directions():
    for a, b in (('M', 'N'), ('K', 'N'), ('U', 'X'), ('E', 'B')):
        assert tip(a, b) and tip(a, b) == tip(b, a)
    assert len(TIPS) == 4 and LEARNED_AFTER == 3


def test_no_tip_for_other_pairs_or_correct():
    assert tip('A', 'B') is None and tip('M', 'M') is None and tip(None, 'M') is None


def test_judge_messages():
    assert judge('B', 'B') == {'type': 'learn_result', 'target': 'B', 'signed': 'B', 'correct': True, 'tip': None}
    wrong = judge('M', 'N')
    assert wrong['correct'] is False and 'three fingers' in wrong['tip']
    assert judge('A', 'Y')['tip'] is None
