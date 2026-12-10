"""Learn mode helpers: feedback for a confirmed sign and tips for letters the model often confuses.

Progress (attempts, successes, learned) lives in the browser's localStorage; the server only
judges each confirmation against the current target.
"""

LEARNED_AFTER = 3          # correct hold-to-confirm attempts needed to mark a letter learned

# Known confusions of the saved models, with a one-line description of the difference.
TIPS = {
    frozenset('MN'): 'M tucks the thumb under three fingers (index, middle, ring); N tucks it under only two.',
    frozenset('KN'): 'K points index and middle fingers up in a V with the thumb touching the middle finger; '
                     'N folds them down over the thumb.',
    frozenset('UX'): 'U holds index and middle fingers straight up together; X uses only the index finger, bent like a hook.',
    frozenset('EB'): 'B keeps all four fingers straight up with the thumb across the palm; '
                     'E curls the fingertips down onto the thumb.',
}


def tip(target, signed):
    """One-line tip when `signed` is a known confusion of `target`, else None."""
    if not target or not signed or target == signed:
        return None
    return TIPS.get(frozenset((target, signed)))


def judge(target, signed):
    """The learn_result message for one confirmed sign."""
    correct = signed == target
    return {'type': 'learn_result', 'target': target, 'signed': signed, 'correct': correct,
            'tip': None if correct else tip(target, signed)}
