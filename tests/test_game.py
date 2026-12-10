"""Game engine with a fake clock: no sleeping, fully deterministic."""
import pytest

from src.api.game import GameEngine, GameConfig, GameError, letter_sequence, LETTER_POOL


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


class FixedRng:
    """Deterministic stand-in for SystemRandom (codes and seeds)."""
    def __init__(self):
        import random
        self.r = random.Random(7)

    def choice(self, seq):
        return self.r.choice(seq)

    def randrange(self, n):
        return self.r.randrange(n)


def types(events):
    return [m['type'] for _, m in events]


def setup(names=('Ana', 'Ben'), **cfg):
    clock = Clock()
    eng = GameEngine(clock=clock, config=GameConfig(**cfg), rng=FixedRng())
    room, host, _ = eng.create_room(names[0], seed=42)
    for n in names[1:]:
        eng.join(room.code, n)
    return eng, clock, room


def start_round(eng, clock, room):
    events = eng.start_match(room.code, room.host)
    assert types(events) == ['match_start', 'room_state']
    clock.advance(eng.config.ready_seconds)
    events = eng.tick()[room.code]
    assert types(events) == ['round_start']
    return events[0][1]


# ---------------------------------------------------------------- sequence
def test_sequence_seeded_no_immediate_repeats_no_j_or_controls():
    a = letter_sequence(5, 200)
    assert a == letter_sequence(5, 200) and a != letter_sequence(6, 200)
    assert all(x != y for x, y in zip(a, a[1:]))
    assert set(a) <= set(LETTER_POOL) and 'J' not in a
    assert not {'Space', 'Speak', 'Confirm'} & set(LETTER_POOL) and len(LETTER_POOL) == 24


# ---------------------------------------------------------------- rooms
def test_room_code_names_and_capacity():
    eng, clock, room = setup(('Ana',), max_players=3)
    assert len(room.code) == 4 and room.code.isalpha() and room.code.isupper()
    assert eng.room(room.code.lower()) is room
    eng.join(room.code, '  Ben  ')
    assert 'Ben' in room.players
    with pytest.raises(GameError, match='taken'):
        eng.join(room.code, 'ana')
    eng.join(room.code, 'Cy')
    with pytest.raises(GameError, match='full'):
        eng.join(room.code, 'Dee')
    for bad in ('', 'x' * 17, '<b>', None):
        with pytest.raises(GameError):
            eng.join(room.code, bad)
    with pytest.raises(GameError, match='No room'):
        eng.join('ZZZZ', 'Eve')


def test_only_host_starts_and_not_twice():
    eng, clock, room = setup()
    with pytest.raises(GameError, match='host'):
        eng.start_match(room.code, 'Ben')
    eng.start_match(room.code, 'Ana')
    with pytest.raises(GameError, match='running'):
        eng.start_match(room.code, 'Ana')


# ---------------------------------------------------------------- scoring
def test_scoring_speed_bonus_first_bonus_and_early_end():
    eng, clock, room = setup()
    rs = start_round(eng, clock, room)
    target = rs['target']
    assert rs['round'] == 1 and rs['ends_at'] - rs['started_at'] == 10
    wrong = 'A' if target != 'A' else 'B'

    clock.advance(2.0)
    ev = eng.submit(room.code, 'Ben', wrong)
    assert ev == [('Ben', {'type': 'answer', 'correct': False, 'signed': wrong, 'target': target})]
    ev = eng.submit(room.code, 'Ben', target)                # 2 s: 100 + 80 + 50 first
    assert ev[0][1] == {'type': 'player_correct', 'name': 'Ben', 'ms': 2000, 'points': 230, 'first': True, 'total': 230}
    assert eng.submit(room.code, 'Ben', target) == []       # already answered
    clock.advance(3.0)
    ev = eng.submit(room.code, 'Ana', target)                # 5 s: 100 + 50
    assert types(ev) == ['player_correct', 'round_end']      # everyone answered -> early end
    assert ev[0][1]['points'] == 150 and not ev[0][1]['first']
    end = ev[1][1]
    assert end['target'] == target and [r['name'] for r in end['results']] == ['Ben', 'Ana']
    lb = {r['name']: r for r in end['leaderboard']}
    assert lb['Ben']['points'] == 230 and lb['Ben']['wrong'] == 1 and lb['Ben']['accuracy'] == 0.5
    assert lb['Ana']['accuracy'] == 1.0 and lb['Ana']['avg_ms'] == 5000
    assert room.players['Ben'].points == 230                 # wrong answers never subtract


def test_timeout_ends_round_and_late_answers_are_ignored():
    eng, clock, room = setup()
    rs = start_round(eng, clock, room)
    clock.advance(4)
    eng.submit(room.code, 'Ana', rs['target'])
    clock.advance(5.9)
    assert eng.tick() == {}
    clock.advance(0.1)                                       # exactly 10 s
    assert eng.submit(room.code, 'Ben', rs['target']) == []
    ev = eng.tick()[room.code]
    assert types(ev) == ['round_end']
    res = {r['name']: r for r in ev[0][1]['results']}
    assert res['Ana']['correct'] and not res['Ben']['correct'] and res['Ben']['points'] == 0


def test_speed_bonus_is_linear():
    eng, clock, room = setup(('Ana', 'Ben', 'Cy', 'Dee'))
    rs = start_round(eng, clock, room)
    got = {}
    for name, t in (('Ana', 0.0), ('Ben', 2.5), ('Cy', 5.0), ('Dee', 9.9)):
        clock.t = rs['started_at'] + t
        got[name] = eng.submit(room.code, name, rs['target'])[0][1]['points']
    assert got == {'Ana': 250, 'Ben': 175, 'Cy': 150, 'Dee': 101}


def test_full_match_breaks_and_final_leaderboard():
    eng, clock, room = setup(('Ana', 'Ben', 'Cy'))
    rs = start_round(eng, clock, room)
    targets = []
    for rnd in range(1, 11):
        assert rs['round'] == rnd
        targets.append(rs['target'])
        clock.advance(1)
        eng.submit(room.code, 'Ana', rs['target'])
        if rnd % 2:
            clock.advance(1)
            eng.submit(room.code, 'Ben', rs['target'])
        clock.advance(10)                                    # Cy never answers -> timeout
        ev = eng.tick()[room.code]
        assert types(ev) == ['round_end'] and ev[0][1]['last'] == (rnd == 10)
        clock.advance(2.9)
        assert eng.tick() == {}                              # 3 s break
        clock.advance(0.1)
        ev = eng.tick()[room.code]
        if rnd < 10:
            assert types(ev) == ['round_start']
            rs = ev[0][1]
        else:
            assert types(ev) == ['match_end', 'room_state']
            final = ev[0][1]['leaderboard']
    assert targets == letter_sequence(42, 10)
    assert [r['name'] for r in final] == ['Ana', 'Ben', 'Cy'] and [r['rank'] for r in final] == [1, 2, 3]
    ana, ben, cy = final
    assert ana['points'] == 10 * 240 and ana['correct'] == 10 and ana['avg_ms'] == 1000
    assert ben['points'] == 5 * 180 and ben['correct'] == 5 and ben['avg_ms'] == 2000
    assert cy['points'] == 0 and cy['accuracy'] is None and cy['avg_ms'] is None
    assert room.phase == 'ended'
    # play again: host restarts, scores reset, new letters
    eng.start_match(room.code, 'Ana')
    assert all(p.points == 0 for p in room.players.values()) and room.sequence == letter_sequence(43, 10)


# ---------------------------------------------------------------- disconnects
def test_host_handover_on_leave_and_disconnect():
    eng, clock, room = setup(('Ana', 'Ben', 'Cy'))
    ev = eng.disconnect(room.code, 'Ana')
    assert room.host == 'Ben' and ev[0][1]['host'] == 'Ben'
    assert [p['connected'] for p in ev[0][1]['players']] == [False, True, True]
    eng.leave(room.code, 'Ben')
    assert room.host == 'Cy' and 'Ben' not in room.players


def test_disconnected_player_does_not_block_round_and_can_reconnect():
    eng, clock, room = setup(('Ana', 'Ben'))
    rs = start_round(eng, clock, room)
    clock.advance(1)
    eng.submit(room.code, 'Ana', rs['target'])
    ev = eng.disconnect(room.code, 'Ben')                    # only Ana left, she answered -> round ends
    assert types(ev) == ['room_state', 'round_end']
    clock.advance(3)
    assert types(eng.tick()[room.code]) == ['round_start']    # round 2 runs without Ben
    clock.advance(5)
    room_, player, ev = eng.join(room.code, 'ben')           # rejoin by name within 30 s
    assert player.name == 'Ben' and player.connected and types(ev) == ['room_state', 'round_start']
    assert ev[1][0] == 'Ben' and ev[1][1]['round'] == 2      # catches up with the running round


def test_reconnect_window_expires_and_token_takeover():
    eng, clock, room = setup(('Ana', 'Ben'))
    ben = room.players['Ben']
    with pytest.raises(GameError, match='taken'):
        eng.join(room.code, 'Ben')
    _, again, _ = eng.join(room.code, 'Ben', token=ben.token)   # same seat from a new tab
    assert again is ben
    eng.disconnect(room.code, 'Ben')
    clock.advance(29.9)
    assert eng.tick() == {}
    clock.advance(0.1)
    ev = eng.tick()[room.code]
    assert types(ev) == ['room_state'] and 'Ben' not in room.players
    _, fresh, _ = eng.join(room.code, 'Ben')                  # a brand-new Ben
    assert fresh is not ben and fresh.points == 0


def test_empty_room_is_deleted_after_grace():
    eng, clock, room = setup(('Ana',))
    eng.disconnect(room.code, 'Ana')
    clock.advance(30)
    eng.tick()
    assert room.code not in eng.rooms
