"""Multiplayer Sign Race over real WebSockets with real TEST-partition frames and a fake clock.

tick_interval=None: no background ticker, the game advances on every incoming message, so
moving the fake clock and sending a ping is enough to fire round timers deterministically.
"""
import pytest
from fastapi.testclient import TestClient

from src.api.game import GameConfig
from src.api.server import create_app


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def recv_until(ws, kind, limit=200):
    """Read messages until one of type `kind` arrives; returns (message, skipped)."""
    skipped = []
    for _ in range(limit):
        msg = ws.receive_json()
        if msg['type'] == kind:
            return msg, skipped
        skipped.append(msg)
    raise AssertionError(f'no {kind} message; got {[m["type"] for m in skipped]}')


def sign(ws, lm, frames=8):
    """Send the same frame `frames` times; return the predictions."""
    preds = []
    for _ in range(frames):
        ws.send_json({'type': 'frame', 'lm': lm})
        pred, _ = recv_until(ws, 'prediction')
        preds.append(pred)
    return preds


def tick(ws):
    ws.send_json({'type': 'ping', 't': 0})


@pytest.fixture
def game(service):
    clock = Clock()
    app = create_app(service, clock=clock, max_fps=None, tick_interval=None, game_config=GameConfig(rounds=2))
    with TestClient(app) as client:
        yield client, clock


def other_letter(target):
    return 'W' if target != 'W' else 'V'


def test_room_match_with_real_frames(game, real_frame):
    client, clock = game
    with client.websocket_connect('/ws') as ana, client.websocket_connect('/ws') as ben, \
            client.websocket_connect('/ws') as cy, client.websocket_connect('/ws') as board:
        ana.send_json({'type': 'create_room', 'name': 'Ana'})
        joined = ana.receive_json()
        assert joined['type'] == 'room_joined' and joined['host'] and joined['token']
        code = joined['code']
        for ws, name in ((ben, 'Ben'), (cy, 'Cy')):
            ws.send_json({'type': 'join_room', 'code': code.lower(), 'name': name})
            assert ws.receive_json()['name'] == name
        state, _ = recv_until(cy, 'room_state')
        assert [p['name'] for p in state['players']] == ['Ana', 'Ben', 'Cy'] and state['host'] == 'Ana'

        board.send_json({'type': 'watch_room', 'code': code})
        assert board.receive_json() == {'type': 'watching', 'code': code}

        ben.send_json({'type': 'start_match'})                      # not the host
        err, _ = recv_until(ben, 'error')
        assert 'host' in err['message']
        ana.send_json({'type': 'start_match'})
        for ws in (ana, ben, cy, board):
            assert recv_until(ws, 'match_start')[0]['rounds'] == 2

        # ---------------- round 1
        clock.t += 3
        tick(ana)
        r1 = {}
        for name, ws in (('ana', ana), ('ben', ben), ('cy', cy), ('board', board)):
            r1[name] = recv_until(ws, 'round_start')[0]
        target = r1['ana']['target']
        assert r1['board']['target'] == target and r1['ana']['round'] == 1
        assert target != 'J' and len(target) == 1

        clock.t += 1.0                                              # Ben correct after 1 s
        preds = sign(ben, real_frame(target))
        assert preds[0]['target'] == target and preds[0]['target_rank'] == 1
        assert preds[-1]['confirmed'] == target
        pc, _ = recv_until(board, 'player_correct')
        assert pc == {'type': 'player_correct', 'name': 'Ben', 'ms': 1000, 'points': 240, 'first': True, 'total': 240}

        clock.t += 1.0                                              # Ana first signs a wrong letter
        wrong = other_letter(target)
        assert sign(ana, real_frame(wrong))[-1]['confirmed'] == wrong
        ans, _ = recv_until(ana, 'answer')
        assert ans == {'type': 'answer', 'correct': False, 'signed': wrong, 'target': target}
        sign(ana, None, 1)                                          # hand down
        sign(ana, real_frame(target))
        pc, _ = recv_until(ana, 'player_correct')
        assert pc['name'] == 'Ana' and pc['ms'] == 2000 and pc['points'] == 180 and not pc['first']

        clock.t += 8.0                                              # Cy never answers: 10 s timeout
        tick(cy)
        end, _ = recv_until(board, 'round_end')
        assert end['round'] == 1 and end['target'] == target and not end['last']
        assert [(r['name'], r['correct']) for r in end['results']] == [('Ben', True), ('Ana', True), ('Cy', False)]

        # ---------------- Cy drops and reconnects by name during the break
        cy.close()
        state, _ = recv_until(ana, 'room_state')
        while next(p for p in state['players'] if p['name'] == 'Cy')['connected']:
            state, _ = recv_until(ana, 'room_state')
        with client.websocket_connect('/ws') as cy2:
            cy2.send_json({'type': 'join_room', 'code': code, 'name': 'Cy'})
            assert cy2.receive_json()['type'] == 'room_joined'

            # ---------------- round 2: everyone correct -> early end
            clock.t += 3
            tick(ana)
            r2 = recv_until(cy2, 'round_start')[0]
            t2 = r2['target']
            assert r2['round'] == 2 and t2 != target
            for ws, dt in ((ana, 0.5), (ben, 0.5), (cy2, 0.5)):
                clock.t += dt
                sign(ws, None, 1)
                sign(ws, real_frame(t2))
            end2, skipped = recv_until(board, 'round_end')
            assert [m['name'] for m in skipped if m['type'] == 'player_correct'] == ['Ana', 'Ben', 'Cy']
            assert end2['last'] and all(r['correct'] for r in end2['results'])

            clock.t += 3
            tick(ben)
            final = recv_until(board, 'match_end')[0]['leaderboard']
            assert recv_until(cy2, 'match_end')[0]['leaderboard'] == final

    by = {r['name']: r for r in final}
    assert [r['name'] for r in final] == ['Ben', 'Ana', 'Cy']
    assert by['Ana']['points'] == 180 + 245 and by['Ana']['wrong'] == 1 and by['Ana']['accuracy'] == 0.667
    assert by['Ben']['points'] == 240 + 190 and by['Ben']['accuracy'] == 1.0 and by['Ben']['avg_ms'] == 1000
    assert by['Cy']['points'] == 185 and by['Cy']['correct'] == 1 and by['Cy']['avg_ms'] == 1500


def test_host_leaves_next_player_becomes_host(game):
    client, _clock = game
    with client.websocket_connect('/ws') as ana, client.websocket_connect('/ws') as ben:
        ana.send_json({'type': 'create_room', 'name': 'Ana'})
        code = ana.receive_json()['code']
        ben.send_json({'type': 'join_room', 'code': code, 'name': 'Ben'})
        ben.receive_json()
        ben.send_json({'type': 'join_room', 'code': 'QQQQ', 'name': 'Ben'})
        assert recv_until(ben, 'error')[0]['message'] == 'No room with code QQQQ.'
        ana.send_json({'type': 'leave_room'})
        state, _ = recv_until(ben, 'room_state')
        while state['host'] != 'Ben':
            state, _ = recv_until(ben, 'room_state')
        assert [p['name'] for p in state['players']] == ['Ben']
        ben.send_json({'type': 'start_match'})                     # new host may start
        assert recv_until(ben, 'match_start')[0]['type'] == 'match_start'


def test_name_taken_and_token_takeover(game):
    client, _clock = game
    with client.websocket_connect('/ws') as ana, client.websocket_connect('/ws') as other:
        ana.send_json({'type': 'create_room', 'name': 'Ana'})
        joined = ana.receive_json()
        other.send_json({'type': 'join_room', 'code': joined['code'], 'name': 'ANA'})
        assert 'taken' in recv_until(other, 'error')[0]['message']
        other.send_json({'type': 'join_room', 'code': joined['code'], 'name': 'Ana', 'token': joined['token']})
        again = other.receive_json()
        assert again['type'] == 'room_joined' and again['host']
        assert 'another tab' in recv_until(ana, 'error')[0]['message']
