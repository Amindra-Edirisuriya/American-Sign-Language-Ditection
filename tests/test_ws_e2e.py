"""End-to-end WebSocket sessions with real TEST-partition frames (rooms are added in phase 6)."""
import pytest
from fastapi.testclient import TestClient

from src.api.server import create_app


@pytest.fixture(scope='module')
def client(service):
    with TestClient(create_app(service, max_fps=None)) as c:
        yield c


def hold(ws, lm, frames=10):
    """Send the same frame several times; return predictions and any extra messages."""
    preds, extra = [], []
    for _ in range(frames):
        ws.send_json({'type': 'frame', 'lm': lm})
        pred = ws.receive_json()
        assert pred['type'] == 'prediction'
        preds.append(pred)
        if pred['confirmed'] and ws.mode in ('talk', 'learn'):
            extra.append(ws.receive_json())
    return preds, extra


def start(ws, mode, **kw):
    ws.mode = mode
    ws.send_json({'type': 'solo_start', 'mode': mode, **kw})
    first = ws.receive_json()
    assert first['type'] == 'solo_start' and first['mode'] == mode
    return first


def test_talk_session_spells_words_from_real_frames(client, real_frame):
    with client.websocket_connect('/ws') as ws:
        start(ws, 'talk')
        assert ws.receive_json() == {'type': 'talk_state', 'word': '', 'sentence': '', 'history': [],
                                     'speak_now': None, 'last': None}
        states = []
        for label in ['B', 'A', 'L', None, 'L', 'Confirm', 'H', 'I', 'Speak']:
            if label is None:                      # hand down between the two Ls
                hold(ws, None, 1)
                continue
            preds, extra = hold(ws, real_frame(label))
            assert [p['confirmed'] for p in preds if p['confirmed']] == [label]
            assert len(extra) == 1 and extra[0]['type'] == 'talk_state'
            states.append(extra[0])
        assert states[3]['word'] == 'BALL'
        assert states[4]['sentence'] == 'BALL' and states[4]['word'] == ''
        assert states[6]['word'] == 'HI'
        final = states[-1]
        assert final['speak_now'] == 'BALL HI' and final['sentence'] == '' and final['history'] == ['BALL HI']

        ws.send_json({'type': 'talk_action', 'action': 'backspace'})
        assert ws.receive_json()['word'] == ''
        ws.send_json({'type': 'talk_action', 'action': 'dance'})
        assert ws.receive_json()['type'] == 'error'


def test_talk_holding_a_letter_does_not_repeat_it(client, real_frame):
    with client.websocket_connect('/ws') as ws:
        start(ws, 'talk')
        ws.receive_json()
        _, extra = hold(ws, real_frame('Y'), 40)
        assert [e['word'] for e in extra] == ['Y']


def test_learn_session_reports_rank_margin_and_results(client, real_frame):
    with client.websocket_connect('/ws') as ws:
        assert start(ws, 'learn', target='B')['target'] == 'B'
        preds, extra = hold(ws, real_frame('B'))
        assert all(p['target'] == 'B' and p['target_rank'] == 1 and p['target_margin'] > 0 for p in preds)
        assert extra == [{'type': 'learn_result', 'target': 'B', 'signed': 'B', 'correct': True, 'tip': None}]

        # the same letter again needs the hand to drop first
        _, extra = hold(ws, real_frame('B'), 10)
        assert extra == []
        hold(ws, None, 1)
        _, extra = hold(ws, real_frame('B'))
        assert [e['correct'] for e in extra] == [True]

        # a known confusion: target M, signing N gives a tip
        ws.send_json({'type': 'set_target', 'target': 'M'})
        assert ws.receive_json()['target'] == 'M'
        preds, extra = hold(ws, real_frame('N'))
        assert preds[-1]['target_rank'] > 1 and preds[-1]['target_margin'] < 0
        assert extra[0]['signed'] == 'N' and extra[0]['correct'] is False and 'M tucks' in extra[0]['tip']


def test_learn_without_target_sends_no_results(client, real_frame):
    with client.websocket_connect('/ws') as ws:
        start(ws, 'learn')
        ws.mode = 'practice'          # no learn_result expected
        preds, _ = hold(ws, real_frame('A'))
        assert preds[-1]['state'] == 'LOCKED' and preds[-1]['target_rank'] is None


def test_talk_reconnect_restores_text(client, real_frame):
    with client.websocket_connect('/ws') as ws:
        start(ws, 'talk')
        ws.receive_json()
        _, extra = hold(ws, real_frame('V'))
        kept = extra[-1]
    with client.websocket_connect('/ws') as ws:                 # new socket, as after a network drop
        start(ws, 'talk', restore={'word': kept['word'], 'sentence': 'HI', 'history': ['OK']})
        state = ws.receive_json()
        assert state['word'] == 'V' and state['sentence'] == 'HI' and state['history'] == ['OK']
