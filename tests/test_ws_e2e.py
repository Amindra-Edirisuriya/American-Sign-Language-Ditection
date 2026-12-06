"""End-to-end WebSocket sessions with real TEST-partition frames (rooms are added in phase 6)."""
import pytest
from fastapi.testclient import TestClient

from arena.server import create_app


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
        if pred['confirmed'] and ws.mode in ('talk',):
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
