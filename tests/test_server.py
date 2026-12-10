"""Server basics: info endpoint, static pages and a solo practice session with real frames."""
import pytest
from fastapi.testclient import TestClient

from src.api.server import create_app


@pytest.fixture(scope='module')
def client(service):
    with TestClient(create_app(service, max_fps=None)) as c:
        yield c


def test_info_and_static_pages(client):
    info = client.get('/api/info').json()
    assert info['model'] == 'svm' and len(info['classes']) == 28
    assert 'J' in info['letters'] and info['control_signs'] == ['Space', 'Speak', 'Confirm']
    for page in ('/', '/practice.html', '/chart.html', '/talk.html', '/learn.html', '/play.html', '/board.html', '/js/room.js', '/js/progress.js', '/css/arena.css', '/js/camera.js', '/refs/A.png'):
        assert client.get(page).status_code == 200, page
    assert client.get('/js/camera.js').headers['cache-control'] == 'no-cache'
    assert 'cache-control' not in client.get('/refs/A.png').headers


def test_solo_practice_confirms_real_frames(client, real_frame):
    with client.websocket_connect('/ws') as ws:
        ws.send_json({'type': 'solo_start', 'mode': 'practice'})
        assert ws.receive_json() == {'type': 'solo_start', 'mode': 'practice', 'target': None}
        frame = real_frame('V')
        states = []
        for _ in range(10):
            ws.send_json({'type': 'frame', 'lm': frame})
            msg = ws.receive_json()
            assert msg['type'] == 'prediction'
            states.append(msg['state'])
            if msg['confirmed']:
                assert msg['confirmed'] == 'V'
        assert states.count('CONFIRMED') == 1 and states[-1] == 'LOCKED'
        assert msg['top3'][0]['label'] == 'V'
        ws.send_json({'type': 'frame', 'lm': None})
        assert ws.receive_json()['state'] == 'NO_HAND'


def test_protocol_errors_keep_connection_open(client, real_frame):
    with client.websocket_connect('/ws') as ws:
        ws.send_json({'type': 'frame', 'lm': real_frame('A')})
        assert ws.receive_json()['type'] == 'error'                # no session yet
        ws.send_text('not json')
        assert ws.receive_json() == {'type': 'error', 'message': 'invalid JSON'}
        ws.send_json({'type': 'solo_start', 'mode': 'dance'})
        assert ws.receive_json()['type'] == 'error'
        ws.send_json({'type': 'solo_start', 'mode': 'practice', 'target': 'Z'})
        assert ws.receive_json()['type'] == 'error'
        ws.send_json({'type': 'solo_start', 'mode': 'practice'})
        ws.receive_json()
        ws.send_json({'type': 'frame', 'lm': [0.1] * 10})
        assert ws.receive_json()['type'] == 'error'
        ws.send_text('x' * 9000)
        assert ws.receive_json()['message'] == 'message too large'
        ws.send_json({'type': 'ping', 't': 5})
        assert ws.receive_json() == {'type': 'pong', 't': 5}


def test_frames_faster_than_limit_are_dropped(service, real_frame):
    now = [0.0]
    with TestClient(create_app(service, clock=lambda: now[0], max_fps=20)) as c, c.websocket_connect('/ws') as ws:
        ws.send_json({'type': 'solo_start', 'mode': 'practice'})
        ws.receive_json()
        ws.send_json({'type': 'frame', 'lm': real_frame('B')})       # t=0 accepted
        assert ws.receive_json()['type'] == 'prediction'
        now[0] = 0.01
        ws.send_json({'type': 'frame', 'lm': real_frame('B')})       # 10 ms later: dropped
        ws.send_json({'type': 'ping', 't': 1})
        assert ws.receive_json() == {'type': 'pong', 't': 1}
        now[0] = 0.2
        ws.send_json({'type': 'frame', 'lm': real_frame('B')})
        assert ws.receive_json()['type'] == 'prediction'


def test_set_target_reports_rank(client, real_frame):
    with client.websocket_connect('/ws') as ws:
        ws.send_json({'type': 'solo_start', 'mode': 'practice', 'target': 'L'})
        assert ws.receive_json()['target'] == 'L'
        ws.send_json({'type': 'frame', 'lm': real_frame('L')})
        msg = ws.receive_json()
        assert msg['target_rank'] == 1 and msg['target_margin'] > 0
        ws.send_json({'type': 'set_target', 'target': 'B'})
        assert ws.receive_json()['target'] == 'B'
        ws.send_json({'type': 'frame', 'lm': real_frame('L')})
        assert ws.receive_json()['target_rank'] > 1
