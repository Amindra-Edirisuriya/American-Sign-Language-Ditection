"""Sign Arena FastAPI server: static pages plus one WebSocket (/ws) for every session.

A connection becomes a SOLO session (practice / learn / talk) with `solo_start`, or a ROOM
session (multiplayer Play) later on. The browser sends only hand landmarks, never video.
The pipeline is loaded once; each frame is scored in the threadpool so the event loop
never blocks. Message formats: arena/PROTOCOL.md.
"""
import json
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .recognizer import Recognizer, RecognizerConfig
from .talk import TalkBuilder
from .learn import judge, LEARNED_AFTER

STATIC = Path(__file__).resolve().parent / 'static'
MAX_MESSAGE = 8192          # bytes; a frame is about 1.3 kB
SOLO_MODES = ('practice', 'learn', 'talk')
CONTROL_SIGNS = ('Space', 'Speak', 'Confirm')
MOTION_LETTERS = ('J',)


class ProtocolError(Exception):
    pass


class SoloSession:
    """One person practising alone: their own Recognizer, optional target letter."""

    def __init__(self, app_state, mode, target=None):
        if mode not in SOLO_MODES:
            raise ProtocolError(f'mode must be one of {", ".join(SOLO_MODES)}')
        self.mode = mode
        self.service = app_state.service
        self.recognizer = Recognizer(self.service.classes, self.service.kind, app_state.recognizer_config)
        self.set_target(target)

    def set_target(self, target):
        try:
            self.recognizer.set_target(target)
            self.recognizer.reset()            # a new target starts a fresh attempt
        except ValueError as exc:
            raise ProtocolError(str(exc)) from None

    def started(self):
        return {'type': 'solo_start', 'mode': self.mode, 'target': self.recognizer.target}

    def start_messages(self):
        return [self.started()]

    def on_prediction(self, pred):
        """Extra messages produced by a prediction (none for practice)."""
        return []

    def on_message(self, msg):
        kind = msg.get('type')
        if kind == 'set_target':
            self.set_target(msg.get('target'))
            return [self.started()]
        raise ProtocolError(f'unknown message type {kind!r}')


class TalkSession(SoloSession):
    """Confirmed signs drive a TalkBuilder; the page renders the returned talk_state."""

    def __init__(self, app_state, mode='talk', target=None):
        super().__init__(app_state, mode, None)
        self.builder = TalkBuilder()

    def start_messages(self):
        return [self.started(), self.builder.state()]

    def on_prediction(self, pred):
        if pred['confirmed']:
            return [self.builder.sign(pred['confirmed'])]
        return []

    def on_message(self, msg):
        if msg.get('type') == 'talk_action':
            try:
                return [self.builder.action(msg.get('action'))]
            except ValueError as exc:
                raise ProtocolError(str(exc)) from None
        return super().on_message(msg)


class LearnSession(SoloSession):
    """Each confirmation while a target is set is judged; the page keeps the progress."""

    def on_prediction(self, pred):
        if pred['confirmed'] and self.recognizer.target:
            return [judge(self.recognizer.target, pred['confirmed'])]
        return []


SESSION_TYPES = {'talk': TalkSession, 'learn': LearnSession}


def make_solo(app_state, mode, target=None):
    return SESSION_TYPES.get(mode, SoloSession)(app_state, mode, target)


def create_app(service=None, clock=time.monotonic, max_fps=20, recognizer_config=None):
    """Build the app. Tests inject a service, a fake clock and max_fps=None (no frame limit)."""
    app = FastAPI(title='Sign Arena', docs_url=None, redoc_url=None)
    if service is None:
        from .model import ModelService
        service = ModelService()
    app.state.service = service
    app.state.clock = clock
    app.state.min_interval = 1.0 / max_fps if max_fps else 0.0
    app.state.recognizer_config = recognizer_config or RecognizerConfig()

    @app.get('/api/info')
    def info():
        cfg = app.state.recognizer_config
        return {
            'model': service.name, 'kind': service.kind, 'classes': service.classes,
            'letters': [c for c in service.classes if len(c) == 1],
            'control_signs': [c for c in CONTROL_SIGNS if c in service.classes],
            'motion_letters': list(MOTION_LETTERS),
            'hold_frames': cfg.hold, 'send_fps': 12, 'learned_after': LEARNED_AFTER,
            'margin_threshold': Recognizer(service.classes, service.kind, cfg).threshold,
        }

    @app.websocket('/ws')
    async def ws(socket: WebSocket):
        await socket.accept()
        conn = Connection(app, socket)
        try:
            await conn.run()
        except WebSocketDisconnect:
            pass
        finally:
            await conn.close()

    app.mount('/', StaticFiles(directory=STATIC, html=True), name='static')
    return app


class Connection:
    def __init__(self, app, socket):
        self.app = app
        self.socket = socket
        self.solo = None
        self.last_frame = None

    async def send(self, msg):
        await self.socket.send_text(json.dumps(msg))

    async def error(self, message):
        await self.send({'type': 'error', 'message': message})

    async def run(self):
        while True:
            text = await self.socket.receive_text()
            if len(text) > MAX_MESSAGE:
                await self.error('message too large')
                continue
            try:
                msg = json.loads(text)
                if not isinstance(msg, dict) or not isinstance(msg.get('type'), str):
                    raise ProtocolError('expected a JSON object with a "type"')
                await self.handle(msg)
            except json.JSONDecodeError:
                await self.error('invalid JSON')
            except ProtocolError as exc:
                await self.error(str(exc))

    async def handle(self, msg):
        kind = msg['type']
        if kind == 'ping':
            await self.send({'type': 'pong', 't': msg.get('t')})
        elif kind == 'solo_start':
            self.solo = make_solo(self.app.state, msg.get('mode', 'practice'), msg.get('target'))
            for out in self.solo.start_messages():
                await self.send(out)
        elif kind == 'frame':
            await self.frame(msg.get('lm'))
        elif self.solo is not None:
            for out in self.solo.on_message(msg):
                await self.send(out)
        else:
            raise ProtocolError(f'unknown message type {kind!r} (send solo_start first?)')

    async def frame(self, lm):
        if self.solo is None:
            raise ProtocolError('send solo_start before frames')
        now = self.app.state.clock()
        if self.last_frame is not None and now - self.last_frame < self.app.state.min_interval:
            return                                   # client is sending too fast: drop quietly
        self.last_frame = now
        if lm is None:
            scores = None
        else:
            try:
                self.app.state.service.check(lm)
            except ValueError as exc:
                raise ProtocolError(str(exc)) from None
            scores = await run_in_threadpool(self.app.state.service.scores, lm)
        pred = self.solo.recognizer.update(scores)
        await self.send({'type': 'prediction', **pred})
        for out in self.solo.on_prediction(pred):
            await self.send(out)

    async def close(self):
        self.solo = None
