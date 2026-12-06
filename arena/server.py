"""Sign Arena FastAPI server: static pages plus one WebSocket (/ws) for every session.

A connection is one of:
  * SOLO   (`solo_start`: practice / learn / talk) with its own Recognizer,
  * PLAYER in a Sign Race room (`create_room` / `join_room`),
  * VIEWER of a room (`watch_room`, the projector board; sends no frames).
The browser sends only hand landmarks, never video. The pipeline is loaded once; each frame
is scored in the threadpool so the event loop never blocks. The game engine is authoritative
for timing and scoring; a background ticker (and every incoming message) advances it.
Message formats: arena/PROTOCOL.md.
"""
import asyncio
import contextlib
import json
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from .game import GameEngine, GameConfig, GameError
from .learn import judge, LEARNED_AFTER
from .recognizer import Recognizer, RecognizerConfig
from .talk import TalkBuilder

STATIC = Path(__file__).resolve().parent / 'static'
MAX_MESSAGE = 8192          # bytes; a frame is about 1.3 kB
SOLO_MODES = ('practice', 'learn', 'talk')
CONTROL_SIGNS = ('Space', 'Speak', 'Confirm')
MOTION_LETTERS = ('J',)


class ProtocolError(Exception):
    pass


# ====================================================================== solo sessions
class SoloSession:
    """One person practising alone: their own Recognizer, optional target letter."""

    def __init__(self, app_state, mode, target=None):
        if mode not in SOLO_MODES:
            raise ProtocolError(f'mode must be one of {", ".join(SOLO_MODES)}')
        self.mode = mode
        self.recognizer = app_state.new_recognizer()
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

    def __init__(self, app_state, mode='talk', target=None, restore=None):
        super().__init__(app_state, mode, None)
        self.builder = TalkBuilder()
        self.builder.restore(restore)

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


def make_solo(app_state, mode, target=None, restore=None):
    if mode == 'talk':
        return TalkSession(app_state, mode, target, restore)
    return SESSION_TYPES.get(mode, SoloSession)(app_state, mode, target)


# ====================================================================== rooms
class Hub:
    """Connections of every room; turns engine events into WebSocket messages."""

    def __init__(self, engine):
        self.engine = engine
        self.lock = asyncio.Lock()
        self.players = {}          # (code, name) -> Connection
        self.viewers = {}          # code -> set of Connection

    async def dispatch(self, code, events):
        for to, msg in events:
            if to is None:
                targets = [c for (cd, _), c in self.players.items() if cd == code]
                targets += list(self.viewers.get(code, ()))
            else:
                c = self.players.get((code, to))
                targets = [c] if c else []
            for conn in targets:
                await conn.deliver(msg)

    async def tick(self):
        async with self.lock:
            for code, events in self.engine.tick().items():
                await self.dispatch(code, events)
            # forget viewers of rooms that no longer exist
            for code in [c for c in self.viewers if c not in self.engine.rooms]:
                for conn in self.viewers.pop(code):
                    await conn.deliver({'type': 'error', 'message': 'The room has closed.'})


# ====================================================================== app
def create_app(service=None, clock=time.monotonic, max_fps=20, recognizer_config=None,
               game_config=None, game_rng=None, tick_interval=0.1):
    """Build the app. Tests inject a service, a fake clock, max_fps=None (no frame limit) and
    tick_interval=None (no background ticker: the game advances on every incoming message)."""
    if service is None:
        from .model import ModelService
        service = ModelService()

    @contextlib.asynccontextmanager
    async def lifespan(app):
        task = None
        if tick_interval:
            async def ticker():
                while True:
                    await asyncio.sleep(tick_interval)
                    try:
                        await app.state.hub.tick()
                    except Exception as exc:                  # never let the ticker die
                        print(f'[arena] tick error: {exc!r}')
            task = asyncio.create_task(ticker())
        yield
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title='Sign Arena', docs_url=None, redoc_url=None, lifespan=lifespan)
    cfg = recognizer_config or RecognizerConfig()
    app.state.service = service
    app.state.clock = clock
    app.state.min_interval = 1.0 / max_fps if max_fps else 0.0
    app.state.recognizer_config = cfg
    app.state.new_recognizer = lambda: Recognizer(service.classes, service.kind, cfg)
    app.state.hub = Hub(GameEngine(clock=clock, config=game_config or GameConfig(), rng=game_rng))

    @app.get('/api/info')
    def info():
        game = app.state.hub.engine.config
        return {
            'model': service.name, 'kind': service.kind, 'classes': service.classes,
            'letters': [c for c in service.classes if len(c) == 1],
            'control_signs': [c for c in CONTROL_SIGNS if c in service.classes],
            'motion_letters': list(MOTION_LETTERS),
            'hold_frames': cfg.hold, 'send_fps': 12, 'learned_after': LEARNED_AFTER,
            'margin_threshold': app.state.new_recognizer().threshold,
            'game': {'rounds': game.rounds, 'round_seconds': game.round_seconds,
                     'break_seconds': game.break_seconds, 'max_players': game.max_players,
                     'reconnect_seconds': game.reconnect_seconds},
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

    @app.middleware('http')
    async def revalidate_code(request, call_next):
        # Pages, scripts and styles: always revalidate, so an updated server never runs with
        # stale JavaScript from the browser cache. Reference images may be cached normally.
        response = await call_next(request)
        path = request.url.path
        if path == '/' or path.endswith(('.html', '.js', '.css')) or path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-cache'
        return response

    app.mount('/', StaticFiles(directory=STATIC, html=True), name='static')
    return app


class Connection:
    def __init__(self, app, socket):
        self.app = app
        self.hub = app.state.hub
        self.socket = socket
        self.solo = None
        self.room = None             # (code, name) while a player
        self.watching = None         # code while a board viewer
        self.recognizer = None       # player's recognizer
        self.last_frame = None
        self.open = True

    # ------------------------------------------------------------- sending
    async def send(self, msg):
        await self.socket.send_text(json.dumps(msg))

    async def deliver(self, msg):
        """Room message: keep the player's recognizer target in step, never raise."""
        if self.recognizer is not None:
            if msg['type'] == 'round_start':
                self.recognizer.set_target(msg['target'])
            elif msg['type'] in ('match_end', 'match_start'):
                self.recognizer.set_target(None)
        if not self.open:
            return
        try:
            await self.send(msg)
        except Exception:
            self.open = False

    async def error(self, message):
        await self.send({'type': 'error', 'message': message})

    # ------------------------------------------------------------- loop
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
            except (ProtocolError, GameError) as exc:
                await self.error(str(exc))
            await self.hub.tick()            # timers also advance on every message

    async def handle(self, msg):
        kind = msg['type']
        if kind == 'ping':
            await self.send({'type': 'pong', 't': msg.get('t')})
        elif kind == 'solo_start':
            await self.leave_room(explicit=True)
            self.solo = make_solo(self.app.state, msg.get('mode', 'practice'), msg.get('target'), msg.get('restore'))
            for out in self.solo.start_messages():
                await self.send(out)
        elif kind == 'frame':
            await self.frame(msg.get('lm'))
        elif kind == 'create_room':
            await self.create_room(msg)
        elif kind == 'join_room':
            await self.join_room(msg)
        elif kind == 'watch_room':
            await self.watch_room(msg)
        elif kind == 'start_match':
            if not self.room:
                raise ProtocolError('join a room first')
            async with self.hub.lock:
                code, name = self.room
                await self.hub.dispatch(code, self.hub.engine.start_match(code, name))
        elif kind == 'leave_room':
            await self.leave_room(explicit=True)
            await self.send({'type': 'left_room'})
        elif self.solo is not None:
            for out in self.solo.on_message(msg):
                await self.send(out)
        else:
            raise ProtocolError(f'unknown message type {kind!r}')

    # ------------------------------------------------------------- rooms
    async def _enter(self, room, player, events, created=False):
        """Register as the player's connection (taking over an older tab) and announce."""
        key = (room.code, player.name)
        old = self.hub.players.get(key)
        if old is not None and old is not self:
            old.room, old.recognizer = None, None
            await old.deliver({'type': 'error', 'message': 'You joined this room from another tab.'})
        self.hub.players[key] = self
        self.room = key
        self.recognizer = self.app.state.new_recognizer()
        await self.send({'type': 'room_joined', 'code': room.code, 'name': player.name,
                         'token': player.token, 'host': room.host == player.name, 'created': created})
        await self.hub.dispatch(room.code, events)

    async def create_room(self, msg):
        async with self.hub.lock:
            room, player, events = self.hub.engine.create_room(msg.get('name'))   # may raise: nothing changed
            await self._switch_locked()
            await self._enter(room, player, events, created=True)

    async def join_room(self, msg):
        code = str(msg.get('code') or '').strip().upper()
        if self.room and self.room[0] == code:
            raise ProtocolError('already in this room')
        async with self.hub.lock:
            room, player, events = self.hub.engine.join(code, msg.get('name'), msg.get('token'))
            await self._switch_locked()
            await self._enter(room, player, events)

    async def watch_room(self, msg):
        async with self.hub.lock:
            engine = self.hub.engine
            room = engine.room(msg.get('code'))
            await self._switch_locked()
            self.watching = room.code
            self.hub.viewers.setdefault(room.code, set()).add(self)
            await self.send({'type': 'watching', 'code': room.code})
            await self.send(engine.room_state(room))
            if room.round:
                await self.send({'type': 'leaderboard', 'leaderboard': engine.leaderboard(room)})
            for m in engine.resume_messages(room, None):
                await self.send(m)

    async def _switch_locked(self):
        """Before entering a new room/board/solo session: drop whatever this connection was doing."""
        self.solo = None
        await self._leave_locked(explicit=True)

    async def leave_room(self, explicit=False):
        """Leave the current room. explicit=False (socket closed) keeps the seat for reconnecting."""
        async with self.hub.lock:
            await self._leave_locked(explicit)

    async def _leave_locked(self, explicit):
        if self.watching:
            self.hub.viewers.get(self.watching, set()).discard(self)
            self.watching = None
        if not self.room:
            return
        code, name = self.room
        self.room, self.recognizer = None, None
        if self.hub.players.get((code, name)) is not self:
            return                           # another tab took over this seat
        del self.hub.players[(code, name)]
        engine = self.hub.engine
        events = engine.leave(code, name) if explicit else engine.disconnect(code, name)
        await self.hub.dispatch(code, events)

    # ------------------------------------------------------------- frames
    async def frame(self, lm):
        recognizer = self.solo.recognizer if self.solo else self.recognizer
        if recognizer is None:
            raise ProtocolError('send solo_start or join a room before frames')
        now = self.app.state.clock()
        if self.last_frame is not None and now - self.last_frame < self.app.state.min_interval:
            return                                   # client is sending too fast: drop quietly
        self.last_frame = now
        service = self.app.state.service
        if lm is None:
            scores = None
        else:
            try:
                service.check(lm)
            except ValueError as exc:
                raise ProtocolError(str(exc)) from None
            scores = await run_in_threadpool(service.scores, lm)
        pred = recognizer.update(scores)
        await self.send({'type': 'prediction', **pred})
        if self.solo:
            for out in self.solo.on_prediction(pred):
                await self.send(out)
        elif self.room and pred['confirmed']:
            async with self.hub.lock:
                code, name = self.room
                await self.hub.dispatch(code, self.hub.engine.submit(code, name, pred['confirmed']))

    async def close(self):
        self.open = False
        await self.leave_room(explicit=False)
        self.solo = None
