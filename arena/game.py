"""Sign Race game engine (pure Python, injectable clock; the server is only transport).

Rooms have a 4-letter code. The host creates the room, players join with name + code
(max 8, unique names), the host starts. A match is `rounds` rounds; every player gets the
SAME target letter from a seeded sequence (no immediate repeats, no J, no control signs).
A round ends when every connected player has signed it correctly or after `round_seconds`.

Scoring per round: 100 for correct + speed bonus up to 100 (linear: 100 at 0 s, 0 at the
time limit) + 50 for the first correct player. Wrong confirmations are counted, never
subtracted. Leaderboard: points, correct rounds, accuracy (= correct / all confirmed signs)
and average reaction time of correct answers.

Disconnects: the player is marked away at once (does not block the round, loses host to the
next player in join order) and can rejoin by name within `reconnect_seconds`; after that
they are removed. Every public method returns a list of (recipient, message) events:
recipient None = whole room (players and board viewers), otherwise a player name.
"""
import random
import secrets
import string
import time
from dataclasses import dataclass, field

LETTER_POOL = tuple(c for c in 'ABCDEFGHIKLMNOPQRSTUVWXY')       # A-Y without J (motion letter)
CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ'                          # no I / O (look like 1 / 0)
NAME_CHARS = set(string.ascii_letters + string.digits + ' _-.\'')


class GameError(Exception):
    pass


@dataclass
class GameConfig:
    rounds: int = 10
    round_seconds: float = 10.0
    break_seconds: float = 3.0
    ready_seconds: float = 3.0
    max_players: int = 8
    reconnect_seconds: float = 30.0
    points_correct: int = 100
    speed_bonus: int = 100
    first_bonus: int = 50


@dataclass
class Player:
    name: str
    order: int
    token: str
    connected: bool = True
    away_since: float = None
    points: int = 0
    correct: int = 0
    wrong: int = 0
    times_ms: list = field(default_factory=list)
    answered: bool = False          # correct in the current round
    round_points: int = 0
    round_ms: int = None

    def reset_match(self):
        self.points, self.correct, self.wrong, self.times_ms = 0, 0, 0, []
        self.answered, self.round_points, self.round_ms = False, 0, None


@dataclass
class Room:
    code: str
    host: str
    players: dict = field(default_factory=dict)       # name -> Player, insertion = join order
    phase: str = 'lobby'                              # lobby | starting | round | break | ended
    round: int = 0
    sequence: list = field(default_factory=list)
    seed: int = None
    target: str = None
    started_at: float = None
    ends_at: float = None
    next_at: float = None
    first: str = None
    joined: int = 0
    empty_since: float = None

    def connected(self):
        return [p for p in self.players.values() if p.connected]


def letter_sequence(seed, n, pool=LETTER_POOL):
    """Seeded sequence of n letters from pool with no letter twice in a row."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        out.append(rng.choice([c for c in pool if not out or c != out[-1]]))
    return out


def clean_name(name):
    if not isinstance(name, str):
        raise GameError('Enter a name.')
    name = ' '.join(name.split())
    if not 1 <= len(name) <= 16:
        raise GameError('Names must be 1 to 16 characters.')
    if not set(name) <= NAME_CHARS:
        raise GameError('Use letters, digits, spaces, - _ . or \' in names.')
    return name


class GameEngine:
    def __init__(self, clock=time.monotonic, config=None, rng=None, pool=LETTER_POOL):
        self.clock = clock
        self.config = config or GameConfig()
        self.rng = rng or random.SystemRandom()
        self.pool = tuple(pool)
        self.rooms = {}

    # ------------------------------------------------------------------ lookup
    def room(self, code):
        code = (code or '').strip().upper() if isinstance(code, str) else ''
        if code not in self.rooms:
            raise GameError(f'No room with code {code or "?"}.')
        return self.rooms[code]

    def _new_code(self):
        for _ in range(1000):
            code = ''.join(self.rng.choice(CODE_ALPHABET) for _ in range(4))
            if code not in self.rooms:
                return code
        raise GameError('No free room codes.')

    # ------------------------------------------------------------------ rooms
    def create_room(self, name, seed=None):
        name = clean_name(name)
        room = Room(code=self._new_code(), host=name)
        room.seed = seed
        self.rooms[room.code] = room
        player = self._add(room, name)
        return room, player, [(None, self.room_state(room))]

    def join(self, code, name, token=None):
        """Join, or rejoin by name (away player, or matching token for a still-open seat)."""
        room = self.room(code)
        name = clean_name(name)
        existing = next((p for p in room.players.values() if p.name.casefold() == name.casefold()), None)
        if existing is not None:
            if existing.connected and token != existing.token:
                raise GameError(f'The name {name} is taken in this room.')
            existing.connected, existing.away_since = True, None
            room.empty_since = None
            events = [(None, self.room_state(room))]
            events += [(existing.name, m) for m in self.resume_messages(room, existing)]
            return room, existing, events
        if len(room.players) >= self.config.max_players:
            raise GameError(f'Room {room.code} is full ({self.config.max_players} players).')
        player = self._add(room, name)
        events = [(None, self.room_state(room))]
        events += [(player.name, m) for m in self.resume_messages(room, player)]
        return room, player, events

    def _add(self, room, name):
        room.joined += 1
        player = Player(name=name, order=room.joined, token=secrets.token_urlsafe(12))
        room.players[name] = player
        room.empty_since = None
        return player

    def disconnect(self, code, name):
        """Connection lost: away now, removed after reconnect_seconds unless they rejoin."""
        room = self.rooms.get(code)
        if not room or name not in room.players:
            return []
        p = room.players[name]
        p.connected, p.away_since = False, self.clock()
        return self._after_departure(room, name)

    def leave(self, code, name):
        """Explicit leave: removed at once."""
        room = self.rooms.get(code)
        if not room or name not in room.players:
            return []
        del room.players[name]
        return self._after_departure(room, name)

    def _after_departure(self, room, name):
        if not room.connected() and room.empty_since is None:
            room.empty_since = self.clock()
        if room.host == name or room.host not in room.players:
            nxt = next((p.name for p in sorted(room.players.values(), key=lambda p: p.order) if p.connected), None)
            if nxt:
                room.host = nxt
        events = [(None, self.room_state(room))]
        if room.phase == 'round':
            events += self._maybe_end_round(room, self.clock())
        return events

    # ------------------------------------------------------------------ match flow
    def start_match(self, code, name):
        room = self.room(code)
        if name != room.host:
            raise GameError('Only the host can start the match.')
        if room.phase not in ('lobby', 'ended'):
            raise GameError('The match is already running.')
        if not room.connected():
            raise GameError('No players in the room.')
        now = self.clock()
        seed = room.seed if room.seed is not None else self.rng.randrange(2 ** 32)
        room.seed = None if room.seed is None else room.seed + 1      # fixed seeds still vary per match
        room.sequence = letter_sequence(seed, self.config.rounds, self.pool)
        for p in room.players.values():
            p.reset_match()
        room.phase, room.round, room.target, room.first = 'starting', 0, None, None
        room.next_at = now + self.config.ready_seconds
        start = {'type': 'match_start', 'rounds': self.config.rounds, 'starts_at': room.next_at,
                 'round_seconds': self.config.round_seconds, 'server_now': now}
        return [(None, start), (None, self.room_state(room))]

    def _begin_round(self, room, now):
        room.round += 1
        room.target = room.sequence[room.round - 1]
        room.phase, room.first = 'round', None
        room.started_at, room.ends_at = now, now + self.config.round_seconds
        for p in room.players.values():
            p.answered, p.round_points, p.round_ms = False, 0, None
        return [(None, self.round_start(room, now))]

    def round_start(self, room, now):
        return {'type': 'round_start', 'round': room.round, 'rounds': self.config.rounds, 'target': room.target,
                'started_at': room.started_at, 'ends_at': room.ends_at, 'server_now': now,
                'answered': [p.name for p in room.players.values() if p.answered]}

    def submit(self, code, name, label):
        """A player's recognizer confirmed `label`."""
        room = self.rooms.get(code)
        now = self.clock()
        if not room or room.phase != 'round' or name not in room.players or now >= room.ends_at:
            return []                      # between rounds, or too late: ignored (tick ends the round)
        p = room.players[name]
        if p.answered:
            return []
        if label != room.target:
            p.wrong += 1
            return [(name, {'type': 'answer', 'correct': False, 'signed': label, 'target': room.target})]
        cfg = self.config
        elapsed = now - room.started_at
        ms = int(round(elapsed * 1000))
        bonus = int(round(cfg.speed_bonus * max(0.0, 1.0 - elapsed / cfg.round_seconds)))
        first = room.first is None
        points = cfg.points_correct + bonus + (cfg.first_bonus if first else 0)
        if first:
            room.first = name
        p.answered, p.round_points, p.round_ms = True, points, ms
        p.points += points
        p.correct += 1
        p.times_ms.append(ms)
        events = [(None, {'type': 'player_correct', 'name': name, 'ms': ms, 'points': points, 'first': first,
                          'total': p.points})]
        return events + self._maybe_end_round(room, now)

    def _maybe_end_round(self, room, now):
        active = room.connected()
        if room.phase == 'round' and active and all(p.answered for p in active):
            return self._end_round(room, now)
        return []

    def _end_round(self, room, now):
        last = room.round >= self.config.rounds
        room.phase = 'break'
        room.next_at = now + self.config.break_seconds
        results = [{'name': p.name, 'correct': p.answered, 'ms': p.round_ms, 'points': p.round_points,
                    'first': p.name == room.first} for p in room.players.values()]
        results.sort(key=lambda r: (not r['correct'], r['ms'] if r['ms'] is not None else 0, r['name']))
        return [(None, {'type': 'round_end', 'round': room.round, 'rounds': self.config.rounds,
                        'target': room.target, 'results': results, 'leaderboard': self.leaderboard(room),
                        'next_at': room.next_at, 'server_now': now, 'last': last})]

    def _end_match(self, room, now):
        room.phase, room.target, room.next_at = 'ended', None, None
        return [(None, {'type': 'match_end', 'leaderboard': self.leaderboard(room), 'rounds': self.config.rounds}),
                (None, self.room_state(room))]

    # ------------------------------------------------------------------ time
    def tick(self, now=None):
        """Advance every room; returns {code: events}. Removes expired players and empty rooms."""
        now = self.clock() if now is None else now
        out = {}
        for code in list(self.rooms):
            events = self.tick_room(self.rooms[code], now)
            if events:
                out[code] = events
        return out

    def tick_room(self, room, now):
        events = []
        cfg = self.config
        expired = [p.name for p in room.players.values()
                   if not p.connected and now - p.away_since >= cfg.reconnect_seconds]
        for name in expired:
            del room.players[name]
        if expired:
            events.append((None, self.room_state(room)))
        if not room.players or (room.empty_since is not None and now - room.empty_since >= cfg.reconnect_seconds):
            self.rooms.pop(room.code, None)
            return events
        if room.phase == 'starting' and now >= room.next_at:
            events += self._begin_round(room, now)
        elif room.phase == 'round' and now >= room.ends_at:
            events += self._end_round(room, now)
        elif room.phase == 'break' and now >= room.next_at:
            events += self._end_match(room, now) if room.round >= cfg.rounds else self._begin_round(room, now)
        return events

    # ------------------------------------------------------------------ views
    def leaderboard(self, room):
        rows = []
        for p in room.players.values():
            tries = p.correct + p.wrong
            rows.append({'name': p.name, 'points': p.points, 'correct': p.correct, 'wrong': p.wrong,
                         'rounds': room.round, 'accuracy': round(p.correct / tries, 3) if tries else None,
                         'avg_ms': int(round(sum(p.times_ms) / len(p.times_ms))) if p.times_ms else None,
                         'connected': p.connected})
        rows.sort(key=lambda r: (-r['points'], -r['correct'],
                                 r['avg_ms'] if r['avg_ms'] is not None else float('inf'), r['name'].casefold()))
        for i, r in enumerate(rows, 1):
            r['rank'] = i
        return rows

    def room_state(self, room):
        return {'type': 'room_state', 'code': room.code, 'host': room.host, 'phase': room.phase,
                'round': room.round, 'rounds': self.config.rounds, 'max_players': self.config.max_players,
                'players': [{'name': p.name, 'connected': p.connected, 'points': p.points,
                             'answered': p.answered, 'host': p.name == room.host}
                            for p in sorted(room.players.values(), key=lambda p: p.order)]}

    def resume_messages(self, room, player):
        """What a (re)joining player needs to catch up with a running match."""
        now = self.clock()
        if room.phase == 'starting':
            return [{'type': 'match_start', 'rounds': self.config.rounds, 'starts_at': room.next_at,
                     'round_seconds': self.config.round_seconds, 'server_now': now}]
        if room.phase == 'round':
            return [self.round_start(room, now)]
        return []
