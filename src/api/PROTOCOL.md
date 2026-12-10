# UnMuted WebSocket protocol

One WebSocket per browser tab: `ws://HOST/ws` (or `wss://` over HTTPS). Every message is a
JSON object with a `"type"`. The browser sends only hand landmarks, never video.

## Common

| Direction | Message | Notes |
|---|---|---|
| client → server | `{"type":"frame","lm":[63 floats] \| null}` | 21 MediaPipe landmarks, order 0..20, each `x, y, z` (normalised). `x` is mirrored (`1 - x`) like `src/prediction/live_predict.py`. `null` = no hand. At most 12/s; the server quietly drops frames faster than 20/s. |
| client → server | `{"type":"ping","t":any}` | → `{"type":"pong","t":same}` |
| server → client | `{"type":"error","message":str}` | Bad JSON, unknown type, invalid `lm`, wrong order of messages. The connection stays open. |

### `prediction` (server → client, one per accepted frame)

```json
{"type":"prediction",
 "top3":[{"label":"A","score":27.3},{"label":"S","score":26.3},{"label":"E","score":25.3}],
 "stable":"A", "state":"HOLDING", "hold":0.625, "margin":1.0, "confirmed":null,
 "target":"B", "target_rank":4, "target_margin":-3.0}
```

* `score`: probability (models with `predict_proba`) or SVM decision value (about one point per pairwise vote).
* `state`: `NO_HAND` · `UNSURE` (top-1 − top-2 below threshold: 0.15 probability / 0.5 SVM) ·
  `HOLDING` · `CONFIRMED` (exactly once, `confirmed` holds the label) · `LOCKED` (same sign still held;
  it can confirm again only after the hand disappears or another sign is held for 3 frames).
* `hold`: 0..1 progress of the hold-to-confirm streak (8 frames ≈ 0.67 s at 12 fps).
* `target_rank` (1 = best) and `target_margin` (target score − best other score; > 0 means the
  target is winning) are present when a target is set, otherwise `null`.

## Solo sessions (Practice, Learn, Talk)

| Direction | Message | Notes |
|---|---|---|
| client → server | `{"type":"solo_start","mode":"practice"\|"learn"\|"talk","target":"B"?}` | Starts (or restarts) a solo session. Reply: `{"type":"solo_start","mode":…,"target":…}` |
| client → server | `{"type":"set_target","target":"B"\|null}` | Change the target letter. Reply: `solo_start`. |

## Talk (solo mode `talk`)

After `solo_start {"mode":"talk"}` the server replies with `solo_start` and then a `talk_state`.
Every CONFIRMED sign is applied server-side (letters append; `Space`, `Confirm`, `Speak` act as commands)
and a `talk_state` follows the `prediction` that confirmed it.

| Direction | Message | Notes |
|---|---|---|
| client → server | `{"type":"talk_action","action":"backspace"\|"clear"\|"speak"\|"space"\|"confirm"}` | On-screen buttons. Reply: `talk_state`. |
| server → client | `{"type":"talk_state","word":"HEL","sentence":"HI","history":["…"],"speak_now":null\|"HI BOB","last":"letter:L"}` | `speak_now` is set once, when Speak fires; the browser speaks it with `speechSynthesis`. `history` = last 5 spoken sentences, oldest first. |

`solo_start` for Talk may carry `"restore":{"word","sentence","history"}` (the last `talk_state` the page
saw) so a reconnect or reload keeps the text; only A–Z and spaces within the length limits are accepted.

Speak commits an unfinished word first. Backspace on an empty word reopens the last sentence word.

## Learn (solo mode `learn`)

Start with `solo_start {"mode":"learn","target":"B"}` and change letters with `set_target`
(this also resets the hold streak). Every `prediction` carries `target_rank` and `target_margin`,
which the page turns into a "model confidence" bar. Each CONFIRMED sign while a target is set is followed by:

```json
{"type":"learn_result","target":"M","signed":"N","correct":false,
 "tip":"M tucks the thumb under three fingers (index, middle, ring); N tucks it under only two."}
```

`tip` is set only for the known confusions M/N, K/N, U/X, E/B. Progress (attempts, successes,
learned after 3 successes) is kept by the browser in localStorage, not on the server.

## Play: Sign Race rooms

The server (`src/api/game.py`) is authoritative for timing and scoring. Times (`starts_at`,
`started_at`, `ends_at`, `next_at`) are in the server's clock; every timed message also carries
`server_now`, so a client computes `remaining = ends_at - server_now` on arrival and counts down locally.

### Client → server

| Message | Who | Notes |
|---|---|---|
| `{"type":"create_room","name":"Ana"}` | anyone | Creates a room with a 4-letter code; the creator is host and a player. |
| `{"type":"join_room","code":"KRFU","name":"Ben","token":"…"?}` | anyone | Max 8 players, names unique (case-insensitive), 1–16 characters. Rejoining with the same name works while that player is away (≤ 30 s); `token` (from `room_joined`) also takes over a seat that is still open in another tab. A failed join leaves you where you were. |
| `{"type":"watch_room","code":"KRFU"}` | board | Read-only viewer; receives every room broadcast, sends no frames. |
| `{"type":"start_match"}` | host | From the lobby or after a match (Play again: scores reset, new letters). |
| `{"type":"leave_room"}` | player | Leaves at once (no reconnect seat). Reply `{"type":"left_room"}`. |
| `{"type":"frame","lm":[…]}` | player | As in solo mode; the reply is a `prediction` for the sender only, with `target` = current round letter. |

### Server → client

| Message | To | Notes |
|---|---|---|
| `room_joined {code, name, token, host, created}` | joiner | Keep `token` (sessionStorage) to reclaim the seat after a reload. |
| `watching {code}` | viewer | Followed by `room_state`, `leaderboard` (if rounds were played) and the current `round_start`. |
| `room_state {code, host, phase, round, rounds, max_players, players:[{name, connected, points, answered, host}]}` | room | Sent on every join/leave/host change/start/end. `phase`: `lobby`·`starting`·`round`·`break`·`ended`. |
| `match_start {rounds, starts_at, round_seconds, server_now}` | room | 3 s get-ready countdown before round 1. |
| `round_start {round, rounds, target, started_at, ends_at, server_now, answered}` | room | Same target for everyone (seeded sequence, no immediate repeats, no J or control signs). Also sent to a player who (re)joins mid-round. |
| `player_correct {name, ms, points, first, total}` | room | `points` = 100 + speed bonus (100 × (1 − t/10 s)) + 50 if first. |
| `answer {correct:false, signed, target}` | that player | A wrong confirmation: counted, never subtracted. |
| `round_end {round, rounds, target, results:[{name, correct, ms, points, first}], leaderboard, next_at, server_now, last}` | room | When every connected player is correct, or after 10 s. 3 s break follows. |
| `match_end {leaderboard, rounds}` | room | Final standings. |
| `leaderboard {leaderboard}` | viewer | Snapshot when a board connects mid-match. |

Leaderboard rows: `{rank, name, points, correct, wrong, rounds, accuracy, avg_ms, connected}`;
`accuracy` = correct / (correct + wrong) or `null`, `avg_ms` = mean reaction time of correct rounds or `null`.
Sorted by points, then correct rounds, then faster average.

Disconnects: the player is marked `connected:false` at once (they no longer block an early round end)
and, if host, the next player in join order becomes host. Rejoining by name within 30 s restores the
score; after that the player is removed. Rooms with nobody connected for 30 s are deleted.
