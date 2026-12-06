# Sign Arena WebSocket protocol

One WebSocket per browser tab: `ws://HOST/ws` (or `wss://` over HTTPS). Every message is a
JSON object with a `"type"`. The browser sends only hand landmarks, never video.

## Common

| Direction | Message | Notes |
|---|---|---|
| client → server | `{"type":"frame","lm":[63 floats] \| null}` | 21 MediaPipe landmarks, order 0..20, each `x, y, z` (normalised). `x` is mirrored (`1 - x`) like `live_predict.py`. `null` = no hand. At most 12/s; the server quietly drops frames faster than 20/s. |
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
