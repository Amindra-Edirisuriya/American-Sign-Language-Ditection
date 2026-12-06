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
