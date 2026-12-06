// Short generated tones (Web Audio, no files). Mutable from the top bar; choice kept in localStorage.
const KEY = 'arena.sound';
let ctx = null;

export function soundOn() {
  try { return localStorage.getItem(KEY) !== 'off'; } catch (e) { return true; }
}
export function setSound(on) {
  try { localStorage.setItem(KEY, on ? 'on' : 'off'); } catch (e) { /* ignore */ }
}

const PATTERNS = {
  correct: [[660, 0, .09], [880, .09, .16]],
  wrong: [[220, 0, .18]],
  tick: [[880, 0, .05]],
  start: [[523, 0, .1], [659, .1, .1], [784, .2, .18]],
  end: [[784, 0, .12], [659, .12, .12], [523, .24, .12], [1047, .36, .3]],
  confirm: [[740, 0, .06]],
};

export function play(kind) {
  if (!soundOn() || !PATTERNS[kind]) return;
  try {
    ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
    if (ctx.state === 'suspended') ctx.resume();
    const t0 = ctx.currentTime + 0.01;
    for (const [freq, at, dur] of PATTERNS[kind]) {
      const osc = ctx.createOscillator(), gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.0001, t0 + at);
      gain.gain.exponentialRampToValueAtTime(0.18, t0 + at + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + at + dur);
      osc.connect(gain).connect(ctx.destination);
      osc.start(t0 + at);
      osc.stop(t0 + at + dur + 0.02);
    }
  } catch (e) { /* audio unavailable */ }
}
