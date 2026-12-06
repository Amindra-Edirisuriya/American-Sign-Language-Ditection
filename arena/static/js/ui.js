// Shared page pieces: top bar (with Sign chart button), camera stage, hold ring, top-3 bars.
import { CAMERA_HELP, h, scoreFraction } from './common.js';
import { HandCamera, preloadLandmarker } from './camera.js';
import { openChart } from './chart.js';
import { soundOn, setSound, play } from './sound.js';

const PAGES = [['index.html', 'Home'], ['learn.html', 'Learn'], ['play.html', 'Play'], ['talk.html', 'Talk'],
               ['practice.html', 'Practice'], ['chart.html', 'Chart']];

export function mountTopbar(active, { chartTarget = null, sound = false } = {}) {
  const soundBtn = sound ? h('button', { class: 'btn secondary chart-btn sound-btn', 'aria-pressed': String(soundOn()),
    title: 'Sounds on/off', onclick: () => {
      setSound(!soundOn());
      soundBtn.textContent = soundOn() ? '🔊' : '🔇';
      soundBtn.setAttribute('aria-pressed', String(soundOn()));
      play('confirm');
    } }, soundOn() ? '🔊' : '🔇') : null;
  const bar = h('header', { class: 'topbar' },
    h('a', { class: 'brand', href: 'index.html' }, h('span', { class: 'logo', 'aria-hidden': 'true' }, '✋'), 'Sign Arena'),
    h('nav', {}, PAGES.map(([href, name]) =>
      h('a', { href, 'aria-current': href === active ? 'page' : null }, name))),
    h('button', { class: 'btn secondary chart-btn', title: 'Show all handshapes',
                  onclick: () => openChart(chartTarget ? chartTarget() : null) }, '📖 Sign chart'),
    soundBtn);
  document.body.prepend(bar);
  return bar;
}

export function holdRing() {
  const r = 36, c = 2 * Math.PI * r;
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 86 86');
  svg.setAttribute('class', 'ring');
  svg.innerHTML = `<circle class="track" cx="43" cy="43" r="${r}"></circle>
    <circle class="fill" cx="43" cy="43" r="${r}" stroke-dasharray="${c}" stroke-dashoffset="${c}"></circle>
    <text x="43" y="45"></text>`;
  const fill = svg.querySelector('.fill'), text = svg.querySelector('text');
  return {
    el: svg,
    update(hold, state, label) {
      fill.setAttribute('stroke-dashoffset', String(c * (1 - (hold || 0))));
      svg.classList.toggle('locked', state === 'CONFIRMED' || state === 'LOCKED');
      const short = { Space: '␣', Confirm: '✓', Speak: '🔊' };
      text.textContent = state === 'NO_HAND' || state === 'UNSURE' ? '' : (short[label] || (label || '').slice(0, 2));
    },
  };
}

export function top3View(container, info) {
  const rows = [0, 1, 2].map(() => {
    const label = h('span'), bar = h('span'), score = h('span', { class: 'score' });
    container.append(h('div', { class: 'row' }, label, h('div', { class: 'bar' }, bar), score));
    return { label, bar, score };
  });
  const view = {
    update(top3) {
      rows.forEach((r, i) => {
        const t = top3 && top3[i];
        r.label.textContent = t ? t.label : '–';
        r.bar.style.width = t ? `${100 * scoreFraction(t.score, info.kind, info.classes.length)}%` : '0';
        r.score.textContent = t ? (info.kind === 'prob' ? `${Math.round(t.score * 100)}%` : t.score.toFixed(1)) : '';
      });
    },
  };
  view.update(null);
  return view;
}

export const STATE_TEXT = {
  NO_HAND: ['No hand', ''], UNSURE: ['Unsure', 'warn'], HOLDING: ['Hold still…', ''],
  CONFIRMED: ['Confirmed!', 'good'], LOCKED: ['Confirmed', 'good'],
};

/** Builds video + skeleton canvas + start overlay inside `stage`; returns { camera, ring, badge }. */
export function setupStage(stage, { onFrame, fps = 12, autostart = false } = {}) {
  const video = h('video', { playsinline: true, muted: true, autoplay: true });
  const canvas = h('canvas');
  const badge = h('span', { class: 'badge dark badge-slot' }, 'Camera off');
  const ring = holdRing();
  const startBtn = h('button', { class: 'btn big' }, '📷 Start camera');
  const help = h('div', { class: 'help-text small', style: 'margin-top:1rem;text-align:left' });
  const overlay = h('div', { class: 'overlay' }, h('div', { class: 'box' },
    h('h2', {}, 'Turn on your camera'),
    h('p', {}, 'Your video stays on this device. Only 21 hand points (63 numbers) are sent to the game server.'),
    startBtn, help));
  stage.append(video, canvas, h('div', { class: 'badge-pos' }, badge), h('div', { class: 'ring-slot' }, ring.el), overlay);
  let tracking = false;
  const camera = new HandCamera({
    video, canvas, fps, onFrame,
    onHand: has => { if (tracking) badge.textContent = has ? '✋ Hand found' : 'Show your hand'; },
    onTracker: status => {
      if (status === 'ready') { tracking = true; badge.textContent = 'Show your hand'; return; }
      camera.stop();
      overlay.classList.remove('hidden');
      help.innerHTML = `<div class="notice bad" style="color:var(--ink)"><b>Hand tracker problem:</b> ${CAMERA_HELP[status.code] || CAMERA_HELP.mediapipe}</div>`;
      startBtn.disabled = false;
      startBtn.textContent = '📷 Try again';
    },
  });
  preloadLandmarker();                        // start the ~17 MB download right away
  async function start() {
    startBtn.disabled = true;
    startBtn.textContent = 'Starting camera…';
    help.innerHTML = '';
    try {
      await camera.start();
      overlay.classList.add('hidden');
      if (!tracking) badge.textContent = '⏳ Loading hand tracker… (first time can take a minute)';
    } catch (e) {
      const code = e.code || 'unknown';
      help.innerHTML = `<div class="notice bad" style="color:var(--ink)"><b>Camera problem:</b> ${CAMERA_HELP[code] || CAMERA_HELP.unknown}</div>`;
      startBtn.disabled = false;
      startBtn.textContent = '📷 Try again';
    }
  }
  startBtn.addEventListener('click', start);
  if (autostart) start();
  return { camera, ring, badge, start, isTracking: () => tracking };
}
