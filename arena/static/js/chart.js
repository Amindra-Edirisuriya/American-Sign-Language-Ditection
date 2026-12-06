// Sign chart: every handshape the model knows, drawn from real training frames.
// Used as a full page (chart.html), a home-page card, and a pop-up on every page (top-bar button).
import { getInfo, h, refUrl } from './common.js';

const FALLBACK = { letters: 'ABCDEFGHIJKLMNOPQRSTUVWXY'.split(''), control_signs: ['Space', 'Speak', 'Confirm'],
                   motion_letters: ['J'] };
const CONTROL_TEXT = { Space: 'Talk: add a space', Confirm: 'Talk: add word to sentence', Speak: 'Talk: speak the sentence' };

function tile(label, info, highlight) {
  const motion = info.motion_letters.includes(label);
  return h('div', { class: 'sign-tile' + (label === highlight ? ' highlight' : ''), 'data-label': label },
    h('img', { src: refUrl(label), alt: `Hand skeleton for ${label}`, loading: 'lazy', width: 180, height: 180 }),
    h('div', { class: 'name' }, label),
    motion ? h('div', { class: 'note' }, 'motion letter, unreliable') : null,
    CONTROL_TEXT[label] ? h('div', { class: 'what' }, CONTROL_TEXT[label]) : null);
}

export async function renderChart(container, { compact = false, highlight = null, controls = true } = {}) {
  let info;
  try { info = await getInfo(); } catch (e) { info = FALLBACK; }
  container.replaceChildren(
    h('div', { class: 'chart-grid' + (compact ? ' compact' : '') }, info.letters.map(l => tile(l, info, highlight))),
    controls ? h('h3', { class: 'chart-section-title' }, 'Control signs') : null,
    controls ? h('div', { class: 'chart-grid' + (compact ? ' compact' : '') },
                 info.control_signs.map(l => tile(l, info, highlight))) : null,
    h('p', { class: 'muted small', style: 'margin-top:1rem' },
      'Each picture is the skeleton of a real training frame closest to the typical hand for that sign, ' +
      'seen like your right hand in the mirrored camera. The dataset has no Z. Left hands work too.'));
}

let dialog = null;
export function openChart(highlight = null) {
  if (!dialog) {
    const body = h('div', { class: 'content' });
    dialog = h('dialog', { class: 'chart-dialog', 'aria-label': 'Sign chart' },
      h('div', { class: 'head' },
        h('h2', { style: 'margin:0' }, 'Sign chart'),
        h('span', { class: 'muted small' }, 'All letters the model knows'),
        h('button', { class: 'btn secondary', style: 'margin-left:auto', onclick: () => dialog.close() }, 'Close')),
      body);
    dialog.addEventListener('click', ev => { if (ev.target === dialog) dialog.close(); });
    document.body.append(dialog);
    dialog._body = body;
  }
  renderChart(dialog._body, { compact: true, highlight });
  dialog.showModal();
  if (highlight) {
    const t = dialog.querySelector(`[data-label="${CSS.escape(highlight)}"]`);
    if (t) t.scrollIntoView({ block: 'center' });
  }
}
