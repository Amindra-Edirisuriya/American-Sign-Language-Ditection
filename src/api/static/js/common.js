// Shared helpers: server info, tiny DOM builder, camera help text.
let infoPromise = null;
export function getInfo() {
  if (!infoPromise) {
    infoPromise = fetch('/api/info').then(r => {
      if (!r.ok) throw new Error('server info unavailable');
      return r.json();
    }).catch(err => { infoPromise = null; throw err; });
  }
  return infoPromise;
}

export function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined) node.append(c);
  return node;
}

/** el.replaceChildren without inserting "null"/"false" for skipped children. */
export function fill(el, ...children) {
  el.replaceChildren(...children.flat().filter(c => c !== null && c !== undefined && c !== false));
  return el;
}

/** Show a predicted label; control signs (Space, Speak, Confirm) get the smaller 'long' style. */
export function setLabel(el, text) {
  el.textContent = text || '';
  el.classList.toggle('long', (text || '').length > 2);
}

export const $ = (sel, root = document) => root.querySelector(sel);

export function refUrl(label) { return `/refs/${encodeURIComponent(label)}.png`; }

// Bar width 0..1 for a score: probabilities as-is; SVM decision values ~ votes 0..(n-1).
export function scoreFraction(score, kind, nClasses) {
  const f = kind === 'prob' ? score : score / Math.max(1, nClasses - 1);
  return Math.max(0, Math.min(1, f));
}

export const CAMERA_HELP = {
  insecure: `Browsers only allow the camera on <b>localhost</b> or an <b>https://</b> address.
    Open this page as <code>http://localhost:8000</code> on the computer running the server,
    or use the HTTPS link from the host (cloudflared tunnel or <code>python -m src.api --https</code>).`,
  blocked: `Camera permission was refused. Click the camera / lock icon in the address bar,
    choose <b>Allow</b> for the camera, then reload. On a phone: Settings → your browser → Camera → Allow.`,
  nocamera: `No camera was found. Plug one in or check that it is enabled in Windows Settings → Privacy → Camera.`,
  busy: `The camera is being used by another app (Teams, Zoom, another tab, live_predict). Close it and reload.`,
  mediapipe: `The hand tracker could not load. It downloads from cdn.jsdelivr.net and storage.googleapis.com,
    so check your internet connection or firewall, then reload.`,
  unknown: `The camera could not start. Reload the page and try again.`,
};
