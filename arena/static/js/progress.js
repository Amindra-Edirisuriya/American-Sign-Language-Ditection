// Learn progress per letter in localStorage: { A: {attempts, successes, learned}, ... }.
// Every storage call is wrapped in try/catch (private mode, blocked storage, corrupt JSON).
const KEY = 'arena.learn.progress.v1';
const EMPTY = () => ({ attempts: 0, successes: 0, learned: false });

export function loadProgress() {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) || '{}');
    return v && typeof v === 'object' && !Array.isArray(v) ? v : {};
  } catch (e) { return {}; }
}

export function saveProgress(p) {
  try { localStorage.setItem(KEY, JSON.stringify(p)); return true; } catch (e) { return false; }
}

export function resetProgress() {
  try { localStorage.removeItem(KEY); } catch (e) { /* ignore */ }
  return {};
}

export function entry(p, letter) {
  const e = p[letter];
  return e && typeof e.attempts === 'number' ? e : EMPTY();
}

/** Count one hold-to-confirm attempt at `letter`; learned after `need` successes. */
export function record(p, letter, correct, need = 3) {
  const e = { ...entry(p, letter) };
  e.attempts += 1;
  if (correct) e.successes += 1;
  if (e.successes >= need) e.learned = true;
  p[letter] = e;
  return e;
}

// Lower = weaker: unlearned first, then smoothed success rate, fewer successes, alphabet order.
function key(p, letters, l) {
  const e = entry(p, l);
  return [e.learned ? 1 : 0, (e.successes + 1) / (e.attempts + 2), e.successes, letters.indexOf(l)];
}
function cmp(a, b) { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] - b[i]; return 0; }

/** Letters ordered weakest first (J excluded: motion letter). */
export function rankWeakest(p, letters, exclude = ['J']) {
  return letters.filter(l => !exclude.includes(l)).sort((a, b) => cmp(key(p, letters, a), key(p, letters, b)));
}

/** Up to n tried-but-not-learned letters, weakest first, for the "needs practice" list. */
export function weakestTried(p, letters, n = 3) {
  return rankWeakest(p, letters).filter(l => entry(p, l).attempts > 0 && !entry(p, l).learned).slice(0, n);
}

/** Next letter to practise: the weakest one that is not the current target. */
export function nextWeakest(p, letters, current) {
  const order = rankWeakest(p, letters);
  return order.find(l => l !== current) || order[0];
}
