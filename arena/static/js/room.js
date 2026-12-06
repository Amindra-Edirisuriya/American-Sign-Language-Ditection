// Shared Sign Race client state for play.html and board.html.
// The server is authoritative; this only mirrors its messages and converts server times
// (ends_at, next_at, starts_at + server_now) to local performance.now() deadlines.
import { h } from './common.js';

export class RoomClient {
  constructor(onChange) {
    this.onChange = onChange;
    this.reset();
  }

  reset() {
    this.code = null; this.host = null; this.phase = null; this.round = 0; this.rounds = 10;
    this.target = null; this.deadline = null; this.duration = 10; this.players = [];
    this.results = null; this.leaderboard = null; this.last = false; this.maxPlayers = 8;
  }

  local(serverTime, serverNow) { return performance.now() + (serverTime - serverNow) * 1000; }

  /** Seconds left until the current deadline (round end, next round, or match start). */
  remaining() { return this.deadline === null ? 0 : Math.max(0, (this.deadline - performance.now()) / 1000); }

  player(name) { return this.players.find(p => p.name === name); }

  handle(msg) {
    switch (msg.type) {
      case 'room_state':
        this.code = msg.code; this.host = msg.host; this.rounds = msg.rounds; this.maxPlayers = msg.max_players;
        this.players = msg.players.map(p => ({ ...p }));
        if (msg.phase !== this.phase && (msg.phase === 'lobby' || msg.phase === 'ended')) this.deadline = null;
        this.phase = msg.phase; this.round = msg.round;
        break;
      case 'match_start':
        this.phase = 'starting'; this.rounds = msg.rounds; this.results = null; this.leaderboard = null;
        this.duration = msg.round_seconds; this.deadline = this.local(msg.starts_at, msg.server_now);
        this.players.forEach(p => { p.points = 0; p.answered = false; });
        break;
      case 'round_start':
        this.phase = 'round'; this.round = msg.round; this.rounds = msg.rounds; this.target = msg.target;
        this.duration = msg.ends_at - msg.started_at; this.deadline = this.local(msg.ends_at, msg.server_now);
        this.players.forEach(p => { p.answered = msg.answered.includes(p.name); });
        break;
      case 'player_correct': {
        const p = this.player(msg.name);
        if (p) { p.points = msg.total; p.answered = true; }
        break;
      }
      case 'round_end':
        this.phase = 'break'; this.results = msg.results; this.leaderboard = msg.leaderboard; this.last = msg.last;
        this.target = msg.target; this.deadline = this.local(msg.next_at, msg.server_now); this.duration = msg.next_at - msg.server_now;
        for (const r of msg.leaderboard) { const p = this.player(r.name); if (p) p.points = r.points; }
        break;
      case 'match_end':
        this.phase = 'ended'; this.leaderboard = msg.leaderboard; this.deadline = null; this.target = null;
        break;
      case 'leaderboard':
        this.leaderboard = msg.leaderboard;
        break;
      default:
        return;
    }
    if (this.onChange) this.onChange(msg, this);
  }
}

/** Live scoreboard rows sorted by points; marks who has answered this round. */
export function renderScoreboard(el, room, { me = null, showAnswered = true } = {}) {
  const rows = [...room.players].sort((a, b) => b.points - a.points || a.name.localeCompare(b.name));
  el.replaceChildren(...rows.map((p, i) => h('li', {
      class: 'score-row' + (p.name === me ? ' me' : '') + (p.connected ? '' : ' away') +
             (showAnswered && room.phase === 'round' && p.answered ? ' answered' : '') },
    h('span', { class: 'rank' }, String(i + 1)),
    h('span', { class: 'who', title: p.name }, h('span', { class: 'name' }, p.name), p.host ? h('span', { class: 'tag-host', title: 'Host' }, '★') : null,
      p.connected ? null : h('span', { class: 'tag-away' }, 'away')),
    h('span', { class: 'tick', 'aria-label': p.answered ? 'answered' : '' },
      showAnswered && room.phase === 'round' && p.answered ? '✓' : ''),
    h('span', { class: 'pts' }, String(p.points)))));
}

const fmtMs = ms => (ms === null || ms === undefined ? '–' : `${(ms / 1000).toFixed(1)} s`);
const fmtAcc = a => (a === null || a === undefined ? '–' : `${Math.round(a * 100)}%`);

export function leaderboardTable(rows, { me = null } = {}) {
  const medal = r => (r.points <= 0 ? String(r.rank) : r.rank === 1 ? '🥇' : r.rank === 2 ? '🥈' : r.rank === 3 ? '🥉' : String(r.rank));
  return h('table', { class: 'leaderboard' },
    h('thead', {}, h('tr', {}, ['#', 'Player', 'Points', 'Correct', 'Accuracy', 'Avg time'].map(t => h('th', {}, t)))),
    h('tbody', {}, rows.map(r => h('tr', { class: r.name === me ? 'me' : '' },
      h('td', { class: 'medal' }, medal(r)), h('td', {}, r.name), h('td', { class: 'num' }, String(r.points)),
      h('td', { class: 'num' }, `${r.correct}/${r.rounds}`), h('td', { class: 'num' }, fmtAcc(r.accuracy)),
      h('td', { class: 'num' }, fmtMs(r.avg_ms))))));
}

export function resultsList(results, { me = null } = {}) {
  return h('ol', { class: 'round-results' }, results.map(r => h('li', { class: (r.correct ? 'ok' : 'miss') + (r.name === me ? ' me' : '') },
    h('span', { class: 'who' }, r.name, r.first ? ' ⚡' : ''),
    h('span', { class: 'num' }, r.correct ? fmtMs(r.ms) : 'missed'),
    h('span', { class: 'num pts' }, r.correct ? `+${r.points}` : '0'))));
}

export { fmtMs };
