// WebSocket with automatic reconnect. onOpen runs after every (re)connect so pages can resend their
// solo_start / join message; frames are dropped while disconnected or when the socket is backed up.
export class ArenaSocket {
  constructor({ onMessage, onOpen, onStatus } = {}) {
    Object.assign(this, { onMessage, onOpen, onStatus });
    this.delay = 500;
    this.closed = false;
    this.connect();
  }

  connect() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    this.ws = ws;
    this.status('connecting');
    ws.onopen = () => { this.delay = 500; this.status('open'); if (this.onOpen) this.onOpen(); };
    ws.onmessage = ev => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch (e) { return; }
      if (this.onMessage) this.onMessage(msg);
    };
    ws.onclose = () => {
      this.status('closed');
      if (this.closed) return;
      setTimeout(() => this.connect(), this.delay);
      this.delay = Math.min(this.delay * 2, 5000);
    };
  }

  status(s) { this.state = s; if (this.onStatus) this.onStatus(s); }

  send(obj) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    if (obj.type === 'frame' && this.ws.bufferedAmount > 16384) return false;
    this.ws.send(JSON.stringify(obj));
    return true;
  }

  close() { this.closed = true; if (this.ws) this.ws.close(); }
}
