// Webcam -> MediaPipe HandLandmarker (VIDEO mode) -> own skeleton on a canvas -> landmarks callback.
// No video ever leaves the browser: only 21 x (x, y, z) numbers are passed to onFrame.
import { drawHand } from './skeleton.js';

export const MP_VERSION = '0.10.14';
const BUNDLE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/vision_bundle.mjs`;
const WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`;
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

export class CameraError extends Error {
  constructor(code, message) { super(message || code); this.code = code; }
}

let landmarkerPromise = null;
async function loadLandmarker() {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      let vision;
      try {
        vision = await import(BUNDLE);
      } catch (e) { throw new CameraError('mediapipe', String(e)); }
      const fileset = await vision.FilesetResolver.forVisionTasks(WASM);
      const make = delegate => vision.HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL, delegate },
        runningMode: 'VIDEO', numHands: 1,
        minHandDetectionConfidence: 0.6, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
      });
      try { return await make('GPU'); } catch (e) {
        try { return await make('CPU'); } catch (e2) { throw new CameraError('mediapipe', String(e2)); }
      }
    })().catch(e => { landmarkerPromise = null; throw e; });
  }
  return landmarkerPromise;
}

/** Start downloading the hand tracker (~17 MB the first time, then cached) without waiting. */
export function preloadLandmarker() { loadLandmarker().catch(() => {}); }

export class HandCamera {
  /** onFrame(lm) receives 63 floats (mirrored like src/prediction/live_predict.py) or null; at most `fps` times per second. */
  constructor({ video, canvas, onFrame, onHand, onTracker, fps = 12 }) {
    Object.assign(this, { video, canvas, onFrame, onHand, onTracker, fps });
    this.ctx = canvas.getContext('2d');
    this.running = false;
    this.lastVideoTime = -1;
    this.lastSent = 0;
    this.lastDetect = 0;
    this.hand = null;
  }

  /** Resolves as soon as the video plays; the hand tracker keeps loading in the background
   *  and onTracker('ready' | CameraError) reports when tracking can start. */
  async start() {
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new CameraError('insecure');
    }
    const landmarkerTask = loadLandmarker();
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: false, video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
      });
    } catch (e) {
      const map = { NotAllowedError: 'blocked', SecurityError: 'blocked', NotFoundError: 'nocamera',
                    OverconstrainedError: 'nocamera', NotReadableError: 'busy', AbortError: 'busy' };
      throw new CameraError(map[e.name] || 'unknown', e.message);
    }
    this.video.srcObject = this.stream;
    this.video.muted = true;
    this.video.playsInline = true;
    await this.video.play();
    this.running = true;
    landmarkerTask.then(lm => {
      this.landmarker = lm;
      if (this.onTracker) this.onTracker('ready');
      this.loop();
    }, err => { if (this.onTracker) this.onTracker(err instanceof CameraError ? err : new CameraError('mediapipe', String(err))); });
  }

  stop() {
    this.running = false;
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    this.stream = null;
  }

  loop() {
    if (!this.running || !this.landmarker) return;
    requestAnimationFrame(() => this.loop());
    const v = this.video;
    if (v.readyState < 2 || v.currentTime === this.lastVideoTime) return;
    const now = performance.now();
    if (now - this.lastDetect < 1000 / 30) return;          // tracking at most 30 fps
    this.lastDetect = now;
    this.lastVideoTime = v.currentTime;
    let result;
    try { result = this.landmarker.detectForVideo(v, now); } catch (e) { return; }
    const hand = result && result.landmarks && result.landmarks.length ? result.landmarks[0] : null;
    this.hand = hand;
    if (this.canvas.width !== v.videoWidth) { this.canvas.width = v.videoWidth; this.canvas.height = v.videoHeight; }
    drawHand(this.ctx, hand, this.canvas.width, this.canvas.height);
    if (this.onHand) this.onHand(!!hand);
    if (now - this.lastSent >= 1000 / this.fps) {
      this.lastSent = now;
      // Mirror x like src/prediction/live_predict.py (which flips the frame before MediaPipe).
      const lm = hand ? hand.flatMap(p => [1 - p.x, p.y, p.z]) : null;
      if (this.onFrame) this.onFrame(lm);
    }
  }
}
