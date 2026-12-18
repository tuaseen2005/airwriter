// AIR WRITER for the browser: write text in the air with one hand.
// The same gestures, timings and letter network as the desktop app (air_writer.py + hud.py).
//
//   Index finger up (only) ....... pen down: write with your fingertip
//   Fold the index finger ......... pen up
//   Open palm, hold ~1 s .......... space (once after each letter)
//   Thumb out of a fist, hold ~1 s  delete
//   Little finger up, hold ~1 s ... CAPITALS on/off (when small letters are switched on)
// Lift the pen and wait ~1 second: the letter is read and added to the text.
// Without a camera, write with a finger on the screen or with the mouse.

const MP_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3";

const COMMIT_DELAY = 1.0;     // seconds of pen-up before the letter is read
const HOLD_TIME = 0.8;        // hold space / delete gestures this long
const LIFT_TIME = 0.15;       // the finger must be folded this long before the pen lifts
const AFTER_PEN_GAP = 0.6;    // space / delete don't count until this long after the pen lifted
const REPEAT_GAP = 1.0;       // ... or this soon after the last space / delete
const TOP_LINE = 0.34, MID_LINE = 0.545, BASE_LINE = 0.75;   // writing lines, fractions of the screen height

const COL = { cyan: "#40e8ff", dim: "#1e7d96", faint: "#0c3746", green: "#50ff82", amber: "#ffb928",
  red: "#ff505a", white: "#ffffff", grey: "#a0aaaf" };
const GLITCH = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789#$%&@*+=?";
const HAND_LINKS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const FONT = '"JetBrains Mono", Consolas, "Cascadia Mono", Menlo, monospace';

const $ = (id) => document.getElementById(id);
const clock = () => performance.now() / 1000;
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const pad = (n, w) => String(Math.max(0, Math.round(n))).padStart(w, "0");

const store = {
  get(key, fallback) { try { const v = localStorage.getItem("airwriter." + key); return v === null ? fallback : JSON.parse(v); } catch { return fallback; } },
  set(key, v) { try { localStorage.setItem("airwriter." + key, JSON.stringify(v)); } catch { /* private mode: not kept */ } },
};

// ------------------------------------------------------------------ gestures (as in air_writer.py)
function dist3(a, b) {   // in 3D a finger pointing at the camera still measures as straight
  let d = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
  if (a.length > 2 && b.length > 2) d += (a[2] - b[2]) ** 2;
  return Math.sqrt(d);
}
function fingersUp(p, indexRatio = 1.12) {
  const ratios = [indexRatio, 1.12, 1.12, 1.12];
  return [[8, 6], [12, 10], [16, 14], [20, 18]].map(([t, q], i) => dist3(p[0], p[t]) > dist3(p[0], p[q]) * ratios[i]);
}
export function oneHandGesture(p, penDown) {
  const [index, middle, ring, pinky] = fingersUp(p, penDown ? 1.04 : 1.12);   // easier to stay down
  if (index && middle && ring && pinky) return "space";
  if (index && !middle) return "pen";
  if (pinky && !(index || middle || ring)) return "caps";
  const palm = Math.max(dist3(p[0], p[9]), 1e-6);
  if (!(index || middle || ring || pinky) && dist3(p[4], p[5]) / palm > 0.75 && dist3(p[0], p[4]) > dist3(p[0], p[3]))
    return "delete";                                     // thumb sticking out of a fist
  return "rest";
}

// ------------------------------------------------------------------ letter reading (in a worker)
class Reader {
  constructor() { this.jobs = new Map(); this.next = 1; this.worker = null; this.local = null; }

  async init(onProgress) {
    let w = null;
    try {
      await new Promise((resolve, reject) => {
        w = new Worker(new URL("./reader-worker.js", import.meta.url), { type: "module" });
        const timer = setTimeout(() => reject(new Error("worker did not start")), 45000);
        w.onmessage = (e) => {
          const m = e.data;
          if (m.progress) onProgress(...m.progress);
          else if (m.ready) { clearTimeout(timer); this.worker = w; resolve(); }
          else if (m.failed) { clearTimeout(timer); reject(new Error(m.failed)); }
          else this.finish(m);
        };
        w.onerror = (e) => { clearTimeout(timer); if (this.worker) this.toLocal(e); else reject(new Error(e.message || "worker error")); };
      });
    } catch (err) {
      console.warn("letters are read on the main thread:", err);
      if (w) w.terminate();
      await this.loadLocal(onProgress);
    }
  }

  async loadLocal(onProgress) {
    const L = await import("./letters.js");
    await L.loadNet("letters.bin", onProgress);
    this.local = L;
  }

  async toLocal(err) {                    // the worker broke after starting: finish on this thread
    console.warn("letter worker failed:", err);
    this.worker = null;
    for (const [, j] of this.jobs) { clearTimeout(j.timer); j.reject(new Error("worker failed")); }
    this.jobs.clear();
    try { await this.loadLocal(() => {}); } catch (e) { console.error(e); }
  }

  read(strokes, caps, capitalsOnly) {
    if (this.local) return Promise.resolve(this.local.readLetter(strokes, caps, { capitalsOnly }));
    if (!this.worker) return Promise.reject(new Error("letter network not loaded"));
    return new Promise((resolve, reject) => {
      const id = this.next++;
      const timer = setTimeout(() => { this.jobs.delete(id); reject(new Error("reading took too long")); }, 10000);
      this.jobs.set(id, { resolve, reject, timer });
      this.worker.postMessage({ id, strokes, caps, capitalsOnly });
    });
  }

  finish({ id, guesses, error }) {
    const j = this.jobs.get(id);
    if (!j) return;
    clearTimeout(j.timer);
    this.jobs.delete(id);
    if (error) j.reject(new Error(error)); else j.resolve(guesses);
  }
}

// ------------------------------------------------------------------ the writer (as in air_writer.py)
class Writer {
  constructor(view, reader) {
    this.view = view;           // geometry: lineY(frac), visibleH()
    this.reader = reader;
    this.text = String(store.get("text", "") || "");
    this.strokes = [];          // finished strokes of the letter being written
    this.cur = []; this.curT = [];   // stroke being drawn right now (+ time of each point)
    this.pen = false; this.penVotes = 0; this.penUpAt = 0; this.penDownAt = 0;
    this.smooth = null; this.lastPt = null; this.releaseAt = null; this.releaseLen = 0;
    this.lastGuesses = [];
    this.ctrlGesture = "rest"; this.ctrlSince = 0; this.ctrlFired = false;
    this.ctrlCand = "rest"; this.ctrlCandSince = 0; this.lastFire = 0;
    this.spaceArmed = !!this.text && !/\s$/.test(this.text);
    this.capitalsOnly = store.get("capitalsOnly", true);
    this.caps = this.capitalsOnly ? true : store.get("caps", false);
    this.flash = null;
    this.gesture = "rest";
    this.lastLetter = null;     // the letter just read (so a late i/j dot can still be added)
    this.reading = 0;           // letters being read right now
    this.chain = Promise.resolve();   // text changes happen in order, after earlier letters are read
  }

  queue(op) { this.chain = this.chain.then(op).catch((e) => console.error(e)); return this.chain; }
  changed() { store.set("text", this.text); }
  say(msg, color = COL.white) { this.flash = { msg, color, t: clock() }; }

  // ---- pen
  updatePen(wantDown, pt, now) {
    // 2 frames to put the pen down; the finger must stay folded for LIFT_TIME to lift it
    if (wantDown && !this.pen) {
      this.penVotes += 1;
      if (this.penVotes >= 2) { this.pen = true; this.penVotes = 0; this.penDownAt = now; this.releaseAt = null; }
    } else if (!wantDown && this.pen) {
      if (this.releaseAt === null) { this.releaseAt = now; this.releaseLen = this.cur.length; }
      else if (now - this.releaseAt >= LIFT_TIME) {
        // drop what was drawn while the finger was folding
        const keep = this.curT.slice(0, this.releaseLen).filter((t) => t < this.releaseAt).length;
        this.cur.length = Math.min(this.cur.length, Math.max(keep, 1));
        this.curT.length = Math.min(this.curT.length, Math.max(keep, 1));
        this.pen = false; this.releaseAt = null;
        this.endStroke(now);
      }
    } else {
      this.penVotes = 0; this.releaseAt = null;
    }

    if (this.pen && pt) {
      this.lastPt = pt;
      if (this.smooth === null || !this.cur.length) this.smooth = pt;
      const a = 0.5;
      this.smooth = [this.smooth[0] * (1 - a) + pt[0] * a, this.smooth[1] * (1 - a) + pt[1] * a];
      if (!this.cur.length || dist(this.cur[this.cur.length - 1], this.smooth) > 1.5) {
        this.cur.push(this.smooth); this.curT.push(now);
      }
    }
    if (!this.pen && this.strokes.length && now - this.penUpAt > COMMIT_DELAY) this.commit();
  }

  // ---- finger on the screen / mouse: contact IS the pen, so no 2-frame vote, no lift delay and no
  // smoothing (the input is already clean). Every move event is fed in, so frame rate doesn't matter.
  touchDown(pt, t) {
    if (this.pen && this.cur.length) this.endStroke(t);              // a camera stroke was in progress
    this.pen = true; this.penVotes = 0; this.releaseAt = null; this.penDownAt = t;
    this.cur = [pt]; this.curT = [t]; this.smooth = pt; this.lastPt = pt;
  }

  touchMove(pt, t) {
    if (!this.pen) return;
    this.lastPt = pt;
    if (!this.cur.length || dist(this.cur[this.cur.length - 1], pt) > 1.5) { this.cur.push(pt); this.curT.push(t); }
  }

  touchUp(pt, t) {
    if (!this.pen) return;
    if (pt) this.touchMove(pt, t);
    this.pen = false; this.releaseAt = null;
    this.endStroke(t);
  }

  endStroke(now) {
    if (!this.cur.length && this.lastPt) this.cur = [this.lastPt];     // a quick tap: keep it as a dot (i, j)
    if (this.cur.length) this.strokes.push(this.cur);
    this.cur = []; this.curT = [];
    this.smooth = null; this.lastPt = null;
    this.penUpAt = now;
  }

  // ---- letters
  commit() {
    const strokes = this.strokes.filter((s) => s.length);
    this.strokes = [];
    if (!strokes.length) return;
    const pts = strokes.flat();
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const bbox = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
    const w = bbox[2] - bbox[0], h = bbox[3] - bbox[1];
    if (Math.max(w, h) < 0.06 * this.view.visibleH()) {     // too small: a late i/j dot, or an accidental touch
      if (!this.addLateDot(strokes, pts)) this.say("(a tiny mark was ignored - write letters bigger)", COL.grey);
      return;
    }
    if (w > 2.2 * h || (strokes.length >= 3 && w > 1.6 * h)) {
      this.say("That looked like MORE THAN ONE letter - write one letter, then fold your finger and wait", COL.amber);
      return;
    }
    const caps = this.caps, capitalsOnly = this.capitalsOnly;
    this.reading += 1;
    const job = this.reader.read(strokes, caps, capitalsOnly);
    this.queue(async () => {
      let guesses;
      try { guesses = await job; } catch (e) { this.say("Could not read that letter - " + e.message, COL.red); return; }
      finally { this.reading -= 1; }
      this.lastGuesses = guesses;
      this.lastLetter = { strokes, bbox, caps, char: guesses[0][0] };
      this.text += guesses[0][0];
      this.spaceArmed = true;
      this.changed();
    });
  }

  addLateDot(dotStrokes, pts) {
    // a small mark just above the letter written last is its dot (i, j): add it and read the letter again
    const last = this.lastLetter;
    if (!last || this.capitalsOnly) return false;          // no i / j in capitals
    const [x0, y0, x1, y1] = last.bbox, lw = x1 - x0, lh = y1 - y0;
    const margin = 0.6 * Math.max(lw, 0.3 * lh);
    const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length, cy = pts.reduce((a, p) => a + p[1], 0) / pts.length;
    if (!(x0 - margin <= cx && cx <= x1 + margin && cy < y0 + 0.3 * lh)) return false;
    const strokes = last.strokes.concat(dotStrokes);
    this.reading += 1;
    const job = this.reader.read(strokes, last.caps, false);
    this.queue(async () => {
      let guesses;
      try { guesses = await job; } catch { return; } finally { this.reading -= 1; }
      const now = guesses[0][0];
      if (!"ij".includes(now.toLowerCase())) { this.say("(a tiny mark was ignored - write letters bigger)", COL.grey); return; }
      if (this.lastLetter === last && this.text.endsWith(last.char)) {
        this.text = this.text.slice(0, -1) + now;
        this.lastGuesses = guesses;
        this.lastLetter = null;
        this.say(`dot added: '${last.char}' -> '${now}'`, COL.green);
        this.changed();
      }
    });
    return true;
  }

  space() {
    this.lastLetter = null;
    if (this.strokes.length || this.cur.length) { this.endStroke(clock()); this.commit(); }
    this.spaceArmed = false;
    this.queue(() => { this.text += " "; this.lastGuesses = []; this.spaceArmed = false; this.changed(); });
  }

  newLine() {
    this.queue(() => { this.text += "\n"; this.lastGuesses = []; this.spaceArmed = false; this.changed(); });
  }

  delete() {
    this.lastLetter = null;
    if (this.strokes.length || this.cur.length) {
      this.strokes = []; this.cur = []; this.curT = [];
      this.say("Unfinished letter removed", COL.red);
      this.lastGuesses = [];
      return;
    }
    this.queue(() => {
      if (this.text) this.text = this.text.slice(0, -1);
      this.lastGuesses = [];
      this.spaceArmed = !!this.text && !/\s$/.test(this.text);
      this.changed();
    });
  }

  clear() {
    this.resetLetter();
    this.lastLetter = null;
    this.queue(() => { this.text = ""; this.lastGuesses = []; this.spaceArmed = false; this.changed(); });
  }

  pick(n) {   // replace the last letter with guess n (0-based)
    this.queue(() => {
      const g = this.lastGuesses;
      if (g.length > n && this.text) {
        this.text = this.text.slice(0, -1) + g[n][0];
        [g[0], g[n]] = [g[n], g[0]];
        this.lastGuesses = [...g];
        this.lastLetter = null;
        this.changed();
      }
    });
  }

  resetLetter() {
    this.strokes = []; this.cur = []; this.curT = [];
    this.pen = false; this.penVotes = 0; this.smooth = null; this.lastPt = null; this.releaseAt = null;
  }

  // ---- space / delete / caps gestures
  holdStart() {   // nothing counts while the pen is down, just after it lifts, or right after the last one
    return Math.max(this.ctrlSince, this.penUpAt + AFTER_PEN_GAP, this.lastFire + REPEAT_GAP);
  }

  control(gesture, now) {   // space / delete fire once after being held still for HOLD_TIME
    if (gesture !== this.ctrlGesture) {
      if (gesture !== this.ctrlCand) { this.ctrlCand = gesture; this.ctrlCandSince = now; }   // ignore flickers
      if (now - this.ctrlCandSince < 0.15) return;
      this.ctrlGesture = gesture; this.ctrlSince = now; this.ctrlFired = false;
    }
    this.ctrlCand = gesture;
    if (this.pen || this.ctrlFired || !["space", "delete", "caps"].includes(gesture)) return;
    if (gesture === "space" && !this.spaceArmed) return;          // one space per gap between words
    if (gesture === "caps" && this.capitalsOnly) return;
    if (now - this.holdStart() > HOLD_TIME) {
      ({ space: () => this.space(), delete: () => this.delete(), caps: () => this.toggleCaps() })[gesture]();
      this.ctrlFired = true; this.lastFire = now;
    }
  }

  holdShowing(now) {
    const g = this.ctrlGesture;
    return ["space", "delete", "caps"].includes(g) && !this.ctrlFired && !this.pen && now > this.holdStart()
      && (g === "delete" || (g === "space" && this.spaceArmed) || (g === "caps" && !this.capitalsOnly));
  }

  toggleCaps() {
    if (this.capitalsOnly) { this.say("Capital letters only - switch on small letters in the menu"); return; }
    this.caps = !this.caps;
    store.set("caps", this.caps);
    this.say(this.caps ? "CAPITALS on" : "small letters", COL.cyan);
  }
}

// ------------------------------------------------------------------ camera
class Camera {
  constructor(video, onState) {
    this.video = video; this.onState = onState;
    this.state = "off"; this.stream = null; this.starting = false; this.everLive = false;
    this.lastFrameAt = 0; this.retryTimer = null;
  }

  set(state) { if (state !== this.state) { this.state = state; this.onState(state); } }

  async start() {
    if (this.starting) return;
    clearTimeout(this.retryTimer);
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      this.set("insecure");
      return;
    }
    this.starting = true;
    this.set("connecting");
    this.stop(false);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
      });
      this.stream = stream;
      this.video.srcObject = stream;
      await this.video.play();
      const track = stream.getVideoTracks()[0];
      if (track) track.addEventListener("ended", () => this.lost());
      this.lastFrameAt = clock();
      this.everLive = true;
      this.set("live");
    } catch (e) {
      const n = e && e.name;
      this.stop(false);
      this.set(n === "NotAllowedError" || n === "SecurityError" ? "denied"
        : n === "NotReadableError" || n === "AbortError" || n === "TrackStartError" ? "busy" : "missing");
      if (this.state !== "denied") this.retry();
    } finally {
      this.starting = false;
    }
  }

  retry() {
    clearTimeout(this.retryTimer);
    this.retryTimer = setTimeout(() => { if (["missing", "busy", "lost"].includes(this.state)) this.start(); }, 2500);
  }

  lost() {
    if (this.state !== "live") return;
    this.stop(false);
    this.set("lost");
    this.retry();
  }

  stop(setOff = true) {
    if (this.stream) for (const t of this.stream.getTracks()) t.stop();
    this.stream = null;
    this.video.srcObject = null;
    if (setOff) { clearTimeout(this.retryTimer); this.set("off"); }
  }
}

// ------------------------------------------------------------------ the app
const canvas = $("view");
const ctx = canvas.getContext("2d");
const video = $("video");
const maskLayer = document.createElement("canvas");
const addLayer = document.createElement("canvas");

const view = {
  W: 0, H: 0, dpr: 1, k: 1, vw: 0, vh: 0, s: 1, ox: 0, oy: 0,
  // video coordinates (what the writer works in) <-> screen
  toScreen(p) { return [this.ox + p[0] * this.s, this.oy + p[1] * this.s]; },
  toVideo(x, y) { return [(x - this.ox) / this.s, (y - this.oy) / this.s]; },
  lineY(frac) { return (frac * this.H - this.oy) / this.s; },
  visibleH() { return this.H / this.s; },
};

const reader = new Reader();
const writer = new Writer(view, reader);
const cam = new Camera(video, onCameraState);
let tracker = null;
let mode = "boot";            // boot -> camera | touch
let mirror = store.get("mirror", true);
let showHelp = true;
let lastVideoTime = -1, lastTs = 0, lastHand = null, lastCursor = null;
let fps = 0, fpsShown = 0, fpsAt = 0, frames = 0, framesAt = 0;
let errors = 0;
const pointer = { down: false, pos: null, id: null, queue: [] };   // queue: [kind, point, time] since the last frame

// ---- layout
function layout() {
  const W = window.innerWidth, H = window.innerHeight;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (W === view.W && H === view.H && dpr === view.dpr) return;
  const short = H < 520;                // a phone on its side: keep the writing zone clear
  Object.assign(view, { W, H, dpr, k: clamp(Math.min(W / 1280, H / 720), short ? 0.5 : 0.62, 1.4) });
  document.documentElement.classList.toggle("short", short);
  canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  canvas.style.width = W + "px"; canvas.style.height = H + "px";
  document.documentElement.style.setProperty("--k", view.k.toFixed(3));
  document.documentElement.style.setProperty("--base", (BASE_LINE * H).toFixed(0) + "px");
  document.documentElement.classList.toggle("narrow", W < 720);
  fitVideo();
  buildStatic();
  hud.measure();
}

function fitVideo() {
  const live = cam.state === "live" && video.videoWidth > 0;
  const vw = live ? video.videoWidth : view.W, vh = live ? video.videoHeight : view.H;
  const s = Math.max(view.W / vw, view.H / vh);
  Object.assign(view, { vw, vh, s, ox: (view.W - vw * s) / 2, oy: (view.H - vh * s) / 2 });
}

function brackets(c, x0, y0, x1, y1, color, len, thick) {
  c.strokeStyle = color; c.lineWidth = thick; c.lineCap = "butt";
  c.beginPath();
  for (const [x, y, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) {
    c.moveTo(x + dx * len, y); c.lineTo(x, y); c.lineTo(x, y + dy * len);
  }
  c.stroke();
}

function buildStatic() {
  const { W, H, dpr, k } = view;
  // darkening: vignette and scan lines (multiplied over the camera picture)
  maskLayer.width = W; maskLayer.height = H;
  const m = maskLayer.getContext("2d");
  const img = m.createImageData(W, H), d = img.data;
  for (let y = 0; y < H; y++) {
    const ry = (y - H / 2) / (H / 2), scan = y % 3 === 0 ? 0.78 : 1;
    for (let x = 0; x < W; x++) {
      const rx = (x - W / 2) / (W / 2);
      const v = 0.52 * clamp(1.15 - 0.45 * (rx * rx + ry * ry), 0.35, 1) * scan * 255;
      const i = (y * W + x) * 4;
      d[i] = d[i + 1] = d[i + 2] = v; d[i + 3] = 255;
    }
  }
  m.putImageData(img, 0, 0);

  // tint, grid, writing zone, corners (added on top)
  addLayer.width = Math.round(W * dpr); addLayer.height = Math.round(H * dpr);
  const c = addLayer.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.fillStyle = "rgb(0,7,14)"; c.fillRect(0, 0, W, H);
  const g = Math.max(40, 64 * k);
  c.strokeStyle = "rgb(6,26,34)"; c.lineWidth = 1; c.beginPath();
  for (let x = 0; x < W; x += g) { c.moveTo(x + 0.5, 0); c.lineTo(x + 0.5, H); }
  for (let y = 0; y < H; y += g) { c.moveTo(0, y + 0.5); c.lineTo(W, y + 0.5); }
  c.stroke();
  c.strokeStyle = "rgb(14,64,80)"; c.beginPath();
  for (let x = 0; x < W; x += g) for (let y = 0; y < H; y += g) {
    c.moveTo(x - 3, y + 0.5); c.lineTo(x + 4, y + 0.5); c.moveTo(x + 0.5, y - 3); c.lineTo(x + 0.5, y + 4);
  }
  c.stroke();
  const top = TOP_LINE * H, base = BASE_LINE * H, zx0 = 0.04 * W, zx1 = 0.96 * W;
  c.font = `${Math.round(13 * k)}px ${FONT}`;
  for (const [y, label] of [[top, "CAP HEIGHT"], [base, "BASELINE"]]) {
    c.strokeStyle = "rgb(22,90,110)"; c.setLineDash([7 * k, 7 * k]);
    c.beginPath(); c.moveTo(zx0, y); c.lineTo(zx1, y); c.stroke();
    c.setLineDash([]);
    c.fillStyle = COL.dim; c.textAlign = "right"; c.fillText(label, zx1 - 34 * k, y - 6 * k);
  }
  if (!writer.capitalsOnly) {
    const mid = MID_LINE * H;
    c.strokeStyle = "rgb(14,56,70)"; c.setLineDash([5 * k, 17 * k]);
    c.beginPath(); c.moveTo(zx0, mid); c.lineTo(zx1, mid); c.stroke(); c.setLineDash([]);
  }
  brackets(c, zx0, top - 14 * k, zx1, base + 22 * k, COL.dim, 26 * k, 2);
  c.textAlign = "left"; c.fillStyle = COL.dim; c.fillText("INPUT ZONE", zx0 + 12 * k, top + 20 * k);
  brackets(c, 8, 8, W - 9, H - 9, COL.dim, 34 * k, 2);
}

// ---- drawing
function drawPath(c, pts) {
  c.beginPath();
  pts.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
  c.stroke();
}

function drawStrokes(c) {
  const k = view.k;
  const strokes = [...writer.strokes, writer.cur].filter((s) => s.length).map((s) => ({ live: s === writer.cur, pts: s.map((p) => view.toScreen(p)) }));
  if (!strokes.length) return;
  c.lineCap = c.lineJoin = "round";
  c.globalCompositeOperation = "lighter";
  for (const [w, a] of [[26, 0.07], [16, 0.12], [9, 0.2]]) {          // neon glow
    c.strokeStyle = `rgba(64,232,255,${a})`; c.fillStyle = c.strokeStyle; c.lineWidth = w * k;
    for (const s of strokes) {
      if (s.pts.length === 1) { c.beginPath(); c.arc(s.pts[0][0], s.pts[0][1], (w / 2) * k, 0, 7); c.fill(); }
      else drawPath(c, s.pts);
    }
  }
  c.globalCompositeOperation = "source-over";
  for (const s of strokes) {
    if (s.pts.length === 1) { c.fillStyle = COL.white; c.beginPath(); c.arc(s.pts[0][0], s.pts[0][1], 6 * k, 0, 7); c.fill(); continue; }
    c.strokeStyle = COL.cyan; c.lineWidth = 5 * k; drawPath(c, s.pts);
    c.strokeStyle = COL.white; c.lineWidth = (s.live ? 2 : 1) * k; drawPath(c, s.pts);
  }
}

function arc(c, x, y, r, frac, color, width, start = -Math.PI / 2) {
  c.strokeStyle = color; c.lineWidth = width; c.beginPath(); c.arc(x, y, r, start, start + frac * Math.PI * 2); c.stroke();
}

function glowText(c, text, x, y, size, color, bold = true) {
  c.font = `${bold ? "700 " : ""}${Math.round(size)}px ${FONT}`;
  c.textAlign = "left";
  c.shadowColor = color; c.shadowBlur = 8 * view.k;
  c.fillStyle = color; c.fillText(text, x, y);
  c.shadowBlur = 0;
}

function drawHand(c, hand, cursor, now) {
  const k = view.k;
  if (hand) {
    const pts = hand.map((p) => view.toScreen(p));
    c.strokeStyle = COL.dim; c.lineWidth = 1; c.beginPath();
    for (const [a, b] of HAND_LINKS) { c.moveTo(...pts[a]); c.lineTo(...pts[b]); }
    c.stroke();
    c.fillStyle = COL.cyan;
    pts.forEach((p, i) => { c.beginPath(); c.arc(p[0], p[1], (i % 4 === 0 ? 3 : 2) * k, 0, 7); c.fill(); });
    if (writer.holdShowing(now)) {                     // hold gestures: space / delete / caps
      const g = writer.ctrlGesture;
      const f = Math.min(1, (now - writer.holdStart()) / HOLD_TIME);
      const col = { space: COL.green, delete: COL.red, caps: COL.amber }[g];
      const name = { space: "SPACE", delete: "DELETE", caps: "CASE" }[g];
      const [x, y] = pts[9];
      c.strokeStyle = COL.faint; c.lineWidth = 1; c.beginPath(); c.arc(x, y, 48 * k, 0, 7); c.stroke();
      arc(c, x, y, 48 * k, f, col, 4 * k);
      glowText(c, `${name} ${String(Math.round(f * 100)).padStart(3, " ")}%`, x - 45 * k, y + 76 * k, 16 * k, col);
    }
  }
  if (cursor) {
    const [x, y] = view.toScreen(cursor);
    const col = writer.pen ? COL.green : COL.cyan;
    c.strokeStyle = col; c.lineWidth = 1; c.beginPath(); c.arc(x, y, 15 * k, 0, 7); c.stroke();
    c.lineWidth = 2 * k; c.beginPath();
    for (let a = 0; a < 4; a++) {
      const ca = Math.cos((a * Math.PI) / 2), sa = Math.sin((a * Math.PI) / 2);
      c.moveTo(x + 19 * k * ca, y + 19 * k * sa); c.lineTo(x + 27 * k * ca, y + 27 * k * sa);
    }
    c.stroke();
    const spin = ((now * 140) % 360) * Math.PI / 180, len = (55 * Math.PI) / 180;
    for (const off of [0, Math.PI]) { c.beginPath(); c.arc(x, y, 22 * k, spin + off, spin + off + len); c.stroke(); }
    c.fillStyle = col; c.beginPath(); c.arc(x, y, (writer.pen ? 5 : 2) * k, 0, 7); c.fill();
    c.font = `${Math.round(12 * k)}px ${FONT}`; c.fillStyle = COL.dim; c.textAlign = "left";
    c.fillText(`X${pad(cursor[0], 4)} Y${pad(cursor[1], 4)}`, x + 30 * k, y - 22 * k);
    if (!writer.pen && writer.strokes.length) {        // countdown until the letter is read
      const f = Math.min(1, (now - writer.penUpAt) / COMMIT_DELAY);
      arc(c, x, y, 34 * k, f, COL.amber, 3 * k);
      glowText(c, "ANALYZING", x + 30 * k, y + 46 * k, 13 * k, COL.amber);
    }
  }
}

function draw(hand, cursor, now) {
  const { W, H, dpr } = view;
  const c = ctx;
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.globalCompositeOperation = "source-over";
  if (cam.state === "live" && video.readyState >= 2) {
    c.save();
    if (mirror) { c.translate(W, 0); c.scale(-1, 1); }
    c.drawImage(video, view.ox, view.oy, view.vw * view.s, view.vh * view.s);
    c.restore();
    c.globalCompositeOperation = "multiply";
    c.imageSmoothingEnabled = false;
    c.drawImage(maskLayer, 0, 0, W, H);
    c.imageSmoothingEnabled = true;
  } else {
    c.fillStyle = "rgb(18,18,18)"; c.fillRect(0, 0, W, H);
  }
  c.globalCompositeOperation = "lighter";
  c.drawImage(addLayer, 0, 0, W, H);
  c.globalCompositeOperation = "source-over";
  drawStrokes(c);
  drawHand(c, hand, cursor, now);
}

// ---- one frame: newest picture -> hand -> pen -> screen
function handPoints(lms) {
  const { vw, vh } = view;
  return lms.map((l) => [(mirror ? 1 - l.x : l.x) * vw, l.y * vh, l.z * vw]);
}

function handFrame(hand, now) {     // one camera picture: hand -> gesture -> pen. Returns the cursor.
  let cursor = null, wantDown = false, pt = null;
  if (hand) {
    pt = cursor = hand[8].slice(0, 2);
    writer.gesture = oneHandGesture(hand, writer.pen);
    wantDown = writer.gesture === "pen";
    writer.control(writer.gesture, now);
  } else {
    writer.gesture = "no hand";
  }
  writer.updatePen(wantDown, pt, now);
  return cursor;
}

// New camera pictures: counted by requestVideoFrameCallback where the browser has it (a stream's
// currentTime moves on every screen refresh, so it can't tell a new picture from an old one).
let useFrameCallback = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
let videoFrames = 0, seenFrames = 0, frameGen = 0, liveSince = 0;
function watchVideoFrames() {
  if (!useFrameCallback) return;
  const gen = ++frameGen;
  const cb = () => { if (gen !== frameGen) return; videoFrames += 1; video.requestVideoFrameCallback(cb); };
  video.requestVideoFrameCallback(cb);
}
function newVideoFrame(now) {
  if (useFrameCallback && videoFrames === 0 && now - liveSince > 1.5) useFrameCallback = false;   // never fired here
  if (useFrameCallback) { if (videoFrames === seenFrames) return false; seenFrames = videoFrames; return true; }
  if (video.currentTime === lastVideoTime) return false;
  lastVideoTime = video.currentTime;
  return true;
}

let paused = false;                  // tests drive the writer themselves
function step() {
  requestAnimationFrame(step);
  if (paused) return;
  const now = clock();
  try {
    let hand = lastHand, fresh = false;
    const live = cam.state === "live";
    if (live && video.readyState >= 2) {
      if (newVideoFrame(now)) {
        cam.lastFrameAt = now;
        fresh = true;
        if (video.videoWidth !== view.vw || video.videoHeight !== view.vh) fitVideo();
        hand = null;
        if (tracker) {
          const ts = Math.max(Math.round(performance.now()), lastTs + 1);
          lastTs = ts;
          const res = tracker.detectForVideo(video, ts);
          if (res && res.landmarks && res.landmarks.length) hand = handPoints(res.landmarks[0]);
        }
        lastHand = hand;
        frames += 1;
      } else if (now - cam.lastFrameAt > 2 && !document.hidden) {
        cam.lost();
      }
    }
    const touched = pointer.queue.length > 0;
    if (touched) drainPointer();
    if (pointer.down || touched) {   // finger / mouse on the screen: every event was applied above
      writer.gesture = "touch";
      lastCursor = pointer.pos;
    } else if (!live) {
      writer.gesture = "ready";
      writer.updatePen(false, null, now);     // reads the letter once the pen has been up long enough
      lastCursor = pointer.pos;
    } else if (fresh) {              // the hand pen moves once per new camera picture
      lastCursor = handFrame(hand, now);
    }
    if (now - framesAt >= 1) { fps = frames / (now - framesAt); frames = 0; framesAt = now; }
    draw(lastHand && live ? lastHand : null, lastCursor, now);
    hud.update(now);
    errors = 0;
  } catch (e) {
    errors += 1;
    console.error("frame error", e);
    writer.resetLetter();
    if (errors === 1 || errors % 100 === 0) writer.say("Something went wrong - recovered", COL.red);
  }
}

// ------------------------------------------------------------------ HUD (text on the screen)
const hud = {
  prevText: null, charTimes: [], log: [], lastFlash: null, adv: 30, cols: 20,
  drawn: null, lastCam: null, statusKey: "", headerKey: "",

  measure() {
    const probe = $("probe");
    this.adv = probe.getBoundingClientRect().width / 10 || 30;
    const rows = $("rows");
    const pre = 1.0 * this.adv;     // the ">" and its gap
    this.cols = Math.max(8, Math.floor((rows.clientWidth - pre) / this.adv) - 1);
    this.drawn = null;
  },

  addLog(msg, color = COL.grey) {
    this.log.push({ t: clock(), msg, color });
    if (this.log.length > 4) this.log.shift();
    const el = $("log");
    el.replaceChildren(...[...this.log].reverse().map((l) => {
      const d = document.createElement("div");
      d.textContent = "> " + l.msg.slice(0, 62);
      d.style.color = l.color;
      return d;
    }));
  },

  trackText(text, guesses, now) {
    const prev = this.prevText;
    if (text === prev) return;
    if (prev === null) { this.charTimes = new Array(text.length).fill(0); this.prevText = text; return; }
    let n = 0;
    while (n < Math.min(text.length, prev.length) && text[n] === prev[n]) n++;
    this.charTimes = this.charTimes.slice(0, n).concat(new Array(text.length - n).fill(now));
    const added = text.slice(n);
    if (added.trim() && guesses.length) {
      const [c, p] = guesses[0];
      this.addLog(`READ '${c}'  CONFIDENCE ${Math.round(p * 100)}%`, p > 0.6 ? COL.green : COL.amber);
    } else if (added === "\n") this.addLog("NEW LINE", COL.green);
    else if (added && !added.trim()) this.addLog("SPACE", COL.green);
    else if (text.length < prev.length) this.addLog(`DELETED '${prev.slice(text.length)}'`, COL.red);
    this.prevText = text;
  },

  glitch(i, now) {
    const n = Math.imul(i * 1000 + Math.floor(now * 24), 2654435761) >>> 0;
    return GLITCH[n % GLITCH.length];
  },

  renderText(now) {
    const text = writer.text;
    const animating = this.charTimes.some((t) => now - t < 0.8);
    if (!animating && this.drawn === text) return;
    this.drawn = animating ? null : text;
    // wrap into lines of `cols` characters, like a text editor
    const rows = [];
    let row = [];
    for (let i = 0; i < text.length; i++) {
      if (text[i] === "\n") { rows.push(row); row = []; continue; }
      row.push(i);
      if (row.length > this.cols) {
        let cut = 0;
        row.forEach((j, kk) => { if (text[j] === " ") cut = kk; });
        if (cut > 0) { rows.push(row.slice(0, cut)); row = row.slice(cut + 1); }
        else { rows.push(row.slice(0, -1)); row = row.slice(-1); }
      }
    }
    rows.push(row);
    const shown = rows.slice(-2);
    const els = shown.map((idxs, r) => {
      const line = document.createElement("div");
      line.className = "line";
      const pre = document.createElement("span");
      pre.className = "pre"; pre.textContent = ">";
      line.append(pre);
      let settled = "";
      const flush = () => { if (settled) { const s = document.createElement("span"); s.className = "ok"; s.textContent = settled; line.append(s); settled = ""; } };
      for (const i of idxs) {
        const age = now - (i < this.charTimes.length ? this.charTimes[i] : 0);
        if (age >= 0.8 || text[i] === " ") { settled += text[i]; continue; }
        flush();
        const s = document.createElement("span");
        s.className = age < 0.32 ? "dec" : "hot";
        s.textContent = age < 0.32 ? this.glitch(i, now) : text[i];
        line.append(s);
      }
      flush();
      if (r === shown.length - 1) { const cur = document.createElement("span"); cur.className = "cur"; line.append(cur); }
      return line;
    });
    if (!text) {
      const ph = document.createElement("span");
      ph.className = "ph"; ph.textContent = "WRITE A LETTER IN THE INPUT ZONE...";
      els[0].insertBefore(ph, els[0].lastChild);
    }
    $("rows").replaceChildren(...els);
    $("rows").classList.toggle("two", shown.length === 2);
  },

  renderHeader() {
    const text = writer.text, g = writer.lastGuesses;
    const key = text.length + "|" + text.split("\n").length + "|" + JSON.stringify(g);
    if (key === this.headerKey) return;
    this.headerKey = key;
    $("count").textContent = `CHARS ${pad(text.length, 3)}   LINES ${pad(text.split("\n").length, 2)}`;
    const last = $("last"), alts = $("alts");
    if (g.length) {
      const [c, p] = g[0];
      last.textContent = `LAST READ '${c}' ${Math.round(p * 100)}%`;
      last.style.color = p > 0.6 ? COL.green : COL.amber;
      alts.replaceChildren(...g.slice(1).map(([a, q], i) => {
        const b = document.createElement("button");
        b.type = "button"; b.className = "alt";
        b.textContent = `[${i + 2}] ${a} ${Math.round(q * 100)}%`;
        b.title = `Replace the last letter with ${a}`;
        b.addEventListener("click", () => { writer.pick(i + 1); b.blur(); });
        return b;
      }));
    } else { last.textContent = ""; alts.replaceChildren(); }
  },

  renderStatus(now) {
    const pen = writer.pen ? "DOWN" : "UP";
    const modeName = mode === "touch" || cam.state !== "live" ? "TOUCH" : "WRITE";
    const caseName = writer.capitalsOnly || writer.caps ? "CAPITALS" : "small";
    const gesture = writer.reading ? "READING" : String(writer.gesture).toUpperCase();
    const key = [pen, gesture, modeName, caseName].join("|");
    if (key !== this.statusKey) {
      this.statusKey = key;
      $("st-pen").textContent = pen;
      $("st-pen").style.color = writer.pen ? COL.green : COL.dim;
      $("st-gesture").textContent = gesture;
      $("st-mode").textContent = modeName;
      $("st-case").textContent = caseName;
      $("pendot").hidden = !writer.pen;
    }
    if (now - fpsAt > 0.5) {
      fpsShown = Math.round(fps); fpsAt = now;
      const t = new Date();
      $("clock").textContent = `FPS ${cam.state === "live" ? pad(fpsShown, 2) : "--"}   ${[t.getHours(), t.getMinutes(), t.getSeconds()].map((v) => pad(v, 2)).join(":")}`;
    }
  },

  renderLog(now) {
    const kids = $("log").children, n = this.log.length;
    for (let i = 0; i < kids.length; i++) {
      const l = this.log[n - 1 - i];
      if (!l) continue;
      const age = now - l.t;
      const a = age < 5 ? 1 : Math.max(0, 1 - (age - 5) / 3);
      kids[i].style.opacity = (a * (1 - 0.15 * i)).toFixed(2);
    }
  },

  update(now) {
    if (writer.flash && writer.flash !== this.lastFlash) {
      this.lastFlash = writer.flash;
      this.addLog(writer.flash.msg.toUpperCase(), writer.flash.color);
    }
    this.trackText(writer.text, writer.lastGuesses, now);
    this.renderText(now);
    this.renderHeader();
    this.renderStatus(now);
    this.renderLog(now);
  },
};

// ------------------------------------------------------------------ camera states and the alert panel
const ALERTS = {
  connecting: ["CONNECTING TO CAMERA", ["STARTING THE CAMERA...", "IF THE BROWSER ASKS, ALLOW THE CAMERA."], COL.amber],
  denied: ["CAMERA ACCESS BLOCKED", ["ALLOW THE CAMERA FOR THIS PAGE IN YOUR BROWSER'S SETTINGS,", "THEN TAP RETRY. YOU CAN WRITE BY TOUCH MEANWHILE."], COL.red],
  missing: ["NO CAMERA FOUND", ["CONNECT A CAMERA. RETRYING AUTOMATICALLY.", "YOU CAN WRITE BY TOUCH OR MOUSE MEANWHILE."], COL.red],
  busy: ["CAMERA IS BUSY", ["ANOTHER APP IS USING THE CAMERA. CLOSE IT;", "RETRYING AUTOMATICALLY."], COL.red],
  lost: ["CAMERA SIGNAL LOST", ["THE CAMERA STOPPED SENDING PICTURES.", "RECONNECTING AUTOMATICALLY. YOUR TEXT IS SAFE."], COL.red],
  insecure: ["CAMERA NEEDS A SECURE LINK", ["OPEN THIS PAGE WITH AN https:// ADDRESS.", "YOU CAN WRITE BY TOUCH MEANWHILE."], COL.red],
};

function onCameraState(state) {
  const msg = { live: ["CAMERA ONLINE", COL.green], lost: ["CAMERA SIGNAL LOST - RECONNECTING", COL.red],
    missing: ["NO CAMERA FOUND - RETRYING", COL.red], busy: ["CAMERA BUSY - RETRYING", COL.red],
    denied: ["CAMERA ACCESS BLOCKED", COL.red], connecting: ["CONNECTING TO CAMERA", COL.amber],
    insecure: ["CAMERA NEEDS HTTPS", COL.red] }[state];
  if (msg && hud.lastCam !== null) hud.addLog(...msg);
  hud.lastCam = state;
  if (state === "live") { lastVideoTime = -1; liveSince = clock(); fitVideo(); watchVideoFrames(); keepAwake(); }
  if (state !== "live") { lastHand = null; fitVideo(); }
  const a = ALERTS[state];
  const box = $("alert");
  box.hidden = !a || mode !== "camera";
  if (a) {
    $("alert-title").textContent = a[0];
    $("alert-lines").replaceChildren(...a[1].map((t) => Object.assign(document.createElement("div"), { textContent: t })));
    box.style.setProperty("--ac", a[2]);
    $("alert-retry").hidden = !["denied", "missing", "busy", "lost"].includes(state);
  }
}

// ------------------------------------------------------------------ input: touch / mouse writing, keys, buttons
// The pen goes down on the pointerdown itself and every move (with the browser's coalesced in-between
// points) is queued with its own time; step() applies them all, so a stroke keeps its start and its
// shape at any frame rate.
const eventTime = (e) => {      // event clock, if it is the same as performance.now() (it is in current browsers)
  const t = e.timeStamp;
  return t > 0 && Math.abs(t - performance.now()) < 2000 ? t / 1000 : clock();
};
function drainPointer() {
  for (const [kind, pt, t] of pointer.queue) {
    if (kind === "down") writer.touchDown(pt, t);
    else if (kind === "move") writer.touchMove(pt, t);
    else writer.touchUp(pt, t);
  }
  pointer.queue.length = 0;
}
canvas.addEventListener("pointerdown", (e) => {
  if (pointer.id !== null) return;
  const pt = view.toVideo(e.clientX, e.clientY);
  pointer.id = e.pointerId; pointer.down = true; pointer.pos = pt;
  pointer.queue.push(["down", pt, eventTime(e)]);
  try { canvas.setPointerCapture(e.pointerId); } catch { /* fine without */ }
  e.preventDefault();
});
canvas.addEventListener("pointermove", (e) => {
  if (pointer.id !== null && e.pointerId !== pointer.id) return;
  if (pointer.down) {
    const all = typeof e.getCoalescedEvents === "function" ? e.getCoalescedEvents() : [];
    for (const ev of all.length ? all : [e]) pointer.queue.push(["move", view.toVideo(ev.clientX, ev.clientY), eventTime(ev)]);
  }
  if (e.pointerType === "mouse" || pointer.down) pointer.pos = view.toVideo(e.clientX, e.clientY);
});
const pointerUp = (e) => {
  if (e.pointerId !== pointer.id) return;
  const pt = e.type === "pointerup" ? view.toVideo(e.clientX, e.clientY) : null;   // a cancel has no real position
  pointer.queue.push(["up", pt, eventTime(e)]);
  pointer.id = null; pointer.down = false;
  if (e.pointerType !== "mouse") pointer.pos = null;
};
canvas.addEventListener("pointerup", pointerUp);
canvas.addEventListener("pointercancel", pointerUp);
canvas.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse" && !pointer.down) pointer.pos = null; });

function toast(msg, color = COL.green) { writer.say(msg, color); }

async function copyText() {
  const text = writer.text;
  if (!text) { toast("Nothing to copy yet", COL.grey); return; }
  try {
    await navigator.clipboard.writeText(text);
    toast("Text copied");
  } catch {
    const ta = Object.assign(document.createElement("textarea"), { value: text });
    ta.style.cssText = "position:fixed;opacity:0";
    document.body.append(ta); ta.select();
    const ok = document.execCommand && document.execCommand("copy");
    ta.remove();
    toast(ok ? "Text copied" : "Copy is blocked here - select the text in the menu", ok ? COL.green : COL.amber);
  }
}

function saveText() {
  if (!writer.text) { toast("Nothing to save yet", COL.grey); return; }
  const t = new Date();
  const name = `airwriter_${t.getFullYear()}${pad(t.getMonth() + 1, 2)}${pad(t.getDate(), 2)}_${pad(t.getHours(), 2)}${pad(t.getMinutes(), 2)}.txt`;
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([writer.text], { type: "text/plain" })), download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  toast("Saved " + name);
}

const canFullscreen = !!(document.documentElement.requestFullscreen || document.documentElement.webkitRequestFullscreen);
function toggleFullscreen() {
  const el = document.documentElement;
  if (document.fullscreenElement || document.webkitFullscreenElement) (document.exitFullscreen || document.webkitExitFullscreen).call(document);
  else if (canFullscreen) Promise.resolve((el.requestFullscreen || el.webkitRequestFullscreen).call(el)).catch(() => {});
}

let wakeLock = null;
async function keepAwake() {
  try { if ("wakeLock" in navigator && !wakeLock && !document.hidden) { wakeLock = await navigator.wakeLock.request("screen"); wakeLock.addEventListener("release", () => (wakeLock = null)); } } catch { /* not allowed: fine */ }
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && mode === "camera") keepAwake(); });

function setSmallLetters(on) {
  writer.capitalsOnly = !on;
  writer.caps = !on;
  store.set("capitalsOnly", writer.capitalsOnly);
  buildStatic();
  syncMenu();
  toast(on ? "Small letters on - hold the little finger up to switch CAPITALS" : "Capital letters only", COL.cyan);
}

function syncMenu() {
  $("m-small").textContent = "SMALL LETTERS: " + (writer.capitalsOnly ? "OFF" : "ON");
  $("m-caps").hidden = writer.capitalsOnly;
  $("m-caps").textContent = "CAPITALS: " + (writer.caps ? "ON" : "OFF");
  $("m-mirror").textContent = "MIRROR: " + (mirror ? "ON" : "OFF");
  $("m-full").hidden = !canFullscreen;
  $("m-camera").textContent = mode === "camera" ? "WRITE BY TOUCH (CAMERA OFF)" : "USE THE CAMERA";
}

function openPanel(id) {
  for (const p of ["menu", "help"]) $(p).hidden = p !== id;
  if (id === "menu") syncMenu();
  if (id) $(id).querySelector("button")?.focus({ preventScroll: true });
}

function startTouch() {
  mode = "touch";
  cam.stop();
  $("alert").hidden = true;
  $("boot").hidden = true;
  hud.addLog("TOUCH MODE - WRITE WITH YOUR FINGER OR THE MOUSE", COL.cyan);
}

function startCamera() {
  mode = "camera";
  $("boot").hidden = true;
  cam.start();
}

const actions = {
  space: () => writer.space(), del: () => writer.delete(), copy: copyText, "menu-btn": () => openPanel("menu"),
  "m-newline": () => { writer.newLine(); openPanel(null); }, "m-clear": () => { writer.clear(); openPanel(null); },
  "m-save": () => { saveText(); openPanel(null); }, "m-small": () => setSmallLetters(writer.capitalsOnly),
  "m-caps": () => { writer.toggleCaps(); syncMenu(); },
  "m-mirror": () => { mirror = !mirror; store.set("mirror", mirror); writer.resetLetter(); syncMenu(); },
  "m-full": () => { toggleFullscreen(); openPanel(null); }, "m-help": () => openPanel("help"),
  "m-camera": () => { openPanel(null); if (mode === "camera") startTouch(); else startCamera(); },
  "m-close": () => openPanel(null), "help-close": () => openPanel(null),
  "alert-retry": () => cam.start(), "alert-touch": () => startTouch(),
  "boot-start": () => startCamera(), "boot-touch": () => startTouch(),
};
for (const [id, fn] of Object.entries(actions)) {
  $(id).addEventListener("click", (e) => { e.currentTarget.blur(); fn(); });
}

window.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const panelOpen = !$("menu").hidden || !$("help").hidden;
  if (e.key === "Escape") { if (panelOpen) openPanel(null); return; }
  if (panelOpen || !$("boot").hidden) return;
  const k = e.key;
  const keys = {
    " ": () => writer.space(), Backspace: () => writer.delete(), Enter: () => writer.newLine(),
    Tab: () => writer.toggleCaps(), 1: () => writer.pick(0), 2: () => writer.pick(1), 3: () => writer.pick(2),
    c: () => writer.clear(), s: saveText, m: actions["m-mirror"], f: toggleFullscreen,
    h: () => { showHelp = !showHelp; $("hint").hidden = !showHelp; },
  };
  const fn = keys[k.length === 1 ? k.toLowerCase() : k];
  if (fn) { e.preventDefault(); fn(); }
});

window.addEventListener("resize", layout);
window.addEventListener("orientationchange", () => setTimeout(layout, 200));
window.addEventListener("pagehide", () => writer.changed());

// ------------------------------------------------------------------ start-up: load the networks
function bootLine(id, text, state, color) {
  const row = $(id);
  row.querySelector(".v").textContent = text;
  const s = row.querySelector(".s");
  s.textContent = state;
  s.style.color = color || "";
}
const mb = (n) => (n / 1e6).toFixed(1);
// download progress. The real size is known; a server's Content-Length can be the smaller compressed size.
function progress(id, got, size) {
  const f = Math.min(got / size, 0.99);
  bootLine(id, `${mb(got)} / ${mb(size)} MB`, `[${String(Math.round(f * 100)).padStart(3)}%]`);
}

async function loadTracker() {
  bootLine("b-hand", "DOWNLOADING", "[  0%]");
  const res = await fetch("hand_landmarker.task");
  if (!res.ok) throw new Error("hand model: HTTP " + res.status);
  const { readWithProgress } = await import("./letters.js");
  const buf = await readWithProgress(res, (got) => progress("b-hand", got, 7819105));
  bootLine("b-hand", `${mb(buf.byteLength)} MB`, "[ OK ]", COL.green);
  bootLine("b-engine", "LOADING", "[ .. ]");
  const { FilesetResolver, HandLandmarker } = await import(`${MP_URL}/vision_bundle.mjs`);
  const files = await FilesetResolver.forVisionTasks(`${MP_URL}/wasm`);
  const options = (delegate) => ({
    baseOptions: { modelAssetBuffer: new Uint8Array(buf), delegate },
    runningMode: "VIDEO", numHands: 1,
    minHandDetectionConfidence: 0.6, minHandPresenceConfidence: 0.6, minTrackingConfidence: 0.5,
  });
  try { tracker = await HandLandmarker.createFromOptions(files, options("GPU")); bootLine("b-engine", "GPU", "[ OK ]", COL.green); }
  catch (e) {
    console.warn("GPU hand tracking unavailable, using CPU:", e);
    tracker = await HandLandmarker.createFromOptions(files, options("CPU"));
    bootLine("b-engine", "CPU", "[ OK ]", COL.green);
  }
}

async function boot() {
  layout();
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { view.W = 0; layout(); });
  requestAnimationFrame(step);
  bootLine("b-net", "DOWNLOADING", "[  0%]");
  const net = reader.init((got) => progress("b-net", got, 2364436))
    .then(() => { bootLine("b-net", "2.4 MB", "[ OK ]", COL.green); hud.addLog("LETTER NETWORK .......... LOADED", COL.cyan); });
  const hand = loadTracker().then(() => hud.addLog("HAND TRACKER ............ ONLINE", COL.cyan));
  const [r1, r2] = await Promise.allSettled([net, hand]);
  if (r1.status === "rejected") { console.error(r1.reason); bootLine("b-net", "FAILED - CHECK THE INTERNET AND RELOAD", "[FAIL]", COL.red); }
  if (r2.status === "rejected") { console.error(r2.reason); bootLine("b-engine", "FAILED - CHECK THE INTERNET AND RELOAD", "[FAIL]", COL.red); }
  if (r1.status === "fulfilled") {
    $("boot-touch").disabled = false;
    if (r2.status === "fulfilled") {
      $("boot-start").disabled = false;
      $("boot-start").focus({ preventScroll: true });
      hud.addLog("RAISE YOUR INDEX FINGER TO WRITE", COL.cyan);
    }
  }
  if (writer.text) hud.addLog(`RESTORED ${writer.text.length} CHARACTERS FROM LAST TIME`, COL.grey);
  window.airwriter = {           // for tests (docs/test/)
    writer, view, cam, reader, hud, oneHandGesture, handFrame,
    get tracker() { return tracker; }, get fps() { return fps; },
    pause(on) { paused = on; },
  };
}

boot();
