// Letter reader for the browser: the same small network and the same steps as letter_model.py.
// Strokes are arrays of [x, y] points (any pixel scale).

export const LETTERS = [..."ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"];
const STROKE_WIDTH = 0.085;
const VIEW_TRIMS = [[0, 0], [0.05, 0], [0, 0.05], [0.05, 0.05]];
const isUpper = (c) => c === c.toUpperCase() && c !== c.toLowerCase();

// ---------------------------------------------------------------- geometry
function extent(s) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of s) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  return { x0, y0, x1, y1 };
}
const ptpMax = (s) => { if (s.length < 2) return 0; const e = extent(s); return Math.max(e.x1 - e.x0, e.y1 - e.y0); };

function cumdist(s) {
  const d = [0];
  for (let i = 1; i < s.length; i++) d.push(d[i - 1] + Math.hypot(s[i][0] - s[i - 1][0], s[i][1] - s[i - 1][1]));
  return d;
}

function interp(t, d, f) {          // np.interp: last j with d[j] <= t
  const n = d.length;
  if (t <= d[0]) return f[0];
  if (t >= d[n - 1]) return f[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (d[m] <= t) lo = m; else hi = m; }
  return f[lo] + (f[lo + 1] - f[lo]) * (t - d[lo]) / (d[lo + 1] - d[lo]);
}

/** Even point spacing + a light smoothing, so tracking jitter doesn't look like ink. */
export function cleanStrokes(strokes) {
  const arrs = strokes.filter((s) => s.length);
  if (!arrs.length) return [];
  const e = extent(arrs.flat());
  const step = Math.max(Math.max(e.x1 - e.x0, e.y1 - e.y0) / 48, 0.5);
  return arrs.map((s) => {
    const d = s.length > 1 ? cumdist(s) : [0];
    const L = d[d.length - 1];
    if (s.length < 3 || L < step * 2) return s.map((p) => [p[0], p[1]]);
    const n = Math.max(Math.trunc(L / step), 4);
    const xs = s.map((p) => p[0]), ys = s.map((p) => p[1]);
    let r = [];
    for (let i = 0; i < n; i++) { const t = (L * i) / (n - 1); r.push([interp(t, d, xs), interp(t, d, ys)]); }
    if (r.length >= 5) {
      const pad = [r[0], r[0], ...r, r[r.length - 1], r[r.length - 1]];
      r = r.map((_, i) => {
        let x = 0, y = 0;
        for (let k = 0; k < 5; k++) { x += pad[i + k][0]; y += pad[i + k][1]; }
        return [x / 5, y / 5];
      });
    }
    return r;
  });
}

/** Cut a fraction a off the start and b off the end of every longer stroke (lead-in / tail hooks). */
export function trimStrokes(strokes, a, b) {
  return strokes.map((s) => {
    const size = s.length ? ptpMax(s) : 0;
    const closed = s.length >= 2 && Math.hypot(s[0][0] - s[s.length - 1][0], s[0][1] - s[s.length - 1][1]) < 0.25 * size;
    if (s.length < 8 || closed) return s;
    const d = cumdist(s), L = d[d.length - 1];
    const kept = s.filter((_, i) => d[i] >= a * L && d[i] <= (1 - b) * L);
    return kept.length >= 4 ? kept : s;
  });
}

// ---------------------------------------------------------------- strokes -> 28x28 image
const S = 112;
let canvas, ctx;
function drawCtx() {
  if (!ctx) {
    canvas = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(S, S) : Object.assign(document.createElement("canvas"), { width: S, height: S });
    ctx = canvas.getContext("2d", { willReadFrequently: true });
  }
  return ctx;
}
const KERNEL = (() => {           // cv2.GaussianBlur(sigma=2): 13 taps
  const k = [];
  for (let i = -6; i <= 6; i++) k.push(Math.exp(-(i * i) / 8));
  const s = k.reduce((a, b) => a + b, 0);
  return k.map((v) => v / s);
})();
const reflect = (i, n) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);
export let WIDTH_FIX = 1.8;          // measured: makes these images match cv2's to 0.2% on average
export const setWidthFix = (v) => (WIDTH_FIX = v);

/** Draw a letter as an EMNIST-style image: Float32Array(784), 0..1, white ink on black. */
export function renderStrokes(strokes, size = 28) {
  strokes = strokes.filter((s) => s.length);
  const out = new Float32Array(size * size);
  if (!strokes.length) return out;
  const e = extent(strokes.flat());
  const longest = Math.max(e.x1 - e.x0, e.y1 - e.y0, 1);
  const inner = (S * (size - 4)) / size;
  const scale = inner / longest;
  const ox = (S - (e.x1 - e.x0) * scale) / 2 - e.x0 * scale;
  const oy = (S - (e.y1 - e.y0) * scale) / 2 - e.y0 * scale;
  const width = Math.max(2, Math.round(STROKE_WIDTH * inner));
  const c = drawCtx();
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.fillStyle = "#000";
  c.fillRect(0, 0, S, S);
  c.fillStyle = c.strokeStyle = "#fff";
  c.lineWidth = width + WIDTH_FIX;     // cv2 draws thick anti-aliased lines a little wider than asked
  c.lineCap = c.lineJoin = "round";
  for (const s of strokes) {
    // same 1/16 pixel rounding as cv2 (shift=4); +0.5: canvas pixel centres sit at .5
    const q = s.map(([x, y]) => [Math.round((x * scale + ox) * 16), Math.round((y * scale + oy) * 16)]);
    const spread = Math.max(...q.map((p) => Math.max(Math.abs(p[0] - q[0][0]), Math.abs(p[1] - q[0][1]))));
    if (q.length === 1 || spread < 32) {
      const mx = Math.round(q.reduce((a, p) => a + p[0], 0) / q.length), my = Math.round(q.reduce((a, p) => a + p[1], 0) / q.length);
      c.beginPath();
      c.arc(mx / 16 + 0.5, my / 16 + 0.5, Math.trunc(width * 0.7 * 16) / 16, 0, Math.PI * 2);
      c.fill();
    } else {
      c.beginPath();
      q.forEach(([x, y], i) => (i ? c.lineTo(x / 16 + 0.5, y / 16 + 0.5) : c.moveTo(x / 16 + 0.5, y / 16 + 0.5)));
      c.stroke();
    }
  }
  const px = c.getImageData(0, 0, S, S).data;
  const a = new Float32Array(S * S), b = new Float32Array(S * S);
  for (let i = 0; i < S * S; i++) a[i] = px[i * 4];
  for (let y = 0; y < S; y++)                       // blur rows
    for (let x = 0; x < S; x++) {
      let v = 0;
      for (let k = 0; k < 13; k++) v += KERNEL[k] * a[y * S + reflect(x + k - 6, S)];
      b[y * S + x] = v;
    }
  for (let y = 0; y < S; y++)                       // blur columns
    for (let x = 0; x < S; x++) {
      let v = 0;
      for (let k = 0; k < 13; k++) v += KERNEL[k] * b[reflect(y + k - 6, S) * S + x];
      a[y * S + x] = Math.round(v);
    }
  const f = S / size;                               // INTER_AREA: average of f x f blocks
  let max = 0;
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      let v = 0;
      for (let dy = 0; dy < f; dy++) for (let dx = 0; dx < f; dx++) v += a[(y * f + dy) * S + x * f + dx];
      v = Math.round(v / (f * f));
      out[y * size + x] = v;
      if (v > max) max = v;
    }
  const m = Math.max(max, 1);
  for (let i = 0; i < out.length; i++) out[i] /= m;
  return out;
}

// ---------------------------------------------------------------- the network
const SHAPES = [[32, 1], [32, 32], [64, 32], [64, 64], [128, 64], [128, 128]];
let net = null;

export async function loadNet(url = "letters.bin", onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`letters.bin: HTTP ${res.status}`);
  const buf = await readWithProgress(res, onProgress);
  const all = new Float32Array(buf);
  let o = 0;
  const take = (n) => { const v = all.subarray(o, o + n); o += n; return v; };
  net = { convs: SHAPES.map(([out, cin]) => ({ out, cin, w: take(out * cin * 9), b: take(out) })) };
  net.fc1 = { w: take(256 * 1152), b: take(256) };
  net.fc2 = { w: take(37 * 256), b: take(37) };
  if (o !== all.length) throw new Error("letters.bin has the wrong size");
  return net;
}

export async function readWithProgress(res, onProgress) {
  const total = +res.headers.get("Content-Length") || 0;
  if (!res.body || !onProgress) return res.arrayBuffer();
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onProgress(got, total);
  }
  const out = new Uint8Array(got);
  let p = 0;
  for (const c of chunks) { out.set(c, p); p += c.length; }
  return out.buffer;
}

function conv(inp, H, W, { out: O, cin: C, w, b }) {
  const PW = W + 2, PH = H + 2, HW = H * W;
  const pad = new Float32Array(C * PH * PW);
  for (let c = 0; c < C; c++)
    for (let y = 0; y < H; y++) pad.set(inp.subarray(c * HW + y * W, c * HW + y * W + W), c * PH * PW + (y + 1) * PW + 1);
  const res = new Float32Array(O * HW);
  for (let o = 0; o < O; o++) {
    const ob = o * HW;
    res.fill(b[o], ob, ob + HW);
    for (let c = 0; c < C; c++) {
      const wb = (o * C + c) * 9, pb = c * PH * PW;
      const w0 = w[wb], w1 = w[wb + 1], w2 = w[wb + 2], w3 = w[wb + 3], w4 = w[wb + 4],
        w5 = w[wb + 5], w6 = w[wb + 6], w7 = w[wb + 7], w8 = w[wb + 8];
      for (let y = 0; y < H; y++) {
        const ro = ob + y * W, r0 = pb + y * PW, r1 = r0 + PW, r2 = r1 + PW;
        for (let x = 0; x < W; x++)
          res[ro + x] += w0 * pad[r0 + x] + w1 * pad[r0 + x + 1] + w2 * pad[r0 + x + 2]
            + w3 * pad[r1 + x] + w4 * pad[r1 + x + 1] + w5 * pad[r1 + x + 2]
            + w6 * pad[r2 + x] + w7 * pad[r2 + x + 1] + w8 * pad[r2 + x + 2];
      }
    }
  }
  for (let i = 0; i < res.length; i++) if (res[i] < 0) res[i] = 0;
  return res;
}

function pool(inp, C, H, W) {
  const h = H >> 1, w = W >> 1, out = new Float32Array(C * h * w);
  for (let c = 0; c < C; c++)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = c * H * W + 2 * y * W + 2 * x;
        out[c * h * w + y * w + x] = Math.max(inp[i], inp[i + 1], inp[i + W], inp[i + W + 1]);
      }
  return out;
}

function dense(inp, { w, b }, relu) {
  const n = b.length, m = inp.length, out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = b[i];
    const r = i * m;
    for (let j = 0; j < m; j++) v += w[r + j] * inp[j];
    out[i] = relu && v < 0 ? 0 : v;
  }
  return out;
}

/** Logits for one 28x28 image. */
export function forward(img) {
  let x = img, H = 28, W = 28;
  for (let blk = 0; blk < 3; blk++) {
    x = conv(x, H, W, net.convs[blk * 2]);
    x = conv(x, H, W, net.convs[blk * 2 + 1]);
    x = pool(x, net.convs[blk * 2 + 1].out, H, W);
    H >>= 1; W >>= 1;
  }
  return dense(dense(x, net.fc1, true), net.fc2, false);
}

function softmax(z) {
  const m = Math.max(...z);
  const e = Array.from(z, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Class probabilities, averaged over a few trims of the stroke ends. */
export function probs(strokes) {
  const cleaned = cleanStrokes(strokes);
  const sum = new Array(LETTERS.length).fill(0);
  for (const [a, b] of VIEW_TRIMS) {
    const p = softmax(forward(renderStrokes(trimStrokes(cleaned, a, b))));
    p.forEach((v, i) => (sum[i] += v / VIEW_TRIMS.length));
  }
  return sum;
}

// ---------------------------------------------------------------- shape checks
function hull(points) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of p.reverse()) { while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

function minAreaRect(points) {     // side lengths of the smallest rotated box
  const h = hull(points);
  if (h.length < 2) return [0, 0];
  let best = null;
  for (let i = 0; i < h.length; i++) {
    const a = h[i], b = h[(i + 1) % h.length];
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (L < 1e-12) continue;
    const ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L;
    let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
    for (const [x, y] of h) {
      const u = x * ux + y * uy, v = -x * uy + y * ux;
      u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v);
    }
    const r = [u1 - u0, v1 - v0];
    if (!best || r[0] * r[1] < best[0] * best[1]) best = r;
  }
  return best || [0, 0];
}

/** True for a thin, roughly vertical mark (I, l, or i with its dot). */
function isUprightLine(strokes) {
  let mi = 0;
  strokes.forEach((s, i) => { if (ptpMax(s) > ptpMax(strokes[mi])) mi = i; });
  const main = strokes[mi];
  if (main.length < 2) return false;
  const size = ptpMax(main);
  if (strokes.some((s, i) => i !== mi && s.length > 1 && ptpMax(s) > 0.25 * size)) return false;
  const [w, h] = minAreaRect(main);
  if (Math.max(w, h) < 1e-6 || Math.min(w, h) / Math.max(w, h) > 0.2) return false;
  const n = main.length;
  const mx = main.reduce((a, p) => a + p[0], 0) / n, my = main.reduce((a, p) => a + p[1], 0) / n;
  let sxx = 0, syy = 0, sxy = 0;
  for (const [x, y] of main) { sxx += (x - mx) ** 2; syy += (y - my) ** 2; sxy += (x - mx) * (y - my); }
  const th = 0.5 * Math.atan2(2 * sxy, sxx - syy);     // direction of the main axis
  const vx = Math.cos(th), vy = Math.sin(th);
  return (Math.atan2(Math.abs(vx), Math.abs(vy)) * 180) / Math.PI < 30;
}

/** True if one stroke is a tiny mark next to a bigger one (the dot of i or j). */
function hasDot(strokes) {
  if (strokes.length < 2) return false;
  const sizes = strokes.map(ptpMax);
  return Math.min(...sizes) < 0.2 * Math.max(...sizes);
}

/** Which LETTER was written, in the case the user chose. Returns [[char, probability], ...] best first. */
export function readLetter(strokes, caps, { k = 3, capitalsOnly = false } = {}) {
  strokes = strokes.filter((s) => s.length);
  const p = probs(strokes);
  const letters = new Map();
  p.forEach((v, i) => {
    if (capitalsOnly && !isUpper(LETTERS[i])) return;
    const key = LETTERS[i].toUpperCase();
    letters.set(key, (letters.get(key) || 0) + v);
  });
  if (capitalsOnly) {
    const tot = [...letters.values()].reduce((a, b) => a + b, 0) || 1;
    for (const [c, v] of letters) letters.set(c, v / tot);
  }
  let top = null;
  for (const [c, v] of letters) if (top === null || v > letters.get(top)) top = c;
  if (top === "L" && isUprightLine(strokes)) letters.set("I", Math.max(letters.get("I"), letters.get("L") + 1e-3));
  const ranked = [...letters.entries()].sort((a, b) => b[1] - a[1]);
  const dot = hasDot(strokes);
  const out = [];
  for (let [ch, prob] of ranked) {
    if (!caps) ch = ch === "I" ? (dot ? "i" : "l") : ch.toLowerCase();
    if (out.every(([c]) => c !== ch)) out.push([ch, prob]);
    if (out.length === k) break;
  }
  return out;
}
