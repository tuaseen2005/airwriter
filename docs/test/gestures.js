// Frame-level test of the browser writer (same scenario as the desktop app's one-hand simulation).
// Run in the app page:  (await import('./test/gestures.js')).run()
// point = write, V sign = lift, palm = space, fist = lift (must not delete), thumb out = delete, little finger = caps.

let seed = 5;
const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296);
const noise = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand()) * 0.8;

export function hand(tip, kind) {
  const x = tip[0], y = tip[1] + 130;
  const up = { point: [1, 0, 0, 0], vee: [1, 1, 0, 0], palm: [1, 1, 1, 1], fist: [0, 0, 0, 0], thumb: [0, 0, 0, 0], pinky: [0, 0, 0, 1] }[kind];
  let thumb = [[x + 20, y - 20], [x + 35, y - 35], [x + 45, y - 50], [x + 50, y - 62]];
  if (kind === "thumb") thumb = [[x + 25, y - 20], [x + 50, y - 30], [x + 75, y - 40], [x + 100, y - 50]];
  if (kind === "fist") thumb = [[x + 20, y - 20], [x + 25, y - 35], [x + 15, y - 50], [x + 5, y - 58]];
  let p = [[x, y], ...thumb];
  [0, -18, -34, -48].forEach((dx, i) => {
    p = p.concat(up[i] ? [[x + dx, y - 60], [x + dx, y - 90], [x + dx, y - 110], [x + dx, y - 130]]
      : [[x + dx, y - 60], [x + dx, y - 80], [x + dx, y - 65], [x + dx, y - 50]]);
  });
  return p.map(([a, b]) => [a + noise(), b + noise()]);
}

export async function run() {
  const A = window.airwriter;
  const W = A.writer;
  A.pause(true);
  const saved = { text: W.text, capitalsOnly: W.capitalsOnly, caps: W.caps };
  W.clear(); await W.chain;
  W.capitalsOnly = true; W.caps = true;
  const H = A.view.visibleH();
  const TOP = 0.34 * H, MID = 0.545 * H, BASE = 0.75 * H;
  let now = 1000;
  const seen = new Set();
  const frame = (tip, kind) => {
    now += 1 / 25;
    const h = hand(tip, kind);
    seen.add(kind + "->" + A.oneHandGesture(h, W.pen));
    A.handFrame(h, now);
  };
  const write = async (strokes, between = "vee") => {
    for (const s of strokes) {
      for (let i = 0; i < 3; i++) frame(s[0], between);
      for (const p of s) frame(p, "point");
      for (let i = 0; i < 6; i++) frame(s[s.length - 1], between);
    }
    for (let i = 0; i < 30; i++) frame(strokes[strokes.length - 1][strokes[strokes.length - 1].length - 1], between);
    await W.chain;
  };
  const line = (a, b, n = 30) => Array.from({ length: n }, (_, i) => [a[0] + (b[0] - a[0]) * i / (n - 1), a[1] + (b[1] - a[1]) * i / (n - 1)]);
  const circle = (cx, cy, rx, ry, n = 40) => Array.from({ length: n }, (_, i) => {
    const t = ((-90 + 360 * i / (n - 1)) * Math.PI) / 180;
    return [cx + rx * Math.cos(t), cy + ry * Math.sin(t)];
  });
  const out = [];
  const x = 400 * H / 720;
  await write([line([x, TOP], [x, BASE]), line([x, TOP], [x + 80, TOP]), line([x, (TOP + BASE) / 2], [x + 60, (TOP + BASE) / 2])]);
  out.push(["1. F written with V-sign lifts", W.text, "F"]);
  for (let i = 0; i < 40; i++) frame([x + 200, MID], "palm");
  await W.chain;
  out.push(["2. open palm held", W.text, "F "]);
  for (let i = 0; i < 40; i++) frame([x + 200, MID], "palm");
  await W.chain;
  out.push(["2b. palm again: only one space", W.text, "F "]);
  await write([circle(x + 300, (TOP + BASE) / 2, 70, (BASE - TOP) / 2)], "fist");
  out.push(["3. O with fist lifts (fist must not delete)", W.text, "F O"]);
  for (let i = 0; i < 60; i++) frame([x + 300, MID], "thumb");
  await W.chain;
  out.push(["4. thumb out held: delete", W.text, "F "]);
  for (let i = 0; i < 40; i++) frame([x + 300, MID], "pinky");
  await write([circle(x + 300, (TOP + BASE) / 2, 70, (BASE - TOP) / 2)], "fist");
  out.push(["5. little finger (capitals only: ignored), then O", W.text, "F O"]);
  // small letters on: the little finger switches CAPITALS
  W.capitalsOnly = false; W.caps = false;
  for (let i = 0; i < 40; i++) frame([x + 300, MID], "pinky");
  out.push(["6. small letters on, little finger held: CAPITALS on", String(W.caps), "true"]);
  const result = out.map(([name, got, want]) => ({ name, got, want, ok: got === want }));
  // put the user's state back
  Object.assign(W, { capitalsOnly: saved.capitalsOnly, caps: saved.caps });
  W.resetLetter();
  W.queue(() => { W.text = saved.text; W.lastGuesses = []; W.changed(); });
  await W.chain;
  A.pause(false);
  return { passed: result.every((r) => r.ok), result, gestures: [...seen].sort() };
}
