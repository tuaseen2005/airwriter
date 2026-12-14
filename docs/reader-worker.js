// Reads letters in the background, so the camera picture never pauses while a letter is read.
import { loadNet, readLetter, renderStrokes } from "./letters.js";

(async () => {
  try {
    await loadNet("letters.bin", (got, total) => postMessage({ progress: [got, total] }));
    renderStrokes([[[0, 0], [10, 10]]]);          // fails here if this browser can't draw in a worker
    postMessage({ ready: true });
  } catch (e) {
    postMessage({ failed: String((e && e.message) || e) });
  }
})();

onmessage = (e) => {
  const { id, strokes, caps, capitalsOnly } = e.data;
  try {
    postMessage({ id, guesses: readLetter(strokes, caps, { capitalsOnly }) });
  } catch (err) {
    postMessage({ id, error: String((err && err.message) || err) });
  }
};
