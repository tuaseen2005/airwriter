"""
AirWriter.exe - the desktop app around air_writer.py.

    - one copy at a time (a second start just brings the open window to the front: two copies
      would fight over the webcam)
    - everything the app prints goes to logs\\airwriter.log (an exe has no console)
    - checks its model files before starting, and explains clearly what is missing
    - if anything fatal happens: the error is saved to logs\\crash_<time>.txt and shown in a message
      box, instead of the window just vanishing
    - AirWriter.exe --selftest  checks every part without a window and writes logs\\selftest.txt

Run it from source with:  python app.py   (same options as air_writer.py)
"""
import ctypes
import faulthandler
import os
import sys
import time
import traceback

from paths import APP_DIR, FROZEN

LOG_DIR = APP_DIR / "logs"
TITLE = "Air Writer"
_mutex = None          # kept alive for the whole run
_log_file = None


def setup_logging():
    """Send print() and errors to logs\\airwriter.log (kept under ~1 MB)."""
    global _log_file
    try:
        LOG_DIR.mkdir(exist_ok=True)
        path = LOG_DIR / "airwriter.log"
        if path.exists() and path.stat().st_size > 1_000_000:
            path.replace(LOG_DIR / "airwriter.old.log")
        _log_file = open(path, "a", encoding="utf-8", buffering=1)
    except OSError:
        return                                         # read-only folder: run without a log
    _log_file.write(f"\n===== Air Writer started {time.strftime('%Y-%m-%d %H:%M:%S')} "
                    f"({'exe' if FROZEN else 'python'}) args={sys.argv[1:]} =====\n")
    if FROZEN or sys.stdout is None:
        sys.stdout = sys.stderr = _log_file
        try:                                           # native libraries write to the real stderr
            os.dup2(_log_file.fileno(), 2)
        except OSError:
            pass
    try:
        faulthandler.enable(file=_log_file)            # even a hard crash leaves a trace in the log
    except Exception:
        pass


def message(text, error=True):
    print(("ERROR: " if error else "") + text, flush=True)
    if os.environ.get("AIRWRITER_NO_DIALOG"):          # tests: no dialogs to click away
        return
    try:
        flags = (0x10 if error else 0x40) | 0x40000    # error/info icon, always on top
        ctypes.windll.user32.MessageBoxW(None, text, TITLE, flags)
    except Exception:
        pass


def single_instance():
    """True if no other Air Writer is running. Otherwise bring that window forward."""
    global _mutex
    try:
        k32, user32 = ctypes.windll.kernel32, ctypes.windll.user32
        k32.CreateMutexW.restype = ctypes.c_void_p
        _mutex = k32.CreateMutexW(None, False, "Local\\AirWriter.SingleInstance")
        if k32.GetLastError() != 183:                  # ERROR_ALREADY_EXISTS
            return True
        user32.FindWindowW.restype = ctypes.c_void_p
        hwnd = user32.FindWindowW(None, TITLE)
        if hwnd:
            user32.ShowWindow(ctypes.c_void_p(hwnd), 9)          # SW_RESTORE
            user32.SetForegroundWindow(ctypes.c_void_p(hwnd))
        print("Air Writer is already running - brought it to the front.", flush=True)
        return False
    except Exception:
        return True                                    # not Windows / no ctypes: just run


def check_files():
    """A clear message instead of a crash when a needed file is missing."""
    need = {APP_DIR / "models" / "hand_landmarker.task": "the hand tracking model",
            APP_DIR / "models" / "letters_cnn.pt": "the letter-reading network"}
    missing = [f"  models\\{p.name}  ({what})" for p, what in need.items()
               if not p.exists() or p.stat().st_size < 100_000]
    if missing:
        message("Air Writer can't start because these files are missing or damaged:\n\n"
                + "\n".join(missing) + f"\n\nThey belong in:\n  {APP_DIR / 'models'}\n\n"
                "Copy the models folder back from your backup (AirWriter.zip).")
        return False
    return True


def crash_report(exc_text):
    path = None
    try:
        LOG_DIR.mkdir(exist_ok=True)
        path = LOG_DIR / time.strftime("crash_%Y%m%d_%H%M%S.txt")
        path.write_text(exc_text, encoding="utf-8")
    except OSError:
        pass
    print("FATAL:\n" + exc_text, flush=True)
    last = exc_text.strip().splitlines()[-1] if exc_text.strip() else "unknown error"
    message("Air Writer had to stop because of an unexpected error:\n\n" + last[:300]
            + "\n\nAnything you had written was saved to texts\\last_session.txt."
            + (f"\nDetails: {path}" if path else ""))


# --------------------------------------------------------------------------- #
# self-test: every part, without a window
# --------------------------------------------------------------------------- #
def selftest():
    import json
    import numpy as np
    results, ok_all = [], True

    def check(name, fn):
        nonlocal ok_all
        t = time.perf_counter()
        try:
            detail = fn() or ""
            results.append(f"PASS  {name:28s} {detail}  ({(time.perf_counter() - t) * 1000:.0f} ms)")
        except Exception as e:
            ok_all = False
            results.append(f"FAIL  {name:28s} {e!r}")
            print(traceback.format_exc(), flush=True)

    state = {}

    def libs():
        import cv2, mediapipe, torch, PIL  # noqa: E401
        return f"opencv {cv2.__version__}, mediapipe {mediapipe.__version__}, torch {torch.__version__}, pillow {PIL.__version__}"

    def reader():
        from letter_model import LetterReader
        state["reader"] = LetterReader()
        return "models\\letters_cnn.pt loaded"

    def reading():
        path = APP_DIR / "text_strokes" / "practice_from_drawings.jsonl"
        recs = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    if r.get("label"):
                        recs.append(r)
                except ValueError:
                    pass
        if not recs:                                  # no samples: a drawn L and T
            recs = [{"label": "L", "strokes": [[[0, 0], [0, 100], [60, 100]]]},
                    {"label": "T", "strokes": [[[0, 0], [80, 0]], [[40, 0], [40, 110]]]}]
        right = sum(state["reader"].read_letter(r["strokes"], True, capitals_only=True)[0][0] == r["label"].upper()
                    for r in recs)
        if right < 0.85 * len(recs):
            raise AssertionError(f"only {right}/{len(recs)} letters read right")
        return f"{right}/{len(recs)} sample letters read right"

    def tracker():
        from air_writer import TwoHandTracker
        tr = TwoHandTracker(num_hands=1, with_z=True)
        hands = tr.detect(np.zeros((720, 1280, 3), np.uint8))
        tr.close()
        return f"hand model loaded, blank picture -> {len(hands)} hands"

    def screen():
        import types
        import hud
        from air_writer import Writer
        wr = Writer(types.SimpleNamespace(practice=False, camera=0, mouse=True, width=1280, height=720,
                                          small_letters=False))
        wr.w, wr.h = 1280, 720
        wr.text, wr.camera_state = "SELF TEST", "missing"
        img = wr.render(None, None, (640, 400))
        wr.toggle_practice()
        img2 = wr.render(np.zeros((720, 1280, 3), np.uint8), None, None)
        f = hud.font(20)
        name = getattr(f, "path", "built-in")
        if img.shape != (720, 1280, 3) or img2.shape != img.shape:
            raise AssertionError("wrong picture size")
        return f"rendered; font {os.path.basename(str(name))}"

    def writable():
        for folder in ("text_strokes", "texts", "logs"):
            d = APP_DIR / folder
            d.mkdir(exist_ok=True)
            probe = d / ".write_test"
            probe.write_text("ok")
            probe.unlink()
        return "text_strokes, texts, logs"

    def camera():
        import cv2
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        try:
            if not cap.isOpened():
                return "no camera found (the app will show a message and retry; not an error)"
            ok, frame = cap.read()
            return f"camera 0 gives {frame.shape[1]}x{frame.shape[0]}" if ok else \
                "camera 0 opened but sent no picture (in use by another app?)"
        finally:
            cap.release()

    for name, fn in (("libraries", libs), ("letter network", reader), ("letter reading", reading),
                     ("hand tracker", tracker), ("screen drawing", screen), ("data folders writable", writable),
                     ("camera (information only)", camera)):
        if name == "letter reading" and "reader" not in state:
            continue
        check(name, fn)
    report = f"Air Writer self-test {time.strftime('%Y-%m-%d %H:%M:%S')} ({'exe' if FROZEN else 'python'})\n" \
             f"folder: {APP_DIR}\n\n" + "\n".join(results) + f"\n\nRESULT: {'ALL PASSED' if ok_all else 'FAILED'}\n"
    print(report, flush=True)
    try:
        LOG_DIR.mkdir(exist_ok=True)
        (LOG_DIR / "selftest.txt").write_text(report, encoding="utf-8")
    except OSError:
        pass
    return 0 if ok_all else 1


def main():
    setup_logging()
    try:
        if "--selftest" in sys.argv:
            return selftest()
        if not single_instance():
            return 0
        if not check_files():
            return 2
        import air_writer
        air_writer.main()
        return 0
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 0
    except KeyboardInterrupt:
        return 0
    except BaseException:
        crash_report(traceback.format_exc())
        return 1
    finally:
        print(f"===== Air Writer closed {time.strftime('%H:%M:%S')} =====", flush=True)


if __name__ == "__main__":
    sys.exit(main())
