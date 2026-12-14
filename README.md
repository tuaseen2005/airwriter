# Air Writer ✋✍️

Write text in the air with one finger. The camera follows your hand, and a small neural network
reads each letter as you write it.

**Try it in your browser (phones, tablets, computers): https://tuaseen2005.github.io/airwriter/**
· **Windows app: [download from Releases](https://github.com/tuaseen2005/airwriter/releases/latest)**

![Air Writer: letters written in the air appear as text at the top of the screen](guide/screenshot.png)

**New to the project? Read [GUIDE.md](GUIDE.md):** how it all works, step by step, from the very
basics to the advanced parts.

Air Writer comes in two versions that share the same gestures, timings and letter network:

| Version | Where | Runs on |
|---|---|---|
| Browser version | [`docs/`](docs/) | Any device with a browser; nothing to install. The camera picture never leaves the device. |
| Windows app | the Python files in this folder | Windows, with a webcam (or the mouse). Can be built into `AirWriter.exe`. |

## What is where

```
airwriter/
├── docs/                       browser version (GitHub Pages publishes this folder)
│   ├── index.html              the page: heads-up display, buttons, menus
│   ├── app.js                  camera, hand tracking, gestures, pen, display
│   ├── letters.js              the letter reader (same network as the Windows app)
│   ├── reader-worker.js        runs the reader in the background
│   ├── letters.bin             the network's weights (made by export_web.py)
│   ├── hand_landmarker.task    MediaPipe hand model
│   └── test/                   checks: reading vs. the Windows app, gestures, camera
├── GUIDE.md                    how the whole project works, step by step
├── guide/                      pictures for this README and GUIDE.md
├── app.py                      Windows app: start-up, error handling, logs, self-test
├── air_writer.py               the writer: webcam loop, gestures, pen, practice mode
├── hud.py                      the heads-up display
├── hand_common.py              hand model download, hand skeleton, drawing helpers
├── letter_model.py             the letter network; strokes -> 28x28 picture
├── multi_writer.py             Multi Writer: several people at once
├── train_letters.py            train the network from scratch on EMNIST
├── finetune_letters.py         teach it your own writing
├── export_web.py               copy the network into docs/ for the browser version
├── web_server.py               try the browser version on this computer
├── make_icon.py                draws the app icon
├── models/                     letters_cnn.pt (in use), letters_cnn_base.pt (EMNIST only)
├── text_strokes/               practice letters (see its README)
├── setup.bat  write.bat  multi.bat  build_app.bat
├── make_shortcuts.ps1          Desktop / Start menu shortcuts for AirWriter.exe
├── publish_github.ps1          uploads this project to GitHub
├── requirements.txt
├── AirWriter.code-workspace    open the project in VS Code (run setups included)
└── LICENSE                     MIT
```

## Browser version

Open https://tuaseen2005.github.io/airwriter/ and tap **START CAMERA** (or **WRITE BY TOUCH** to
write with a finger on the screen or with the mouse). It reads letters exactly like the Windows app:
checked on 160 saved letters. Phones need an **https** address for the camera, which GitHub Pages gives.

To try it on this computer: `.\.venv\Scripts\python.exe web_server.py`, then open http://localhost:8765.

## Windows app

### Setting up

Install Python 3.12 from python.org, then double-click `setup.bat` once. It creates the `.venv`
folder and installs the libraries (about 1 GB, a few minutes). After that, double-click `write.bat`.
The trained network and the practice letters are already in `models\` and `text_strokes\`, so
nothing needs training. The MediaPipe hand model is downloaded by itself on the first start.

```powershell
.\.venv\Scripts\python.exe app.py                     # or double-click write.bat
.\.venv\Scripts\python.exe app.py --practice          # start in practice mode
.\.venv\Scripts\python.exe app.py --small-letters     # small letters as well as capitals
.\.venv\Scripts\python.exe app.py --mouse             # no webcam: write with the mouse
.\.venv\Scripts\python.exe app.py --camera 1          # use another webcam
.\.venv\Scripts\python.exe app.py --selftest          # check every part, report in logs\selftest.txt
```

### AirWriter.exe

**Ready-made:** download the zip from [Releases](https://github.com/tuaseen2005/airwriter/releases/latest),
extract it and double-click `AirWriter.exe` (Windows 10/11, 64-bit; nothing else to install).

**Build it yourself:** `build_app.bat` builds a standalone `AirWriter.exe` that needs no Python (`pip install pyinstaller`
once). `make_shortcuts.ps1` then puts an *Air Writer* shortcut on the Desktop and in the Start menu.
The exe uses the same `models\`, `text_strokes\` and `texts\` folders, so fine-tuning updates it too.

It is built not to crash:

- **Camera trouble** (no webcam, unplugged, used by another app): the window keeps running, shows a
  red CAMERA message and reconnects by itself. You can write with the mouse meanwhile.
- **Only one copy runs at a time**: opening it again brings the open window to the front.
- **Errors** are recovered from and written to `logs\airwriter.log`; if something stops the app you
  get a message and `logs\crash_<time>.txt`.
- **Your text is never lost**: on closing it is saved to `texts\last_session.txt`; **S** saves a dated copy.
- **Missing files**: if `models\` is missing or damaged, a message says exactly what to restore.

## Gestures (one hand)

| Hand | What it does |
|---|---|
| Index finger up (only) | Pen down: write with your fingertip |
| Fold the index finger (two fingers up, or a fist) | Pen up |
| Open palm, hold ~1 s | Space (once after each letter, so a relaxed open hand can't stack spaces) |
| Fist with the thumb sticking out, hold ~1 s | Delete (the unfinished letter, or the last letter); keep holding to delete more |
| Little finger up (only), hold ~1 s | CAPITALS on/off, like Caps Lock; only with `--small-letters` |

Lift the pen and wait about 1 second: the letter is read and added to the text. A letter can have
several strokes (t, i, x, E, k): put the pen down again before the second runs out.

- **Capital letters only (default):** the network only considers capital-letter shapes. With
  `--small-letters`, the CAPS setting decides the case, and for i/l a line with a dot is "i".
- **Keys:** **Space**, **Backspace**, **Enter** new line, **Tab** CAPS on/off, **1/2/3** swap the last
  letter for the network's 1st/2nd/3rd guess, **P** practice mode, **S** save the text to `texts\`,
  **C** clear, **M** mirror, **F** full screen, **H** help, **Esc** quit.
- **Tips:** write one letter at a time, fairly big; letters about as tall as the gap between the top
  line and the baseline read best.

The browser version has the same gestures, plus on-screen SPACE / DELETE / COPY / MENU buttons.

## Make it read YOUR writing (practice + fine-tune)

1. Press **P** in Air Writer (or start it with `--practice`). It shows a letter: write it, wait for it
   to be read, and the next one comes. Thumb-out (or Backspace) removes the last one so you can redo
   it, and an open palm (or Space) skips a letter. Two or three rounds of the alphabet (about 10–15
   minutes) is a good start.
2. Run `.\.venv\Scripts\python.exe finetune_letters.py` (about 2–3 minutes). It shows how much better
   it reads letters of yours that it hasn't seen, then saves the new model. It always starts from
   `models\letters_cnn_base.pt` and uses all your practice so far.
3. Run `.\.venv\Scripts\python.exe export_web.py` so the browser version gets the new network too,
   then `publish_github.ps1` to put it online.

Practice letters are kept in `text_strokes\practice.jsonl`. Every letter written is also added to
`text_strokes\letters.jsonl` on your PC; that file is never uploaded, since it records everything you write.

**How it reads letters:** `letter_model.py` is a small convolutional network trained by
`train_letters.py` on EMNIST "balanced" (handwritten letters from NIST). Your strokes are drawn into
a 28×28 picture the same way EMNIST pictures were made. EMNIST treats look-alike pairs like c/C or
s/S as one letter, so the app adds up a letter's small and capital forms and your CAPS setting picks
the case. Training from scratch needs
`data\emnist\gzip.zip` from https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip.

## Multi Writer (several people at once, Windows)

```powershell
.\.venv\Scripts\python.exe multi_writer.py               # up to 3 people (or multi.bat)
.\.venv\Scripts\python.exe multi_writer.py --people 2    # 1-4 people
.\.venv\Scripts\python.exe multi_writer.py --sections    # no body tracking, one screen column each
```

Multi Writer uses **two hands per person**: one hand's index fingertip is the pen, and the other hand
controls it.

| Control hand | What it does |
|---|---|
| Pinch (thumb + index) and hold | Pen down |
| Open palm, hold | Space |
| Two fingers up, hold | Delete |

The hand you pinch with becomes your control hand by itself, so left-handers need no setting. Each
person gets a colour (P1, P2, P3) and their own line of text. A body tracker (MediaPipe Pose,
downloaded on first start) works out whose hand is whose: stand back so your head and shoulders are
in view. Keys: **S** save everyone's text, **C** clear, **M** mirror, **H** help, **Esc** quit.

## Updating GitHub

```powershell
powershell -ExecutionPolicy Bypass -File publish_github.ps1 -Message "Say what changed"
```

This uploads the project to https://github.com/tuaseen2005/airwriter as one commit, and GitHub Pages
republishes the browser version from `docs/`. It needs the GitHub command-line tool signed in once.
Not uploaded (see `.gitignore`): `.venv`, `AirWriter.exe` and `_internal` (build output), `logs\`,
`texts\` and `text_strokes\letters*.jsonl` (what you wrote), and the MediaPipe `.task` models in
`models\` (downloaded automatically). Extra rules for your own PC can go in `.localignore`.

## License

[MIT](LICENSE): free to use, change and share, keeping the copyright notice. By Tuaseen Builds.
