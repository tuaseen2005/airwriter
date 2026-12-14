# Air Writer, explained step by step

A step-by-step walk through the whole project, from the very basics to the advanced parts. Try the app at https://tuaseen2005.github.io/airwriter/ and see [README.md](README.md) for setup.

## The big picture

Air Writer turns a fingertip moving in front of a camera into typed text: a hand tracker finds the finger, the app draws its path as ink, and a small neural network reads each finished letter. It comes in two versions with the same gestures, timings and network: a Windows app written in Python, and a browser version written in JavaScript that runs on phones.

Every letter makes the same journey:

1. **The camera takes a picture** about 20 to 30 times a second.
2. **MediaPipe finds the hand** in that picture and returns 21 points: the wrist and four joints on each finger.
3. **The gesture is worked out** from which fingers are straight: index finger alone means the pen is down.
4. **The pen draws** the fingertip's path as a stroke while the index finger stays up.
5. **The letter is finished** when the pen has been up for 1 second.
6. **The strokes become a picture**: drawn into a 28 by 28 pixel image, the same way the training letters were made.
7. **The network reads the picture** and gives a probability for each letter, for example K 93%, R 4%.
8. **The best letter is added to the text**, and the screen shows it with a short decoding animation.

![How one letter is read, and where the network comes from](guide/pipeline.png)

On the left, what happens to every letter while you write; on the right, how the network was trained beforehand. The app only loads the finished result.

The guide follows that journey. Steps 1 to 5 cover the basics, steps 6 to 8 the network and how it learns, and steps 9 to 12 the advanced parts: robustness, several writers, the browser version and publishing.

## Step 1: The tools and the folder

The Windows app is Python 3.12 plus four libraries; the browser version needs no install and loads its one library from the web.

| Tool | What Air Writer uses it for |
| --- | --- |
| Python 3.12 | The language of the Windows app |
| OpenCV | Opening the webcam, drawing on pictures, showing the window |
| MediaPipe (Google) | Finding the hand and its 21 points in each picture |
| PyTorch | Building, training and running the letter network |
| NumPy | Fast maths on lists of points and pixels |
| JavaScript + HTML | The browser version: the page, the camera and a hand-written copy of the network |
| PyInstaller | Packing the Python app into `AirWriter.exe` |

The project folder keeps one job per file:

- **Running the app:** `app.py` starts everything; `air_writer.py` is the writer; `hud.py` draws the screen; `hand_common.py` holds small hand helpers.
- **Reading letters:** `letter_model.py` holds the network and turns strokes into pictures; `train_letters.py` and `finetune_letters.py` teach it.
- **Data:** `models/` holds the trained network (`letters_cnn.pt`); `text_strokes/` holds the practice letters as lines of JSON.
- **Browser version:** everything in `docs/`.
- **Helpers:** `setup.bat` installs the libraries, `write.bat` starts the app, `build_app.bat` builds the exe, `publish_github.ps1` uploads to GitHub.

To run it from scratch: install Python 3.12, double-click `setup.bat` once (about 1 GB, a few minutes), then double-click `write.bat`.

## Step 2: Seeing the hand

The app never looks at pixels itself: MediaPipe's hand model turns each camera picture into 21 numbered points, and everything after that is geometry on those points.

**The camera.** A video is a fast series of still pictures (frames). The `Camera` class in `air_writer.py` reads them on its own thread, a second line of work running beside the main one. It keeps only the newest picture, so a slow or frozen camera can never freeze the window. If no picture arrives for about a second, it reconnects by itself.

**Mirroring.** The picture is flipped left to right (`cv2.flip`) before anything else. That makes the screen act like a mirror: move your hand right and the pen moves right. **M** turns it off.

**The hand model.** `HandLandmarker` from MediaPipe runs in VIDEO mode, which uses the previous frame to find the hand faster. Air Writer asks for one hand, and accepts it only when the model is at least 60% sure. Each point comes back as x and y between 0 and 1, so the app multiplies by the picture's width and height to get pixels. There is also a z value: how far the point is towards or away from the camera.

**The 21 points.** Point 0 is the wrist. Each finger has four points from knuckle to tip; the ones that matter most are:

| Finger | Middle joint | Tip |
| --- | --- | --- |
| Thumb | 3 | 4 |
| Index | 6 | 8 |
| Middle | 10 | 12 |
| Ring | 14 | 16 |
| Little | 18 | 20 |

The index fingertip, point 8, is the pen. Point 9, the base of the middle finger, is used with the wrist to measure how big the hand looks, so the rules in the next step work near the camera and far from it.

The model file is `hand_landmarker.task` (about 7.5 MB). `hand_common.py` downloads it the first time the app starts.

## Step 3: Gestures

A gesture is decided by one simple test per finger, "is it straight?", plus a few timing rules so that a hand passing through a shape by accident does nothing.

**Is a finger up?** A finger counts as straight when its tip is clearly farther from the wrist than its middle joint: at least 1.12 times as far. Because both distances grow and shrink together, the test works at any distance from the camera. The distances use x, y and z, so a finger pointing at the camera still counts.

**From fingers to a gesture** (function `one_hand_gesture` in `air_writer.py`):

| Fingers | Gesture | What it does |
| --- | --- | --- |
| Index up, middle down | pen | Pen down: the fingertip writes |
| All four up (open palm) | space | Adds a space after holding |
| Little finger only | caps | CAPITALS on or off after holding (only with `--small-letters`) |
| None up, thumb sticking out | delete | Deletes after holding; keep holding to delete more |
| Anything else (fist, two fingers) | rest | Nothing: the pen is up |

**The thumb test.** A thumb counts as out when its tip is far from the base of the index finger (more than 0.75 of the hand's size) and pointing away from the wrist.

**Timing rules** (the constants at the top of `air_writer.py`):

- **Hold for 0.8 seconds** (`HOLD_TIME`): space, delete and caps fire only after being held still.
- **Ignore flickers**: a new gesture must last 0.15 seconds before it counts at all.
- **Wait after writing** (`AFTER_PEN_GAP`, 0.6 seconds): a hand opening right after a letter is not a space.
- **Wait between repeats** (`REPEAT_GAP`, 1 second): holding delete removes one letter per second, not one per frame.
- **One space per word gap**: after a space, another one only counts once a letter has been written.

**Hysteresis.** While the pen is down, the index finger only needs to be 1.04 times as long to stay "up". A finger relaxing slightly mid-letter does not break the stroke. Using a different threshold to switch on than to switch off is called hysteresis; it is the standard cure for flickering.

## Step 4: The pen

The pen collects fingertip positions into strokes, and a letter is all the strokes written before the pen rests for 1 second. The `Writer.update_pen` method in `air_writer.py` runs once per frame and does four things.

1. **Put the pen down carefully.** The "pen" gesture must appear in 2 frames in a row, so one wrong frame cannot start a line.
2. **Lift it carefully.** The finger must stay folded for 0.15 seconds (`LIFT_TIME`) before the stroke ends. A finger that wobbles for one frame does not cut the letter in two.
3. **Smooth the line.** Hand tracking jitters by a few pixels. Each new point is mixed half and half with the previous smoothed point (an exponential moving average). A point is only stored when it has moved at least 1.5 pixels.
4. **Decide when the letter is done.** When the pen has been up for 1 second (`COMMIT_DELAY`), all strokes so far are sent to the reader. Putting the pen down again sooner adds another stroke to the same letter: that is how t, x, E or k get their second line.

Before reading, `Writer.commit` throws out marks that cannot be a letter:

- **Too small** (under 6% of the picture's height): ignored, unless it sits just above the last letter. Then it is that letter's late dot, and an "l" becomes "i" or "j".
- **Too wide** (more than 2.2 times wider than tall): probably several letters joined up. The app asks you to write one at a time.

A quick tap with no movement is kept as a single point, so the dot of an i survives. The mouse works the same way: holding the left button is "pen down".

The three writing lines on screen sit at fixed heights: 34%, 54.5% and 75% of the picture. They only guide the size of your letters: about the height between the top line and the baseline reads best.

## Step 5: Reading a letter

The network was trained on photos of letters written with a real pen, so the app's main trick is to make air strokes look exactly like those photos before asking it anything. All of this is in `letter_model.py`.

**1. Clean the strokes** (`clean_strokes`). Points are re-spaced evenly along the line, 48 steps across the letter, then each is averaged with its neighbours. This removes tracking jitter, which would otherwise look like shaky ink.

**2. Draw a 28 by 28 picture** (`render_strokes`), copying how the EMNIST training pictures were made:

- The letter is scaled so its longer side fills 24 pixels, keeping its shape, and centred with a 2 pixel border.
- It is drawn 4 times bigger first (112 by 112) with a pen 8.5% as thick as the letter, then shrunk. Drawing big and shrinking gives smooth edges.
- A blur softens the ink like real pen strokes, and the brightest pixel is set to 1. White ink on black, values from 0 to 1.

**3. Ask four times.** The same letter is drawn four ways: as written, with 5% cut off the start of each stroke, with 5% cut off the end, and with both. Air strokes often have a small hook where the finger arrived or left. The four answers are averaged, so one hook cannot decide the result. Closed shapes such as O are never cut, because that would open them.

**4. Turn the network's answer into a letter** (`read_letter`).

- The network knows 37 letter classes, not 52. EMNIST merges letters whose small and capital forms look alike, such as C and c, or O and o, into one class.
- The probabilities of a letter's capital and small forms are added together, because "a" and "A" count as the same letter.
- In capitals-only mode, the small-letter shapes are dropped and the rest are rescaled to add up to 100%.
- **The case comes from your CAPS setting**, not from the picture: CAPITALS on gives "K", off gives "k".
- **One special fix.** EMNIST files a plain upright line under L. So when the network says L but the strokes form a thin, nearly vertical line, the app reads I instead. With small letters, that line becomes "i" if it has a dot and "l" if not.

The top 3 answers are kept: keys **1**, **2** and **3** swap the last letter for the second or third guess.

## Step 6: The neural network

The reader is a small convolutional neural network (CNN) of about 590,000 numbers. It was trained on the EMNIST collection of handwritten letters, plus copies of them redrawn to look like air writing.

**What a CNN does.** A convolution slides a small 3 by 3 pixel window over the picture and asks "does this patch look like an edge, a curve, a corner?". Early layers find simple strokes; later layers combine them into parts of letters. Every so often the picture is halved in size (max pooling), so later layers see more of the letter at once.

**The layers** (class `LetterNet` in `letter_model.py`):

1. **Block 1:** two 3 by 3 convolutions with 32 filters each, then halve: 28 by 28 becomes 14 by 14.
2. **Block 2:** two convolutions with 64 filters, then halve: 14 by 14 becomes 7 by 7.
3. **Block 3:** two convolutions with 128 filters, then halve: 7 by 7 becomes 3 by 3.
4. **Head:** the 3 x 3 x 128 = 1,152 numbers are flattened, passed through 256 neurons, then out to 37 scores, one per letter class.

After each convolution come **batch normalisation**, which keeps the numbers in a steady range so training is stable, and **ReLU**, which sets negative values to zero. **Dropout** (30%) switches off random neurons during training so the network cannot memorise. At the end, **softmax** turns the 37 scores into probabilities that add up to 100%.

**Training** (`train_letters.py`):

- **Data:** EMNIST "balanced", the letter part only. It is a public set of handwritten letters from NIST, 28 by 28 pixels each.
- **Air-style copies:** every EMNIST letter is also thinned to its skeleton and redrawn with an even pen. Real pens vary in thickness; a fingertip in the air does not. Training on both teaches the network to read either.
- **Random changes (augmentation):** each picture is tilted up to 12 degrees, resized to 80 to 110%, stretched, slanted, shifted, and sometimes made thicker or thinner. The network never sees exactly the same picture twice, so it learns the shape of a letter rather than the pixels.
- **Learning:** the AdamW optimiser adjusts the 590,000 numbers to lower the cross-entropy loss, a measure of how wrong the guesses are. 10 passes over the data (epochs), 256 pictures at a time.

The trained numbers are saved as `models/letters_cnn_base.pt` (EMNIST only) and copied to `models/letters_cnn.pt`, the file the app loads. The app's self-test reads 74 out of 74 saved sample letters correctly. Training from scratch needs the EMNIST download (`data\emnist\gzip.zip`).

## Step 7: Teaching it your writing

Fine-tuning takes the EMNIST-trained network and trains it a little more on letters you wrote in the air, so it learns your style without forgetting everyone else's. It is two parts: practice mode collects the letters, and `finetune_letters.py` does the training.

**Practice mode** (key **P**, or start with `--practice`):

- The app shows a letter from a shuffled alphabet (capitals only, unless you started with `--small-letters`).
- You write it; the app reads it, says whether it read it right, and saves your strokes with the right answer (the label) in `text_strokes/practice.jsonl`.
- Thumb out (or Backspace) removes the last one so you can redo it; an open palm (or Space) skips a letter.
- Two or three rounds of the alphabet, about 100 to 150 letters, is a good start.

**Fine-tuning** (`python finetune_letters.py`, about 2 to 3 minutes):

1. **Load your letters** from every `practice*.jsonl` file, skipping tiny marks and anything that looks like more than one letter.
2. **Make 40 copies of each** per round, each slightly different: turned up to 8 degrees, slanted, stretched 85 to 115%, with a gentle wobble, the ends sometimes cut, and a thicker or thinner pen.
3. **Mix in EMNIST:** one EMNIST letter for every copy of yours. Without this the network would forget how other people write, a problem known as catastrophic forgetting.
4. **Train for 8 rounds** starting from `letters_cnn_base.pt`, at a gentle learning rate that slowly falls to zero.
5. **Measure honestly:** it first hides 1 in 5 of your letters, trains on the rest, and compares the old and new network on the hidden ones. Testing on letters the network never trained on is the only fair test.
6. **Save:** it then trains on all your letters and writes `models/letters_cnn.pt`. Restart the app to use it.

Because it always starts from the EMNIST-only model, you can practise more and run it again at any time; nothing builds up wrongly. To undo it, copy `letters_cnn_base.pt` over `letters_cnn.pt`. Run `export_web.py` afterwards so the browser version gets the new network too (Step 11).

## Step 8: The screen

The heads-up display (`hud.py`) draws a computer-terminal look over the camera picture, and its main design rule is that anything expensive is drawn once and reused, so the camera keeps its full frame rate.

**What is on screen:**

- **The camera picture**, darkened and tinted blue, with scan lines, a faint grid and a vignette (darker corners).
- **The writing zone**: the three writing lines with CAP HEIGHT and BASELINE labels, and corner brackets.
- **The OUTPUT panel** at the top: your text, large, in a monospace font with a glow. Each new letter "decodes": it flickers through random symbols for a moment before settling.
- **Your strokes** glowing like neon, and a targeting reticle on your fingertip.
- **An orange ring** saying ANALYZING while a letter is being read, and a filling arc while a space or delete gesture is held.
- **Status readouts** at the bottom right (PEN, GESTURE, MODE, CASE) and a scrolling log at the bottom left.

**How it stays fast:**

- **The fixed layers are made once.** The vignette and scan lines are one precomputed mask that is multiplied into each picture. The grid and labels are another layer that is added. They are rebuilt only when the window size changes.
- **Text is made once per word.** OpenCV's own fonts are basic, so text is drawn with Pillow (PIL) in Consolas, glow included, and kept in a cache. The next frame reuses the finished image instead of drawing it again.
- **Darkening is local.** Panels darken only their own rectangle of the picture.

The watermark "Tuaseen Builds" sits at the bottom right. The browser version (Step 11) redraws this same look with HTML, CSS and a canvas.

## Step 9: Making it robust

A demo only has to work once; an app has to keep working when the camera is unplugged, the disk is full or something unexpected breaks. `app.py` wraps the writer with those protections, and `build_app.bat` packs it into `AirWriter.exe`.

| Problem | What the app does | Where |
| --- | --- | --- |
| No camera, unplugged, or in use by another app | Keeps running, shows a red CAMERA message, reconnects by itself; the mouse still writes | `Camera` thread in `air_writer.py` |
| Started twice | The second copy brings the first window to the front and quits: two copies would fight over the webcam | A Windows mutex (a named lock) in `app.py` |
| An error in one frame | That frame is skipped and the app carries on | The main loop in `air_writer.py` |
| A fatal error | The error goes to `logs\crash_<time>.txt` and a message box explains it, instead of the window vanishing | `crash_report` in `app.py` |
| No console in an exe | Everything printed goes to `logs\airwriter.log` | `app.py` |
| Missing or damaged model files | A message names the file to restore | `check_files` in `app.py` |
| Closing with unsaved text | The text is saved to `texts\last_session.txt` | `air_writer.py` |
| A crash while saving practice letters | The file is written to a temporary copy and then swapped in, so it is never half-written | `write_practice_lines` |

**The self-test.** `AirWriter.exe --selftest` (or `python app.py --selftest`) checks 7 things without opening a window: the libraries, loading the network, reading 74 sample letters, the hand tracker, screen drawing, that the data folders can be written, and the camera. It writes the result to `logs\selftest.txt`.

**Building the exe.** PyInstaller collects Python, the libraries and the code into `AirWriter.exe` plus an `_internal` folder, about 273 MB once zipped, so it runs on a PC without Python. One detail makes the exe and the scripts share data: `paths.py` sets `APP_DIR` to the exe's folder when running as an exe, and to the scripts' folder otherwise. Both use the same `models\`, `text_strokes\` and `texts\`, so fine-tuning with the scripts updates the exe too.

## Step 10: Multi Writer

Multi Writer (`multi_writer.py`) lets up to 4 people write at once, each on their own line of text, and its hard problem is not reading letters but deciding whose hand is whose.

**Reusing the writer.** Each person is a `Person`, built on Air Writer's `Writer` class. They inherit its pen, timing, space, delete and letter reading. All people share one copy of the network, so it is loaded once.

**Two hands per person.** One hand writes with its index fingertip; the other controls it:

| Control hand | What it does |
| --- | --- |
| Pinch (thumb and index together), held | Pen down |
| Open palm, held | Space |
| Two fingers up, held | Delete |

Whichever hand keeps pinching becomes the control hand, so left-handed people need no setting. If only one hand is visible, it falls back to "index finger up writes".

**Whose hand is whose.** A second MediaPipe model, the pose landmarker, finds each person's body: shoulders, wrists and fingers. Each detected hand is given to the person whose wrist it sits on. The midpoint between the shoulders marks where a person is, and the shoulder width says how big they look. Stand back so heads and shoulders are in view, and don't cross arms with a neighbour. A grey hand could not be matched.

**A simpler fallback.** `--sections` skips body tracking and splits the screen into one column per person. It runs faster, but everyone must stay in their own column.

More hands cost more time, so Multi Writer runs at a lower frame rate than Air Writer.

## Step 11: The browser version

The browser version (`docs/`) is a rewrite of the Windows app in JavaScript, built to give exactly the same answers: it reads all 160 test letters the same as the Python app. Phones cannot run Python or an exe, but every phone has a browser, a camera and enough speed.

**Hand tracking.** Google publishes the same hand model for browsers: MediaPipe Tasks Vision (version 1.2.3), loaded from the jsDelivr CDN. It runs on the graphics chip (GPU) when it can, and on the processor otherwise, with the same settings as the Windows app.

**The network without PyTorch.** Instead of a large library, the network is written out by hand in `letters.js`: convolutions as loops, ReLU, max pooling and the two final layers.

- `export_web.py` saves the trained numbers as one plain binary file, `letters.bin`: 591,109 numbers, 2.36 MB.
- **Batch normalisation is folded away.** After training it is just a fixed multiply and add per channel, so it is merged into the convolution's own weights. Fewer steps, same answers.
- **Speed:** a first version took 421 ms per letter. Doing each 3 by 3 window's 9 multiplications in one tight loop brought it to about 165 ms.

**Matching the picture exactly.** Browsers draw lines with a canvas, which inks thinner than OpenCV. Three fixes make the 28 by 28 picture match:

- The line is drawn 1.8 times wider (`WIDTH_FIX`); measured, the browser drew 16% less ink without it.
- The blur and the shrink are done by hand, exactly like OpenCV: a Gaussian blur with the same strength, then averaging 4 by 4 blocks of pixels.
- Pixel positions are offset by half a pixel, as OpenCV does.

The average difference between the two pictures dropped from 0.032 to 0.002 on a 0 to 1 scale.

**Never freezing the camera.** Reading a letter takes about a sixth of a second. It runs in a **Web Worker**, a second thread in the browser, so hand tracking carries on meanwhile. Text changes go through a queue, so letters land in the order they were written. If workers are unavailable, reading falls back to the main thread.

**Browser details that mattered:**

- **New frames:** the page asks the browser to call it for each new camera frame (`requestVideoFrameCallback`), instead of guessing from the video's clock.
- **Coordinates:** the camera picture is scaled to fill the screen, so points are converted between video pixels and screen pixels. The writing lines are placed as fractions of the screen, as on Windows.
- **Comfort:** the text and settings are kept in the browser's storage, the screen is kept awake, and a manifest lets phones add it to the home screen like an app.
- **No camera:** WRITE BY TOUCH writes with a finger on the screen or the mouse.
- **Layout:** the display shrinks and rearranges for phones held upright or sideways.

**Proving it matches** (`docs/test/`):

- `export_web.py` saves 160 real letters with the Python app's answers in `parity.json`. `test.html` reads them in the browser and compares: the same best letter 160 out of 160 times, probabilities within 0.02.
- `gestures.js` replays seven gesture sequences and checks the text after each: write F, space, a second space ignored, O, delete, little finger ignored in capitals, CAPITALS switching.
- `camera.html` cuts the camera mid-use and checks that the app reconnects.

## Step 12: Publishing

The whole project lives in one public GitHub repository, [tuaseen2005/airwriter](https://github.com/tuaseen2005/airwriter), laid out exactly like the folder on the PC. GitHub Pages turns its `docs/` folder into the live site, [tuaseen2005.github.io/airwriter](https://tuaseen2005.github.io/airwriter/).

**Why not just send the file?** A phone needs a web address to open the browser version, and browsers allow the camera only on secure (https) addresses or on the computer itself (localhost). GitHub Pages gives a free https address.

**What gets uploaded.** Everything in the folder except what `.gitignore` lists:

- the Python environment and build output (`.venv`, `AirWriter.exe`, `_internal`);
- what you wrote and the logs (`texts\`, `logs\`, and `text_strokes\letters*.jsonl`, the record of every letter written);
- the MediaPipe models in `models\`, which the app downloads by itself;
- anything listed in `.localignore`, for files that belong to your own PC only.

**How it is uploaded.** This PC has no git, so `publish_github.ps1` uses the GitHub command-line tool (`gh`) to talk to GitHub's API directly:

1. List every file not excluded by `.gitignore`.
2. Upload each file's contents (a blob).
3. Make a tree, GitHub's list of files and folders, from those blobs.
4. Make a commit pointing at the tree, with the previous commit as its parent, and move the `main` branch to it.
5. Make sure Pages publishes from `main`, folder `/docs`.

`-Message` gives each upload a description of what changed. Because each upload sends a complete tree, files deleted on the PC disappear from GitHub too. The repository's About box carries a description, the site link and topic tags, and a public Projects board tracks what is done.

**Trying it locally first.** `web_server.py` serves `docs/` at http://localhost:8765. Browsers allow the camera there, so the full app can be tested before publishing.

## Where to go next

The best way to learn the project is to change one thing at a time and watch what happens. Here are exercises in rising difficulty:

1. **Timing:** change `COMMIT_DELAY` at the top of `air_writer.py` from 1.0 to 0.6 seconds. Writing gets faster but multi-stroke letters break. Why?
2. **Gestures:** print the result of `one_hand_gesture` every frame and make each hand shape on purpose. Which shapes flicker between two gestures?
3. **What the network sees:** save the output of `render_strokes` as a picture (OpenCV's `cv2.imwrite`, multiplied by 255) and compare it with an EMNIST letter.
4. **Practice and measure:** do two rounds of practice, run `finetune_letters.py`, and note the before and after scores it prints.
5. **Add a gesture:** make "index and little finger up" add a new line. You need a new rule in `one_hand_gesture` and an entry in `Writer.control`.
6. **Digits:** EMNIST also contains 0 to 9. Keep them in `train_letters.py`, retrain, and let the app read numbers: the class lists at the top of `letter_model.py` (`BALANCED`, `LETTER_IDX`) decide what the network learns.
7. **The browser version:** add the same gesture from exercise 5 to `docs/app.js`, then run `docs/test/gestures.js` to check nothing else broke.

After any change to the network, run `export_web.py` and open `docs/test/test.html` through `web_server.py`: the two versions should still agree.
