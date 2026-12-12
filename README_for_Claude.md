# Air-writing to text: build guide for Claude

This file is written for Claude (Claude Code, or a Claude chat with a shell).
It holds the standing rules for the project and the prompts that build it, one step at a time.

**For the human:**

1. Put this file at the root of the repo.
2. Optionally copy sections 1–4 into `CLAUDE.md` so Claude Code loads them in every session.
3. Start each session with: `Read README_for_Claude.md, check the progress log, then do Prompt <n>.`
   You can also say `continue with the next unchecked prompt`.
4. Read Claude's report at the end of each prompt and do the human checks it lists. Only then go on.

**For Claude, at the start of every session:**

1. Read sections 1–4 and the progress log (section 7).
2. Do only the prompt you were asked for. If you were asked for "the next one", that is the first unchecked prompt.
3. Work in small commits, run the tests and measure. Never report a result you did not run.
4. End with the report in section 4.4, then add an entry to the progress log.

The human-readable plan is the doc **Air-writing to text: project plan** (not included in this repository).
For implementation details this file is authoritative. If the two disagree, say so in your report.

---

## 1. Project brief

**Input:** a video of one person writing in the air with the index finger. Version 1 works on recorded files; a live webcam version comes later.
**Output:** the text that was written.

```
video frames
  -> MediaPipe Hand Landmarker (21 landmarks per frame, index fingertip = landmark 8)
  -> ink builder: gap filling, jump rejection, One Euro filter, pen gesture,
     pause-based word segmentation, normalization, resampling
  -> online recognizer: BiLSTM + CTC over ink points (Carbune et al. 2020)
  -> CTC beam search + word n-gram LM (pyctcdecode + KenLM), 10-best list
  -> optional LLM review of the 10-best list, with guardrails
  -> text
```

Air-writing has one problem that pen writing does not: there is no pen lift.
Version 1 marks pen-down with a hand gesture. Index finger extended means write; index finger curled back means hover (pen lifted).
Curling moves the fingertip toward the palm, so hover moves are tracked from the index knuckle instead (Prompt 4).
A later version trains the recognizer to work without the gesture ("connected mode").

## 2. Defaults and decisions for v1

Values marked TUNE are starting points. Keep them in `configs/default.yaml`, never hard-coded.

| Item | Default | Note |
| --- | --- | --- |
| Character set | a–z, space, apostrophe | CTC labels `["", " ", "a", …, "z", "'"]`: blank `""` at index 0, 29 outputs |
| Camera | 1280×720, at least 30 fps, 60 fps if available | Record the real frame rate, not the nominal one |
| Hand tracker | MediaPipe Hand Landmarker, Tasks API, `num_hands=2` | Pick the writing hand per frame (Prompt 1) |
| Pen gesture | WRITE = index extended; HOVER = index curled; PALM = all four fingers extended | Index bend from world landmarks, with hysteresis and a minimum hold of 80 ms (TUNE); hover tracked from the index knuckle (landmark 5) |
| Word boundary | Pen not in WRITE and tip speed below `v_pause` for at least 0.6 s (TUNE), or PALM | |
| Line boundary | PALM held at least 0.5 s, or hand absent for at least 1 s (TUNE) | |
| Coordinates | Writer view: flipped so writing reads left to right as the writer sees it; x right, y down | Raw camera coordinates are stored; the ink builder flips x unless the video is already mirrored |
| Ink units | Hand units: 1 = median distance wrist (0) to middle-finger MCP (9) | Stable across words; the bbox-height option is compared in Prompt 10 |
| Smoothing | One Euro filter, min_cutoff 1.0 Hz, beta 0.0, d_cutoff 1.0 Hz (TUNE) | Tune with the procedure in Prompt 3 |
| Model | 5 BiLSTM layers × 64 units, dropout 0.5, CTC | Per-point input `[dx, dy, dt, pen, stroke_start]` |
| Decoder | pyctcdecode + KenLM word 4-gram, beam 10–25, keep 10-best | Decode the current word only in live mode |
| LLM review | Off by default | Only at sentence end; guardrails in Prompt 14 |
| Metrics | CER and WER with jiwer, lowercase, collapsed spaces | Splits by writer, never by sample |

## 3. Verified facts and gotchas (checked on 2026-12-11)

These were checked by installing packages or reading the official pages. Trust them over memory.
Recheck anything version-specific with the installed package, for example `python -c "import mediapipe, inspect; ..."`.

**MediaPipe (`mediapipe==0.10.32`)**

- The legacy `mp.solutions` module no longer exists, so tutorials using `mp.solutions.hands` fail. Use the Tasks API.
- These imports and names are verified:

```python
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,      # IMAGE | VIDEO | LIVE_STREAM
    num_hands=2,
    min_hand_detection_confidence=0.5,           # library defaults are 0.5
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)                                                # LIVE_STREAM also needs result_callback=
with vision.HandLandmarker.create_from_options(options) as landmarker:
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_uint8_hwc)
    result = landmarker.detect_for_video(image, timestamp_ms)   # int ms, strictly increasing
    # result.hand_landmarks[i][8]        -> NormalizedLandmark(x, y, z, visibility, presence, name)
    # result.hand_world_landmarks[i][8]  -> metres, origin at the hand's geometric centre
    # result.handedness[i][0].category_name -> "Left" / "Right", .score
```

- Use `vision.HandLandmarksConnections.HAND_CONNECTIONS` to draw the skeleton.
  The landmark enum is not exported from `vision`: use `from mediapipe.tasks.python.vision.hand_landmarker import HandLandmark`, where `HandLandmark.INDEX_FINGER_TIP == 8`.
- Image landmarks: x and y are normalized to [0, 1] by image width and height; z is depth relative to the wrist.
- Handedness labels assume an unmirrored image. A mirrored input swaps "Left" and "Right".
- LIVE_STREAM mode uses `detect_async(image, timestamp_ms)` and a `result_callback`, and drops frames when busy.
- Model file: `hand_landmarker.task`, float16, 7,819,105 bytes, Apache-2.0. Download it from
  `https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task`,
  the link given on Google's Hand Landmarker page. Record its SHA-256 in `models/README.md`.
- Google's benchmark for the full model is about 17 ms per frame on a Pixel 6 CPU and 12 ms on its GPU.
- mediapipe installs `opencv-contrib-python`. Do not also install `opencv-python`, because two `cv2` packages conflict.

**Decoding**

- `pyctcdecode==0.5.0` pins `numpy<2.0`. On Python 3.13 a plain `pip install pyctcdecode` stalled in our test, most likely while building an old numpy from source.
  With numpy 2, run `pip install --no-deps pyctcdecode`, then `pip install pygtrie`, its only runtime import.
  Its declared `hypothesis` dependency is not imported at runtime. Decoding was verified on numpy 2.5.3.
- The signature is `build_ctcdecoder(labels, kenlm_model_path=None, unigrams=None, alpha=0.5, beta=1.5, unk_score_offset=-10.0, lm_score_boundary=True)`.
  The blank label is `""` and the word delimiter is `" "`.
  Pass log-probabilities shaped `[T, C]` (numpy float32).
  `decode_beams` returns 5-tuples with the text first; check the order of the score fields in the installed version.
  With a binary KenLM file, also pass `unigrams`.
- KenLM's Python module installs with `pip install https://github.com/kpu/kenlm/archive/master.zip`, which compiles C++.
  The training tools `lmplz` and `build_binary` need a CMake build with Boost.
  On Ubuntu, install `build-essential cmake libboost-all-dev zlib1g-dev libbz2-dev liblzma-dev` first.
- Do not use torchaudio's CTC decoders. torchaudio is moving to maintenance, and its CUDA CTC decoder was removed in 2.9.

**Speed, measured on a 2-core cloud CPU with ONNX Runtime 1.29 and random weights**

| Model | 150 points (one word) | 600 points | 1,500 points |
| --- | --- | --- | --- |
| 5×64 BiLSTM, 0.44 M parameters | 3.2–3.5 ms | 12–14 ms | about 23 ms |
| 3×256 BiLSTM, 3.7 M parameters | 13–19 ms | 63–96 ms | 125–220 ms |

pyctcdecode without an LM took 7.6 / 11 / 20 ms for 150 frames at beam 10 / 25 / 50, and 25 / 61 / 117 ms for 600 frames.
So in live mode, decode the current word, never the whole line.

**Other facts**

- ONNX Runtime 1.29 rejected a model with ONNX IR version 14. If you see "Unsupported model IR version", set `model.ir_version = 9`, then run `onnx.checker.check_model` again.
- IAM-OnDB is free for non-commercial research and requires registration. Never download it yourself; ask the user for the path.
  It has 221 writers, 13,049 text lines and 86,272 words.
  The archives include `lineStrokes-all.tar.gz` (stroke XML per line) and the transcriptions (`ascii-all`).
  Verify the file layout against the actual download.
- WiTA (finger air-writing videos, Korean and English) is on Hugging Face as `yewon816/WiTA`, with no license stated. Ask the user before using it.
  Tried 2026-12-12 with the user's OK (one participant): frames are 224x224 with ~6 frames per letter, and the fingertip paths are illegible, so it is not usable as ink.
- UJI Pen Characters v2 (UCI dataset 177, CC BY 4.0, no registration): 60 writers, isolated pen-written characters, no timing.
  Credit: Prat, Castro, Llorens, Marzal & Vilar (2008), https://doi.org/10.24432/C5FG8S.
  `scripts/make_synth.py` chains its lowercase letters into synthetic air-style words (`source: synthetic`), used while IAM-OnDB is unavailable.
- Reference results (Carbune et al. 2020, pen ink, IAM-OnDB test, 5×64 BiLSTM, Bézier input):
  5.9% CER and 18.6% WER without an LM, 4.0% CER and 10.6% WER with LM features.
  They trained with Adam at learning rate 1e-4, batch size 8, and dropout 0.5 after each LSTM layer.
  Expect worse results on air ink.

## 4. Engineering rules

### 4.1 Environment and repo

- Python 3.12 in one virtual env. Python 3.13 also works with mediapipe 0.10.32.
- Put dependencies in `pyproject.toml`; lint with `ruff`; test with `pytest`.
- Seed everything (`airwrite.utils.seed_all`).
- Git-ignore `data/`, `runs/`, `*.mp4`, `*.avi`, `*.task`, `*.pt`, `*.onnx` and `models/lm/`.

```
airwrite/
  README_for_Claude.md   this file
  CLAUDE.md              optional copy of sections 1-4
  pyproject.toml
  configs/default.yaml   every TUNE value lives here
  data/                  raw/  landmarks/  ink/  external/  manifest.csv  splits.json   (git-ignored)
  models/                hand_landmarker.task, checkpoints, ONNX, lm/   (git-ignored except README.md)
  prompts/               word and sentence lists for recording
  src/airwrite/
    io/                  schemas.py (data contracts), jsonl helpers
    tracking/            video.py (reader), hands.py (MediaPipe wrapper)
    ink/                 one_euro.py, clean.py, gesture.py, segment.py, normalize.py, render.py
    data/                recorder support, iamondb.py, augment.py, datasets.py
    recog/               features.py, model.py, ctc.py, train.py, export.py
    decode/              beam.py, rescore.py, llm_review.py
    live/                app.py, workers.py, ui.py
    eval/                metrics.py, run_eval.py, confusions.py
  scripts/               thin CLIs that call src/
  tests/
  reports/               results.csv, datasheet.md, evaluation.md, figures
  runs/                  training and live logs (git-ignored)
```

### 4.2 Data contracts

Changing a contract needs the user's approval and a version bump.

**Landmarks: `data/landmarks/<video_id>.npz`, one file per video, N frames**

| Key | dtype, shape | Meaning |
| --- | --- | --- |
| `t_ms` | int64 [N] | Frame timestamp from the container, strictly increasing |
| `present` | bool [N] | Writing hand found |
| `handedness` | int8 [N] | 0 Left, 1 Right, -1 none (MediaPipe's label, unmirrored convention) |
| `handedness_score` | float32 [N] | |
| `lm_img` | float32 [N, 21, 3] | Normalized image landmarks, NaN when absent, raw camera view |
| `lm_world` | float32 [N, 21, 3] | World landmarks in metres, NaN when absent |
| `frame_size` | int32 [2] | width, height |
| `meta` | str (JSON) | Source path, measured fps, mediapipe version, model SHA-256, options, `mirrored`, `rotation` |

**Ink sample: one JSON object per line in `data/ink/*.jsonl`**

```json
{"id": "w03_0042", "writer": "w03", "label": "hello", "source": "own", "mode": "gesture",
 "units": "hand", "points": [[0.0, 0.0, 0, 1], [0.04, 0.01, 33, 1], [0.21, -0.3, 400, 0]],
 "meta": {"video_id": "w03_s012", "t0_ms": 120345, "flags": []}}
```

- `points` are `[x, y, t_ms, pen]` in writing order, in writer view (x right, y down), with `t_ms` counted from the first point.
- `pen` is 1 for pen down (ink) and 0 for hover. Strokes are the maximal runs where `pen == 1`.
- `source` is one of `own`, `iamondb`, `synthetic`, `wita`. `mode` is `gesture` or `connected`. `units` is `hand`, `px` or `norm`.

**Manifest: `data/manifest.csv`**

Columns: `id, writer, label, source, mode, n_points, duration_ms, split, flags, path`.

**Results: `reports/results.csv`, one row per evaluation**

Columns: `date, git_commit, system, split, cer, wer, n_samples, n_writers, config_hash, notes`.

### 4.3 Working rules for Claude

1. Before coding, state your plan in at most 5 lines. If a decision belongs to the user, ask before building.
2. Check API names against the installed versions, never against memory. Section 3 lists the traps found so far.
3. Run what you write. Every prompt ends with `pytest -q` and `ruff check` passing, and the prompt's own checks done.
4. Report measured numbers with the command that produced them. Mark guesses as guesses.
5. Never download data that needs registration or has an unclear license (IAM-OnDB, WiTA). Ask the user.
6. Never commit raw videos, datasets, checkpoints or API keys. Read keys from environment variables.
7. Do not upload videos or images of people anywhere. LLM calls send text only, except the optional image OCR baseline in Prompt 9, which needs the user's yes.
8. Ask before adding a heavy dependency, changing a data contract, or changing the test split.
9. Keep CLIs thin and logic in `src/`. Every CLI accepts `--config` plus `key.sub=value` overrides, and saves the resolved config next to its outputs.
10. When a step fails twice for the same reason, stop and report what you tried. Do not loop.

### 4.4 Report format (end of every prompt)

```
## Report: Prompt <n> (<date>)
Done: <what now works, one line each>
Files: <new or changed files>
Ran: <commands and outcomes>
Numbers: <metrics, timings>
Please check: <what the human should look at, e.g. reports/overlays/x.mp4>
Open questions: <decisions needed from the user>
Next: Prompt <n+1>, unless you want changes
```

---

## 5. Prompts

Each prompt is one session.
"Needs" lists what must exist first, and "Done when" is the test of completion.

### Prompt 0: Scaffold the repo and environment

**Goal:** a runnable empty project with configs, data contracts and tests.

**Do:**

1. Create the layout in 4.1 with `pyproject.toml` (package `airwrite`), ruff, pytest, `.gitignore` and `configs/default.yaml` holding every value from section 2.
2. Add dependencies: `mediapipe==0.10.32 numpy scipy pyyaml pandas matplotlib tqdm jiwer av onnx onnxruntime`, plus `torch` (CPU or CUDA build to suit the machine). Leave out `opencv-python` (see section 3).
3. Write `src/airwrite/io/schemas.py`: dataclasses for the landmarks file and the ink sample in 4.2, with `save_*`, `load_*` and `validate_*` functions. Add round-trip tests.
4. Write `src/airwrite/config.py`: load YAML, apply dotted CLI overrides, dump the resolved config. Add tests.
5. Write `scripts/check_env.py`. It prints the versions of Python, numpy, mediapipe, cv2, torch and onnxruntime, checks `models/hand_landmarker.task` and its SHA-256, and runs the Hand Landmarker once on a black 640×480 frame (expect no hand).
6. Download the model file from the URL in section 3. If the network blocks it, give the user the exact command.

**Done when:** `pytest -q` passes and `python scripts/check_env.py` ends with `HandLandmarker OK`.

### Prompt 1: Landmarks from a video file

**Goal:** `scripts/extract_landmarks.py <video>` writes `data/landmarks/<id>.npz` in the contract format.

**Needs:** Prompt 0, and 3–5 sample clips in `data/raw/`. If there are none, ask the user for clips of 10–30 s showing one person writing words in the air, filmed by a camera facing them.

**Do:**

1. Write `tracking/video.py`. Read frames with PyAV (`frame.pts * stream.time_base`) and fall back to OpenCV (`CAP_PROP_POS_MSEC`). Yield `(rgb uint8 HxWx3, t_ms)`.
   Force `t_ms` to increase strictly (bump by 1 ms and count warnings).
   Handle phone rotation from container metadata, or add a `--rotate {0,90,180,270}` flag.
2. Write `tracking/hands.py`: the Hand Landmarker in VIDEO mode with `num_hands=2`.
   Choose the writing hand per frame: the hand whose index tip travelled furthest over the last 0.5 s, falling back to the configured handedness.
   Store all 21 image and world landmarks, the handedness and its score; store NaN when there is no hand.
3. Decide mirroring. The config `video.mirrored` is `auto`, `true` or `false`.
   For `auto`, take the writer's dominant hand from the config. The video is mirrored if MediaPipe labels the writing hand with the other side in more than 80% of frames.
   Save the decision in `meta`.
4. Add `--every-nth` and `--max-seconds` options, and a progress bar showing processing fps.
5. Tests: a synthetic video with no hand gives all `present == False` and increasing timestamps; the npz passes validation.

**Done when:** every sample video produces a valid npz, and the script prints frames, duration, processing fps, the share of frames with a hand, the chosen hand and the mirroring decision.

### Prompt 2: Tracking review tools

**Goal:** see what the tracker sees, and measure it.

**Do:**

1. Write `scripts/render_overlay.py <npz> <video>`.
   It draws the skeleton (`HAND_CONNECTIONS`) and a fading 2 s fingertip trail on the video, and writes an MP4 to `reports/overlays/`.
   Add a side panel plotting x(t), y(t), speed and presence.
2. Write `scripts/tracking_report.py`. Per video it computes:
   - presence ratio and longest gap (ms);
   - jitter: RMS of the high-pass residual of the tip in still periods, in pixels and as a percentage of hand size;
   - handedness consistency.

   Write the results to `reports/tracking/<id>.json`, plus a PNG of the whole trail.

**Done when:** overlays and reports exist for all sample videos.

**Report:** a table of the metrics. Flag gaps over 100 ms and jitter over 1% of hand size. Ask the user to watch two overlays.

### Prompt 3: Ink builder, cleaning and normalization

**Goal:** `ink/` turns a landmarks file into a clean fingertip trajectory in writer view.

**Do:**

1. Take the tip (landmark 8) in pixels. Hand scale per frame is the distance from the wrist (0) to the middle-finger MCP (9); smooth it with a 1 s median.
2. Flip x unless `meta.mirrored`: the camera faces the writer, so an unmirrored video shows the writing right to left.
   Convert to hand units relative to the first point: `(p - p0) / median_scale`.
3. Fill gaps up to 100 ms (TUNE) by interpolation. Split at longer gaps and record a `gap` event.
4. Reject jumps whose speed exceeds `v_max` (start at 20 hand units/s, TUNE), then fill the hole again.
5. Implement `ink/one_euro.py` with timestamps (variable rate). With `tau = 1 / (2π·cutoff)` and `alpha = 1 / (1 + tau/dt)`:

   ```
   dx     = (x - previous x_hat) / dt
   dx_hat = lowpass(dx, alpha(d_cutoff))
   cutoff = min_cutoff + beta * |dx_hat|
   x_hat  = lowpass(x, alpha(cutoff))
   ```

   Also add an offline Savitzky–Golay option.
   Tune the filter like this: set `beta = 0`, adjust `min_cutoff` until a still finger stops jittering, then raise `beta` until fast strokes stop lagging.
   Write `scripts/tune_one_euro.py` to plot jitter and lag against the parameters on a recorded clip.
6. Resample to equal arc-length steps (`ink.resample_step`, TUNE), interpolating timestamps.
   Resample only inside runs of equal pen state.
7. Write `ink/render.py`: `render_png(sample, path)` draws pen-down ink solid and hover faint, and `ink_to_image(sample, height=64)` produces images for the OCR baseline.
8. Tests:
   - The filter reduces jitter at least 5× on a noisy constant signal.
   - Its lag on a 2 Hz sine stays under 30 ms with the chosen parameters.
   - Gap filling and jump rejection behave correctly on synthetic paths.

**Done when:** `scripts/build_ink.py <npz>` writes a session JSONL and a PNG, the tests pass, and the report gives jitter before and after filtering.

### Prompt 4: Pen gesture and segmentation

**Goal:** per-frame pen state, and word and line samples.

**Do:**

1. Compute finger bend from world landmarks.
   For index (5–8), middle (9–12), ring (13–16) and pinky (17–20): `bend = angle(MCP→PIP, PIP→DIP) + angle(PIP→DIP, DIP→TIP)` in degrees, where 0 means straight.
   A finger is extended below `theta_ext` (start at 40°) and curled above `theta_curl` (start at 80°), with hysteresis in between. Both are TUNE.
2. Assign a hand state: WRITE (index extended, middle not extended), HOVER (index curled), PALM (all four extended) or NONE (no hand). A new state must hold for 80 ms (TUNE) before it takes effect.
3. Set `pen = 1` in WRITE and 0 otherwise. Keep hover points: the model sees them with `pen = 0`.
   - The curl itself moves the tip toward the palm, which is not writing. Drop points from about 80 ms before to 80 ms after each WRITE/HOVER switch (TUNE).
   - During HOVER, track the index knuckle (MCP, landmark 5) instead of the tip, shifted by the tip-minus-knuckle offset at the last pen-down frame, so the hover path starts where the stroke ended.
   - When the index extends again, start the new stroke at the real tip position; the hover segment ends there.
   - Test with a synthetic sequence that curls and re-extends without moving the hand: the ink must show no spurious stroke.
4. Segment.
   - A word ends on a pause (pen not WRITE, tip speed below `v_pause` for 0.6 s), on a hover held for `word_hover_s` (0.8 s, TUNE; the hand usually moves to the next word while closed), or on PALM.
   - A line ends when PALM is held for 0.5 s or the hand is absent for 1 s.
   - Emit one ink sample per word, trimmed from its first to its last pen-down point.
5. Add `ink.mode: connected`: pen is 1 whenever the hand is present, and segmentation uses pauses only.
6. Write `scripts/calibrate_gesture.py`. The user alternates WRITE, HOVER and PALM on screen cues for 30 s; the script plots bend angles and proposes thresholds.
7. Tests with synthetic angle and speed sequences: hysteresis, the hold time, pause detection, and that trimming keeps pen flags.

**Done when:** on a clip where the user writes 10 known words, the script finds 10 words and their renders are readable.
Ask the user to confirm readability. Save counts to `reports/segmentation/<id>.json`.

### Prompt 5: Recorder for data collection

**Goal:** collect labelled air-writing samples quickly.

**Do:**

1. Write `scripts/make_prompts.py`.
   It builds a word list in which every letter appears at least 20 times and frequent letter pairs are covered, and adds about 20% short sentences.
   It shuffles the list per writer with a seed. Ask the user which word list or text to draw from, and check its license.
2. Write `scripts/record.py --writer w01 --prompts prompts/words_v1.txt --mode gesture`.
   - Open the webcam at 1280×720, request 60 fps, and log the real rate.
   - Show a mirrored preview with the live trace (LIVE_STREAM mode), the prompt, a 3-2-1 countdown and a counter.
   - Keys: SPACE starts and stops a sample, R redoes it, X flags it bad, N skips, Q quits.
3. Save per sample: the video (high-quality H.264 or MJPEG) and a metadata JSON.
   The metadata holds writer, label, mode, camera, resolution, measured fps, dominant hand, flags and a consent id.
   Extract landmarks offline later with the Prompt 1 code, so there is one code path.
4. Write `docs/consent_template.md`, covering purpose, what is stored, retention and deletion on request.
5. Write `scripts/validate_dataset.py`. It checks that files are complete and reports dropped frames from the timestamp gaps.

**Done when:** a 5-minute dry run by the user gives at least 20 complete samples and the validator reports no missing files.

### Prompt 6: Dataset assembly and splits

**Goal:** one manifest, frozen writer splits and a loader.

**Needs:** Prompts 1–5 and recordings from several writers.

**Do:**

1. Write `scripts/build_dataset.py`. It runs extraction and ink building over all recordings, caching by file hash.
   Each recorded sample becomes one ink sample labelled with its prompt; segmentation only trims it.
2. Write `data/manifest.csv` (contract in 4.2).
3. Split by writer, about 70/15/15, with at least 5 test writers if possible. Freeze the split in `data/splits.json`.
   Changing test writers later needs the user's approval and a log entry.
4. Write `airwrite/data/datasets.py`: a PyTorch `Dataset` over JSONL plus a padding collate that returns lengths.
5. Write `reports/datasheet.md`: counts per writer and split, label lengths, letter coverage and capture conditions.
6. Test that no writer appears in two splits.

**Done when:** the loader yields batches and the datasheet exists.

### Prompt 7: IAM-OnDB import

**Goal:** IAM-OnDB lines in the ink format.

**Needs:** the user's IAM-OnDB download, with its path set in the config.

**Do:**

1. Parse the stroke XML for each line (`<Stroke>` elements holding points with x, y and time). Check the coordinate and time units on real files.
2. Join each line with its transcription. Check the alignment on 20 random lines by saving renders with their labels as a contact sheet.
3. Map labels to the character set: lowercase everything and drop lines containing digits.
   Strip punctuation from the labels; the model learns to ignore those marks.
   Log the share of characters removed and the number of lines dropped.
4. Store coordinates in writer view (check the y direction by rendering) with `units: px`.
5. IAM-OnDB strokes are pen-down only. Insert hover points (`pen = 0`) between strokes by linear interpolation at the median pen speed, so the samples match the air-ink format.
6. Splits: use the official writer-independent split lists if the download has them; otherwise split by writer.

**Done when:** the report gives the number of converted lines against the 13,049 expected, the dropped lines with reasons, the split sizes and the contact sheet path.

### Prompt 8: Air-style augmentation and synthetic ink

**Goal:** make pen ink look like air ink.

**Do:**

1. Write `data/augment.py` with composable, seeded numpy transforms:
   - (a) curved hover paths between strokes for connected mode;
   - (b) tracker-like jitter: fit a noise model (an AR(1) process fitted to the residuals of real smoothed recordings) and sample from it;
   - (c) rotation ±10°, slant ±15° and scale ±20%;
   - (d) slow baseline drift;
   - (e) speed change ±30%, then resampling to 30 or 60 Hz;
   - (f) point dropout with short gaps re-filled;
   - (g) experimental stacked-letter mode, which shifts strokes back toward the start.
2. Write `scripts/match_stats.py`. It compares histograms of speed, curvature, stroke length and points per character between real air ink and augmented IAM-OnDB, reports a distance for each, and searches a small grid of augmentation ranges for the closest match.
3. Optional: synthetic ink from a Graves-style generator, such as `github.com/sjvasquez/handwriting-synthesis` (TensorFlow, pretrained) or `github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit`.
   Generate words from the prompt vocabulary into the same JSONL format, with `source: synthetic`.
   Note that these models were trained on IAM-OnDB, so its non-commercial terms apply.
4. Save a contact sheet of 30 augmented and 30 real samples side by side.
5. Tests: shapes, determinism with a seed, pen flags kept, and no NaNs.

**Done when:** the statistics report shows a closer match after tuning, and the contact sheet is saved for the user to look at.

### Prompt 9: Evaluation harness and baselines

**Goal:** shared evaluation code and the numbers to beat.

**Do:**

1. Write `eval/metrics.py`: text normalization (lowercase, collapsed spaces, trimmed), CER and WER via jiwer, per-sample rows, and 95% bootstrap intervals over writers.
2. Write `eval/run_eval.py --system <name> --split <split>`, which appends a row to `reports/results.csv`.
3. Baseline A, render then OCR: render pen-down ink to an image about 384 px high and read it with `microsoft/trocr-base-handwritten` from transformers.
   Ask before downloading the model.
   Optionally, add a VLM through the Anthropic API with the prompt "Transcribe the handwritten text. Output only the text.", sending the rendered ink image only, never camera frames. Ask the user first.
4. Baseline B, single letters only: a $P point-cloud recognizer (Vatavu, Anthony and Wobbrock, 2012), with templates from the user's own recorded letters.
5. Tests: identical strings give a CER of 0, and known cases give known values.

**Done when:** `results.csv` holds baseline rows for the test writers.

### Prompt 10: Features and recognizer model

**Goal:** the BiLSTM-CTC model and its features, shown to overfit a tiny set.

**Do:**

1. Write `recog/features.py`. Turn an ink sample into float32 `[T, 5]`: `dx, dy, dt, pen, stroke_start`.
   - Normalize first with `norm.method`: `hand` (already in hand units) or `bbox_height`.
   - Clip `dt` to [0, 0.5] s; the first point is all zeros.
   - Store feature means and standard deviations from the training set in the checkpoint.
2. Write `recog/model.py`: `InkCTC(n_in=5, hidden=64, layers=5, dropout=0.5, n_classes=29)`, a bidirectional `nn.LSTM` over packed sequences and a linear layer to the classes. It returns log-probabilities `[T, B, C]`.
3. Write `recog/ctc.py`: label encoding with the section 2 labels, greedy decoding (argmax, collapse repeats, drop blanks), and `nn.CTCLoss(blank=0, zero_infinity=True)`.
   Drop samples whose length is under `2 × len(label) + 1` and log them.
4. Tests: shapes; greedy decoding on hand-made posteriors; and an overfit test, where 16 samples and 300 steps must reach a loss under 0.1 with at least 15 of 16 decoded exactly. It must finish on a CPU within 2 minutes.

**Done when:** the tests pass.

### Prompt 11: Pretraining

**Goal:** a model trained on air-styled IAM-OnDB plus synthetic ink.

**Do:**

1. Write `recog/train.py`, driven by the config:
   - weighted dataset mixing with augmentation on the fly, and length-bucketed batches;
   - Adam at learning rate 1e-4, batch 8 and dropout 0.5 as in Carbune et al.; gradient-norm clipping at 5 (TUNE);
   - TensorBoard logging;
   - checkpoints holding the config, git commit and feature statistics.
2. Each epoch, compute greedy CER and WER on IAM-OnDB validation and on own validation if available.
   Stop early on own validation CER when it exists, otherwise on IAM-OnDB.
3. Run a sanity pass first: 1 epoch on 1,000 lines.
   For the full run, use a GPU. If there is none here, write the exact command and ask the user to run it on a GPU machine or a notebook.

**Done when:** the report gives IAM-OnDB test CER (greedy, no LM) and own-data validation CER before fine-tuning.

### Prompt 12: Fine-tuning, ONNX export and speed check

**Goal:** a model adapted to real air ink, exported for fast inference.

**Do:**

1. Fine-tune from the best pretrained checkpoint on own training data, at 0.3× the learning rate, with 30–50% pretraining data mixed in. Stop early on own validation CER.
2. Evaluate on own test data with greedy decoding and add the row to `results.csv`.
3. Export to ONNX (opset 17, dynamic time axis). On 20 samples, the log-probabilities must match PyTorch within 1e-4. Apply the IR-version fix from section 3 if needed.
4. Benchmark ONNX Runtime on CPU for T = 150, 600 and 1,500, with 1 and 2 threads (median and p90), and save `reports/bench.json`. Compare with section 3.

**Done when:** greedy test CER beats both baselines, the parity test passes and `bench.json` exists.

### Prompt 13: Language model and beam search

**Goal:** n-gram LM decoding with an N-best list.

**Do:**

1. Install pyctcdecode as shown in section 3, and the kenlm module. Build KenLM's `lmplz` and `build_binary` with CMake.
   If system packages are missing, give the user the install line from section 3.
2. Ask the user what kind of text they will write (commands, notes, chat), and pick a matching public text corpus with a suitable license.
   Lowercase it and map it to the character set, one sentence per line.
   Build a 4-gram (for example `lmplz -o 4 --prune 0 1 1 1`), convert it with `build_binary`, and save the top 100k words as `unigrams.txt`.
3. Write `decode/beam.py`. It wraps `build_ctcdecoder(labels, kenlm_model_path, unigrams, alpha, beta)` and offers `best(log_probs)` and `nbest(log_probs, n=10)`, which returns `(text, score)` pairs. Hotwords are optional.
4. Tune `alpha` in [0, 2], `beta` in [0, 3] and the beam width in {10, 25, 50} on own validation data. Report CER, WER and decoding time.

**Done when:** test WER with the LM is below greedy WER, a results row is added, and the time per word at the chosen beam width is reported (target under 30 ms).

### Prompt 14: Rescoring and LLM review

**Goal:** better word choice from context, without inventing words.

**Do:**

1. Rescoring: score each N-best hypothesis with a small causal LM (`gpt2` through transformers, which runs on a CPU) using the length-normalized log-probability.
   Combine it as `beam score + lambda × LM score` and tune `lambda` on validation data.
2. Write `decode/llm_review.py`.
   - A provider interface with `AnthropicProvider` and `LocalProvider`.
     The Anthropic provider uses the Anthropic Python SDK, takes the model from the config (for example `claude-haiku-5-5` for speed) and reads the key from `ANTHROPIC_API_KEY`.
     The local provider calls an Ollama or llama.cpp HTTP server.
   - Temperature 0, a 5 s timeout, and the beam result kept on any error.
   - Use this prompt:

   ```
   System: You correct the output of a handwriting recognizer. A person wrote English text
   in the air with one finger. You get up to 10 candidate transcriptions with scores
   (higher is better) and the text already written before them. Return the text the person
   most likely wrote. Prefer words that appear in the candidates. Change as little as
   possible. Keep names and unusual words when a candidate supports them. Do not add
   punctuation or new words. Answer with JSON only: {"text": "<corrected text>"}
   User: Previous text: "<committed text>"
   Candidates:
   1. (score -12.3) "<hypothesis 1>"
   2. (score -13.1) "<hypothesis 2>"
   ...
   ```

3. Guardrails. Reject the LLM answer if:
   - its character edit distance from the top hypothesis is more than 25% of the length; or
   - any word in it appears in no hypothesis and is not in `unigrams.txt`.

   Log every decision to `reports/llm_decisions.jsonl`.
4. Measure WER before and after on validation and test data, the over-correction rate (words right before and wrong after, divided by words right before) and the acceptance rate.

**Done when:** results rows exist for rescoring and the LLM. If over-correction is 2% or more, leave the LLM layer off by default and report the numbers.

### Prompt 15: Live system

**Goal:** a real-time webcam demo.

**Do:**

1. Write `live/app.py` with one thread per stage:
   - **capture:** OpenCV at 1280×720 with 60 fps requested, timestamps from `time.monotonic_ns()`, newest frame only;
   - **tracker:** LIVE_STREAM mode with `detect_async` and a callback, timestamps strictly increasing;
   - **ink builder:** a streaming version of Prompts 3–4 with the same config and the One Euro filter in streaming mode;
   - **recognizer:** every 200 ms while writing, run ONNX on the current word and show grey tentative text; at word end, run beam search with the LM and commit;
   - **corrector:** the LLM at sentence end in the background, applied only if it passes the guardrails;
   - **UI** (`cv2.imshow`): mirrored view, trace, a WRITE/HOVER/PALM badge, committed text in black, tentative text in grey, and a red border when the hand is lost.
2. Keys: q quits, c clears, u undoes the last word, m toggles mirroring, d shows a debug overlay with fps and per-stage latency.
3. Log per-frame and per-word timings to `runs/live/<timestamp>/latency.csv`: capture to landmarks, landmarks to ink, recognition time, and pause onset to commit.
4. Test that feeding a recorded npz through the streaming ink builder gives the same samples as the offline builder.

**Done when:** on the user's laptop the debug overlay shows at least 25 fps sustained, median commit latency is under 1 s in `latency.csv`, and the user confirms a 1-minute demo of 10 words works.

### Prompt 16: Evaluation report and next steps

**Goal:** know where errors come from and what to fix next.

**Do:**

1. Run every system on the test writers. Break results down per writer and per condition (light, distance, camera, hand).
2. Run ablations, each removing one part: smoothing, the gesture (connected mode), augmentation, synthetic ink, fine-tuning, the LM and the LLM.
3. Write `eval/confusions.py`.
   - It aligns references and hypotheses with Levenshtein, counts substitutions and lists the top 15 pairs.
   - It renders the 20 worst samples with reference and hypothesis.
   - It offers a small CLI to label each failure as tracking, pen state, segmentation or recognition.
4. Write `reports/evaluation.md` containing:
   - the headline metrics and the ablation table;
   - the top confusions and the failure buckets;
   - the next 3 changes ranked by expected gain against effort.

   Every number must point to a `results.csv` row.

**Done when:** the report exists and the user has read it.

## 6. Stretch prompts (optional, in any order)

- **S1, connected mode:** train with connected-mode augmentation, record a test set without the gesture, and compare with gesture mode.
- **S2, personalization:** fine-tune per user on 50 of their words (last layers only), and measure the gain on that user's held-out words.
- **S3, browser demo:** MediaPipe Tasks for the web (`@mediapipe/tasks-vision`) plus `onnxruntime-web`, running the same ONNX model in a web page.
- **S4, bigger character set:** add capitals, digits and punctuation, retrain the output layer and extend the LM.
- **S5, tracker comparison:** run a heavier hand-pose model offline on the failure cases from Prompt 16 and measure whether tracking was the cause.

## 7. Progress log

Claude ticks a box when a prompt's "Done when" is met, then adds a dated entry below the list.

- [x] Prompt 0: scaffold and environment
- [x] Prompt 1: landmarks from video
- [x] Prompt 2: tracking review tools
- [x] Prompt 3: ink builder
- [ ] Prompt 4: pen gesture and segmentation
- [ ] Prompt 5: recorder
- [x] Prompt 6: dataset and splits
- [ ] Prompt 7: IAM-OnDB import
- [ ] Prompt 8: augmentation and synthetic ink
- [ ] Prompt 9: evaluation harness and baselines
- [x] Prompt 10: features and model
- [ ] Prompt 11: pretraining
- [ ] Prompt 12: fine-tuning, ONNX, speed
- [ ] Prompt 13: LM beam search
- [ ] Prompt 14: rescoring and LLM review
- [ ] Prompt 15: live system
- [ ] Prompt 16: evaluation report

Dated entries are kept out of the public repository.
