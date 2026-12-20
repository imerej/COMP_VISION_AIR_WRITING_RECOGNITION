# Air-writing to text

Reads words written in the air with one finger in front of a webcam.
Pipeline: video -> MediaPipe hand landmarks -> ink (pen gesture) -> BiLSTM-CTC -> language model.

## Install (Python 3.12, Linux)

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -e ".[dev,decode]"        # compiles KenLM: needs a C++ compiler and CMake
    pip install --no-deps pyctcdecode     # it pins an old numpy, hence --no-deps
    curl -L -o models/hand_landmarker.task \
      https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task

## Test on unseen data

**The recordings are not published in this repository.** These commands need the `data/` folder of
the submitted source archive, copied into the project folder. Without it, use the live demo below.
The test words (`data/ink/own_w01t.jsonl`) were never used for training.

    # Final model with the language model (expected: CER 0.319, WER 0.610, 41 words)
    python scripts/run_eval.py --split test --system beam \
      --checkpoint runs/ft_ink_v1ctl/best.pt --manifest data/manifest_w01t_test.csv

    # Starting point, trained on pen ink only (expected: CER 0.564, WER 0.902)
    python scripts/run_eval.py --split test --system beam \
      --checkpoint runs/pre_iam_synth_v4/best.pt --manifest data/manifest_w01t_test.csv

Per-word outputs go to `reports/eval/`.

## Live demo

    python scripts/live.py                           # webcam
    python scripts/live.py --camera FILE --headless  # video file

Index finger extended = write, hand closed = pen up, pause of about 0.9 s = end of word.
Keys: q quit, u undo last word, c clear, m mirror, d debug. Avoid a lamp behind the hand.

## Train

`scripts/train.py --help` lists the options. The exact settings of both models are in
`runs/*/config.yaml`. Training needs recordings (`scripts/record.py`, then
`scripts/build_dataset.py`); training with pen ink also needs IAM-OnDB (`scripts/import_iamondb.py`) and UJI Pen Characters
(`scripts/make_synth.py`), which are not redistributed here.

## Contents

| Path | Content |
| --- | --- |
| `src/airwrite/` | the package: tracking, ink, data, recognizer, decoding, live app |
| `scripts/` | command-line tools (each file starts with its usage) |
| `configs/default.yaml` | all settings |
| `runs/`, `models/` | trained models and language model (see `models/README.md`) |
| `tests/` | `python -m pytest` |

## Own and third-party code

`src/airwrite` and `scripts` were written for this project, mostly by Anthropic's Claude; see the
report's AI usage statement. MediaPipe, PyTorch, ONNX Runtime, KenLM, pyctcdecode, jiwer and
Transformers are used as installed libraries. The hand-tracking model is Google's (Apache-2.0).
