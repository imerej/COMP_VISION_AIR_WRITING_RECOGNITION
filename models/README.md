# Models

The trained models listed below are in the repository. The hand model must be downloaded.

| File | Source | Size (bytes) | SHA-256 | License |
| --- | --- | --- | --- | --- |
| `hand_landmarker.task` | https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task | 7819105 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` | Apache-2.0 |

Download:

```bash
curl -L -o models/hand_landmarker.task \
  https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task
sha256sum models/hand_landmarker.task
```

## Trained models (included)

| File | What it is |
| --- | --- |
| `inkctc_ft_ink_v1ctl.onnx` | Recognizer used by the live demo (from `runs/ft_ink_v1ctl/best.pt`) |
| `inkctc.onnx` | Earlier recognizer export |
| `lm/lm.binary`, `lm/unigrams.txt` | KenLM word 4-gram and its word list |
| `../runs/<run>/best*.pt` | Best checkpoint of each training run, with its `config.yaml` |

## Data credits and limits

- IAM-OnDB was used to train the `pre_iam_*` and `ft_*` runs and the recognizers exported from them.
  It is available for non-commercial research only, so use these models for that purpose only.
- UJI Pen Characters v2 (CC BY 4.0), Prat, Castro, Llorens, Marzal & Vilar (2008),
  https://doi.org/10.24432/C5FG8S: source of the synthetic training ink.
- The language model is built from Tatoeba English sentences (https://tatoeba.org, CC BY 2.0 FR),
  lowercased and filtered by `scripts/build_lm.py`.
