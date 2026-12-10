# ASL hand-landmark classification (v2)

Classifies 28 American Sign Language signs (A–Y, Space, Speak, Confirm) from 21 MediaPipe hand landmarks (63 numbers per frame) with five models: Random Forest, KNN, Decision Tree, Logistic Regression and SVM.

**Result:** the validation-selected SVM reaches **99.61% test accuracy** (macro-F1 0.997) on 12,406 test frames, with no exact, timestamp or near-duplicate overlap between training, validation and test. Full measured results: [reports/results/REPORT.md](reports/results/REPORT.md).

## What changed in v2, and why

| Version | Split | Features | Test accuracy | On unseen recording sessions |
|---|---|---|---|---|
| v0 | Random 80/20 frame split | Raw coordinates | ≈99.9% | not measured |
| v1 | Group holdout (exact + 1 s timestamp links) | Raw coordinates | 65–68% | 27–34% |
| v2 | Group holdout + near-duplicate links | Hand-normalised | 85–99.6% | see `REPORT.md` |

- **v0 leaked.** Consecutive video frames are almost identical, so a random split tested the models on near-copies of their training frames.
- **v1 fixed part of it,** but frames without timestamps were still split one by one: 81% of those test frames had a near-twin in training. It also showed that raw camera coordinates do not carry over to new recording sessions (≈30% accuracy there).
- **v2 fixes both:**
  1. `src/data/grouping.py` links same-letter frames closer than 0.022 (about one video-frame step). The audit confirms zero near-duplicate pairs across partitions.
  2. `src/features/hand_normalizer.py` (`HandNormalizer`) puts the wrist at the origin, scales by palm length and mirrors left hands. It uses only each frame's own landmarks, so it cannot leak.
  3. Every model is tuned with 5-fold `StratifiedGroupKFold` on training groups only, selected on validation, and tested once.

## Results (v2)

| Model | Best setting | CV macro-F1 | Train % | Validation % | Test % |
|---|---|---:|---:|---:|---:|
| **SVM (selected)** | C=1000, gamma=0.01 | 0.937 ± 0.047 | 100.00 | 96.82 | **99.61** |
| Logistic Regression | C=10 | 0.918 ± 0.052 | 99.88 | 95.88 | 98.41 |
| Random Forest | max_features=0.3, min_samples_leaf=2 | 0.920 ± 0.046 | 99.98 | 86.22 | 97.78 |
| KNN | k=3, distance weights | 0.907 ± 0.038 | 100.00 | 94.94 | 90.24 |
| Decision Tree | unpruned | 0.863 ± 0.037 | 100.00 | 72.75 | 85.38 |

SVM and Logistic Regression are within the CV spread of each other. Validation and test disagree for some models because each letter comes from only a few recording sessions; the CV mean ± std is the steadiest estimate.

## Evaluations

Everything needed for the final evaluation, with figures, is in two folders under `reports/`:

- **[reports/evaluations/](reports/evaluations/README.md)**: the five final (v2) models.
  - [Summary of all models](reports/evaluations/README.md): test measures (accuracy, balanced accuracy, macro precision/recall/F1, Cohen's kappa, MCC, errors) and learning-curve gaps.
  - [All learning curves on one page](reports/evaluations/learning_curves_all_models.png)
  - [Every measure for every model and partition](reports/evaluations/evaluation_summary.csv)
  - One folder per model, each with a `SUMMARY.md`, a learning curve, confusion matrices (train, validation, test; counts and row-normalised), per-letter scores and the most frequent mistakes: [SVM](reports/evaluations/svm/SUMMARY.md), [Logistic Regression](reports/evaluations/logistic_regression/SUMMARY.md), [Random Forest](reports/evaluations/random_forest/SUMMARY.md), [KNN](reports/evaluations/knn/SUMMARY.md), [Decision Tree](reports/evaluations/decision_tree/SUMMARY.md).
- **[reports/evaluations_v1/](reports/evaluations_v1/README.md)**: the same evaluation for the three v1 models (raw coordinates), kept separately for the before/after comparison.
  - [v1 summary](reports/evaluations_v1/README.md), including accuracy on unseen recording sessions (27–34%) and v1 next to the final models
  - [v1 learning curves](reports/evaluations_v1/learning_curves_all_models.png)
  - [v1 vs final, test set](reports/evaluations_v1/v1_vs_final.csv)
  - Per model: [Random Forest](reports/evaluations_v1/random_forest/SUMMARY.md), [KNN](reports/evaluations_v1/knn/SUMMARY.md), [Decision Tree](reports/evaluations_v1/decision_tree/SUMMARY.md)

The learning curves refit each saved pipeline on 5%–100% of the training rows with 5-fold group cross-validation; the validation and test sets are not used. Confusion matrices and measures are computed from the saved prediction files, so nothing is retrained.

## Team

| Member | Contribution | Python file | Notebook |
|---|---|---|---|
| 1 | Data preparation, audit, hand normalisation | `src/data/preprocessing.py`, `src/data/grouping.py`, `src/data/audit.py`, `src/features/hand_normalizer.py` | `notebooks/00_preprocessing.ipynb` |
| 2 | Random Forest | `src/models/random_forest.py` | `notebooks/01_random_forest.ipynb` |
| 3 | KNN | `src/models/knn.py` | `notebooks/02_knn.ipynb` |
| 4 | Decision Tree | `src/models/decision_tree.py` | `notebooks/03_decision_tree.ipynb` |
| (shared) | Logistic Regression, SVM | `src/models/logistic_regression.py`, `src/models/svm.py` | `notebooks/04_logistic_regression.ipynb`, `notebooks/05_svm.ipynb` |

Edit the Team table to match who did what.

## How to reproduce (Windows, cmd)

```
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

Run every command from the project folder (the one with `src/`). Scripts run as modules,
`python -m src.<folder>.<file>`. Settings and hyperparameter grids are in [configs/](configs/README.md).

1. **Prepare the split and audit it**
   ```
   python -m src.data.preprocessing
   python -m src.data.audit
   ```
2. **Tune each model on training groups** (test stays closed). Each prints its best setting, CV score, train % and validation %. Random Forest needs `--jobs 4` on 16 GB of RAM.
   ```
   python -m src.models.logistic_regression
   python -m src.models.knn
   python -m src.models.decision_tree
   python -m src.models.svm
   python -m src.models.random_forest --jobs 4
   python -m src.training.compare_models
   ```
3. **Open the test set once** for all five frozen pipelines. A lock file (`reports/results/test_opened.json`) stops accidental reruns.
   ```
   python -m src.training.final_test
   ```
4. **Check and report**
   ```
   python -m src.evaluation.sanity_checks
   python -m src.evaluation.verify_project
   python -m src.evaluation.write_report
   ```
5. **Build the evaluation folders** (confusion matrices, measures, learning curves). The learning curves take a few minutes the first time and are cached after that; `--redo` recomputes them.
   ```
   python -m src.evaluation.make_evaluations
   python -m src.evaluation.make_evaluations --v1
   ```
6. **Predict one sample** (21 rows of `Landmark,X,Y,Z`)
   ```
   python -m src.prediction.predict data\examples\example_landmarks.csv
   python -m src.prediction.predict data\examples\example_landmarks.csv --model logistic_regression
   ```

Notebooks (read the saved results; they do not retrain):
```
pip install -r requirements-notebooks.txt
jupyter lab notebooks
```

## UnMuted (web app: Learn, Play, Talk)

A browser app on top of the saved pipelines (default: the validation-selected SVM). It loads
`models/<model>/pipeline.joblib` read-only and changes no ML result. The webcam and the
MediaPipe hand tracker run **in the browser**; only 21 hand points (63 numbers) per frame go
to the server, at most 12 times per second. No video leaves the device.

| Page | What it does |
|---|---|
| `index.html` | Home: Learn, Play and Talk cards, the sign chart, camera help |
| `learn.html` | Pick a letter (or **Next weakest**), copy the reference handshape, see a live "model confidence" bar; 3 correct holds = learned; progress saved in the browser; tips for M/N, K/N, U/X, E/B |
| `play.html` | **Sign Race** for 2–8 players: same letter for everyone, 10 rounds of 10 s, points for correct + speed + first |
| `board.html?room=CODE` | Projector view: big letter, countdown, who answered, live scoreboard, final leaderboard (no camera) |
| `talk.html` | Fingerspell words; sign **Confirm** to add a word, **Space** for a space, **Speak** to have the browser say the sentence |
| `practice.html` | Live top-3 predictions to test camera and lighting |
| `chart.html` | Sign chart: every handshape, also a 📖 button on every page |

A sign counts when the model keeps the same top guess for 8 frames in a row (about 0.7 s) with a
clear margin over the second guess. Holding a sign never repeats it: lower your hand to sign the
same letter again. Message formats are in `src/api/PROTOCOL.md`.

### Install and run (Windows, cmd)

```bat
.venv\Scripts\activate
pip install -r requirements-arena.txt
python -m src.api
```

Open `http://localhost:8000` on the same computer. The launcher also prints the LAN address.
Options: `--port 8080`, `--model logistic_regression`, `--https`. Defaults can also be set in a
`.env` file (copy [.env.example](.env.example)). Short version of the steps with Cloudflare: [running.txt](running.txt).

### Letting other devices join (the camera needs HTTPS)

Browsers allow the camera only on `localhost` or an `https://` address, so phones and other
laptops need one of these:

**a) Free HTTPS tunnel with cloudflared (recommended, no account needed)**

1. Install once: `winget install --id Cloudflare.cloudflared`
   (or download `cloudflared-windows-amd64.exe` from https://github.com/cloudflare/cloudflared/releases,
   rename it to `cloudflared.exe` and put it in this folder).
2. Keep `python -m src.api` running and, in a second cmd window:
   `cloudflared tunnel --url http://localhost:8000`
3. It prints a link like `https://random-words.trycloudflare.com`. Everyone (including the
   projector) opens that link. Stop it with Ctrl+C; the link changes every time.

**b) Self-signed HTTPS on the local network**

`python -m src.api --https` creates a certificate in `src/api/certs/` (git-ignored) and serves
`https://<LAN-IP>:8000`. Each device shows a "connection is not private" warning once: choose
*Advanced* → *Proceed*. Some phones are stricter than laptops; use cloudflared if one refuses.

**Windows Firewall:** the first time, Windows asks whether Python may use the network: allow it on
**Private networks**. If devices still cannot connect: Windows Security → Firewall & network
protection → Allow an app through firewall → tick *Private* for
`.venv\Scripts\python.exe`. Make sure your Wi-Fi is set to a private network.

### How players join a Sign Race

1. The host opens **Play**, enters a name and presses **Create room**. A 4-letter code appears.
2. Players open `…/play.html?room=CODE` (or Play → Join a room) and enter the code and a name.
3. Everyone presses **Start camera** and checks that their hand skeleton appears.
4. Optional: open `…/board.html?room=CODE` on the projector.
5. The host presses **Start match**. After a 3 s countdown every round shows one letter; sign it
   and hold it until the ring fills. 100 points for correct, up to 100 more for speed, 50 for
   the first correct player; wrong signs are counted but never subtract. A round ends after 10 s
   or as soon as everyone is correct. If a player's connection drops, they can rejoin with the
   same name within 30 s and keep their score; if the host leaves, the next player becomes host.

### 3-minute demo script

*Before the audience arrives:* start `python -m src.api` (plus cloudflared if phones will join)
and open Talk, Learn and Play once, so the hand tracker (about 17 MB, cached afterwards) is
already downloaded.

1. **Talk (0:00–0:40).** Open Talk, start the camera, spell **H**, **I**, sign **Confirm**, then
   **Speak**: the laptop says "hi". Point out that only hand points leave the browser.
2. **Learn (0:40–1:10).** Open Learn, press **Next weakest**, copy the reference picture and
   watch the model-confidence bar fill. Sign N while the target is M to show the
   "You signed N" message with the M/N tip.
3. **Play (1:10–3:00).** Create a room, show the code on the projector board
   (`board.html?room=CODE`), let two or three volunteers join from their phones, start the
   match. The board shows the letter, the countdown and who has answered, then the final
   leaderboard with accuracy and average reaction time.

### Known limitations

- **Single-frame model:** each prediction uses one frame of 21 landmarks, so the app recognises
  static handshapes only. Hold-to-confirm smooths the output but does not model motion.
- **J is a motion letter** and is unreliable; it is excluded from Sign Race and from "Next
  weakest". There is no Z in the dataset.
- **Confusable letters:** M/N, K/N, U/X and E/B are often mixed up by the model (Learn shows a tip).
- **Lighting and framing** matter: light the hand from the front, keep the whole hand in view,
  palm toward the camera, one hand at a time.
- **The camera needs HTTPS** on any address other than localhost (see above), and the first load
  downloads the MediaPipe tracker from cdn.jsdelivr.net and storage.googleapis.com.
- Scores in the app are model estimates on live video from new people, lighting and cameras,
  not the measured test results above.

### Tests

```bat
python -m pytest -q
python -m src.evaluation.verify_project
```

The tests cover the recognizer (fake score sequences and real test-partition frames), the game
engine with a fake clock, the Talk builder, HTTPS certificates and full WebSocket sessions
(multiplayer match, Talk and Learn) driven by real test-partition frames.

## Project structure

```
data/
  raw/                  original MediaPipe keypoint CSVs (git-ignored; download separately)
  interim/              landmarks.npz: every sample packed into arrays
  processed/            v2 split, class counts, overlap audit
  processed_v1/         earlier v1 split, kept for the before/after comparison
  examples/             one sample in the dataset format, for predict
notebooks/              00-05: one notebook per member, reading the saved results
  exploration/          earlier exploration and the data-leakage investigation (v0)
src/
  common.py             project paths, config loading, split loading and checks
  data/                 loading the CSVs, grouping near-duplicates, the group split and its audit
  features/             HandNormalizer (wrist origin, palm-length scale, left hands mirrored)
  models/               the five model definitions
  training/             tuning on training groups, model selection, the one-time test
  evaluation/           measures, confusion matrices, learning curves, checks, REPORT.md
  prediction/           predict one sample, live webcam prediction, scoring your own recordings
  api/                  UnMuted web app (server, game engine, static pages); python -m src.api
models/                 trained pipelines (models/<model>/pipeline.joblib; v1 ones in models/v1/)
tests/                  pytest suite for UnMuted
configs/                preprocessing settings, CV settings, hyperparameter grids
reports/
  results/              v2 metrics, CV tables, predictions, REPORT.md
  results_v1/           v1 results (also tagged v1-group-holdout in git)
  evaluations/          final evaluation pack (see Evaluations above)
  evaluations_v1/       v1 evaluation pack
docs/                   project brief, slides, older HTML guide
requirements*.txt, pyproject.toml, .env.example, running.txt
```

## Limits

- Signer and session IDs are not in the data, so independence between partitions is checked only for exact copies, timestamps and near-duplicates.
- Linking near-duplicates joins whole videos, so some letters have most of their frames in one partition (`data/processed/class_counts.csv`).
- No webcam capture; the project classifies single landmark frames, not motion or sentences.
- The dataset's licence must be checked before public redistribution.

Original repository: https://github.com/Amindra-Edirisuriya/American-Sign-Language-Ditection
