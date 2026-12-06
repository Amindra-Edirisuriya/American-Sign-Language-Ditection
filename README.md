# ASL hand-landmark classification (v2)

Classifies 28 American Sign Language signs (A–Y, Space, Speak, Confirm) from 21 MediaPipe hand landmarks (63 numbers per frame) with five models: Random Forest, KNN, Decision Tree, Logistic Regression and SVM.

**Result:** the validation-selected SVM reaches **99.61% test accuracy** (macro-F1 0.997) on 12,406 test frames, with no exact, timestamp or near-duplicate overlap between training, validation and test. Full measured results: `results/REPORT.md`.

## What changed in v2, and why

| Version | Split | Features | Test accuracy | On unseen recording sessions |
|---|---|---|---|---|
| v0 | Random 80/20 frame split | Raw coordinates | ≈99.9% | not measured |
| v1 | Group holdout (exact + 1 s timestamp links) | Raw coordinates | 65–68% | 27–34% |
| v2 | Group holdout + near-duplicate links | Hand-normalised | 85–99.6% | see `REPORT.md` |

- **v0 leaked.** Consecutive video frames are almost identical, so a random split tested the models on near-copies of their training frames.
- **v1 fixed part of it,** but frames without timestamps were still split one by one: 81% of those test frames had a near-twin in training. It also showed that raw camera coordinates do not carry over to new recording sessions (≈30% accuracy there).
- **v2 fixes both:**
  1. `grouping.py` links same-letter frames closer than 0.022 (about one video-frame step). The audit confirms zero near-duplicate pairs across partitions.
  2. `features.py` (`HandNormalizer`) puts the wrist at the origin, scales by palm length and mirrors left hands. It uses only each frame's own landmarks, so it cannot leak.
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

## Team

| Member | Contribution | Python file | Notebook |
|---|---|---|---|
| 1 | Data preparation, audit, hand normalisation | `preprocessing.py`, `grouping.py`, `audit.py`, `features.py` | `00_preprocessing.ipynb` |
| 2 | Random Forest | `random_forest.py` | `01_random_forest.ipynb` |
| 3 | KNN | `knn.py` | `02_knn.ipynb` |
| 4 | Decision Tree | `decision_tree.py` | `03_decision_tree.ipynb` |
| (shared) | Logistic Regression, SVM | `logistic_regression.py`, `svm.py` | `04_logistic_regression.ipynb`, `05_svm.ipynb` |

Edit the Team table to match who did what.

## How to reproduce (Windows, cmd)

```
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

1. **Prepare the split and audit it**
   ```
   python preprocessing.py
   python audit.py
   ```
2. **Tune each model on training groups** (test stays closed). Each prints its best setting, CV score, train % and validation %. Random Forest needs `--jobs 4` on 16 GB of RAM.
   ```
   python logistic_regression.py
   python knn.py
   python decision_tree.py
   python svm.py
   python random_forest.py --jobs 4
   python compare_models.py
   ```
3. **Open the test set once** for all five frozen pipelines. A lock file (`results/test_opened.json`) stops accidental reruns.
   ```
   python final_test.py
   ```
4. **Check and report**
   ```
   python sanity_checks.py
   python verify_project.py
   python write_report.py
   ```
5. **Predict one sample** (21 rows of `Landmark,X,Y,Z`)
   ```
   python predict.py data\example_landmarks.csv
   python predict.py data\example_landmarks.csv --model logistic_regression
   ```

Notebooks (read the saved results; they do not retrain):
```
pip install -r requirements-notebooks.txt
jupyter lab
```

## Folders

- `data/`: landmark arrays (`landmarks.npz`) and one example sample.
- `prepared/`: v2 split, class counts and overlap audit.
- `results/`: v2 tuned models, CV tables, test results, `REPORT.md`.
- `prepared_v1/`, `results_v1/`: the earlier v1 split and results, kept for the before/after comparison (also tagged `v1-group-holdout` in git).
- `notebooks/`: earlier exploration and the data-leakage investigation.

## Limits

- Signer and session IDs are not in the data, so independence between partitions is checked only for exact copies, timestamps and near-duplicates.
- Linking near-duplicates joins whole videos, so some letters have most of their frames in one partition (`prepared/class_counts.csv`).
- No webcam capture; the project classifies single landmark frames, not motion or sentences.
- The dataset's licence must be checked before public redistribution.

Original repository: https://github.com/Amindra-Edirisuriya/American-Sign-Language-Ditection
