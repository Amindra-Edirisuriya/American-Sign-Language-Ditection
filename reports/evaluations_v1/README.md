# Evaluations: v1 models (kept for the before/after comparison)

Produced by `python -m src.evaluation.make_evaluations --v1` from `reports/results_v1/` and the v1 split `data/processed_v1/`
(git tag `v1-group-holdout`). v1 trained Random Forest, KNN and Decision Tree on **raw camera coordinates**
(StandardScaler only, default settings, no tuning) with groups built from exact matches and 1 s timestamp
links. Frames without timestamps were still split one by one, so many v1 test frames had a near-twin in
training. Confusion matrices and measures come from the saved v1 prediction files (nothing retrained).
The final models are in `../evaluations/`.

## v1 test results

| Model | Accuracy | Balanced acc. | Macro precision | Macro recall | Macro F1 | Kappa | MCC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.6807 | 0.8119 | 0.7239 | 0.8119 | 0.7244 | 0.6696 | 0.6820 | 3,997 |
| KNN | 0.6587 | 0.7961 | 0.7126 | 0.7961 | 0.7165 | 0.6468 | 0.6618 | 4,272 |
| Decision Tree | 0.6471 | 0.7921 | 0.7445 | 0.7921 | 0.7133 | 0.6352 | 0.6470 | 4,417 |

## v1 by partition (accuracy)

| Model | Train | Validation | Test | Train - test gap |
|---|---:|---:|---:|---:|
| Random Forest | 1.0000 | 0.7411 | 0.6807 | 0.3193 |
| KNN | 0.9991 | 0.7852 | 0.6587 | 0.3404 |
| Decision Tree | 1.0000 | 0.6377 | 0.6471 | 0.3529 |

## v1 on unseen recording sessions

v1 test frames split by whether they came from a timestamped recording session (whole sessions held out)
or not (frames split one by one, so near-twins of training frames). From `reports/results_v1/<model>/timestamp_status_scores.csv`.

| Model | Timestamped sessions (unseen) | Frames without timestamp |
|---|---:|---:|
| Random Forest | 33.93% (5,644 frames) | 96.10% (6,873 frames) |
| KNN | 28.44% (5,644 frames) | 96.61% (6,873 frames) |
| Decision Tree | 27.30% (5,644 frames) | 95.43% (6,873 frames) |

About 96% on frames that have near-twins in training, about 30% on new sessions: raw camera coordinates
do not carry over to new recording sessions. v2 fixed this with hand-normalised features (`src/features/hand_normalizer.py`).

## v1 learning curves (accuracy at 100% of the training rows)

| Model | Training | Cross-validation | Gap | CV gain from 50% to 100% |
|---|---:|---:|---:|---:|
| Random Forest | 1.0000 | 0.6838 ± 0.0623 | 0.3162 | +0.0403 |
| KNN | 0.9991 | 0.6588 ± 0.0192 | 0.3402 | +0.0196 |
| Decision Tree | 1.0000 | 0.6873 ± 0.0683 | 0.3127 | +0.0516 |

Same method as the final learning curves (each v1 pipeline refitted on 5%–100% of the v1 training rows,
5-fold StratifiedGroupKFold on the v1 groups). Training accuracy stays near 100% while CV accuracy only
climbs from about 0.52–0.56 (5% of the rows) to 0.66–0.69 (100%): a gap of about 0.31–0.35 remains,
compared with about 0.09–0.15 for the final models.

## v1 compared with the final models (test set)

Each version is scored on its own test set (the v2 split is stricter: it also keeps near-duplicates together).

| Model | v1 accuracy | Final accuracy | Change | v1 macro F1 | Final macro F1 | Change |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.6807 | 0.9778 | +0.2971 | 0.7244 | 0.9734 | +0.2490 |
| KNN | 0.6587 | 0.9024 | +0.2437 | 0.7165 | 0.9308 | +0.2142 |
| Decision Tree | 0.6471 | 0.8538 | +0.2067 | 0.7133 | 0.8298 | +0.1165 |

Logistic Regression and SVM were added in v2, so they have no v1 counterpart.

## Files

- `learning_curves_all_models.png`: the three v1 learning curves on one page
- `evaluation_summary.csv`: every measure for every v1 model and partition
- `v1_vs_final.csv`: the comparison table above

### Random Forest (`random_forest/`)

- `learning_curve.png` / `learning_curve.csv`
- `confusion_matrix_{train,validation,test}.png` and `_normalized.png`, with matching `.csv` files
- `per_class_*.csv`, `top_confusions_*.csv`, `metrics_by_partition.csv`, `SUMMARY.md`
- `timestamp_status_scores.csv`: accuracy on unseen sessions vs frames without timestamp

### KNN (`knn/`)

- `learning_curve.png` / `learning_curve.csv`
- `confusion_matrix_{train,validation,test}.png` and `_normalized.png`, with matching `.csv` files
- `per_class_*.csv`, `top_confusions_*.csv`, `metrics_by_partition.csv`, `SUMMARY.md`
- `timestamp_status_scores.csv`: accuracy on unseen sessions vs frames without timestamp

### Decision Tree (`decision_tree/`)

- `learning_curve.png` / `learning_curve.csv`
- `confusion_matrix_{train,validation,test}.png` and `_normalized.png`, with matching `.csv` files
- `per_class_*.csv`, `top_confusions_*.csv`, `metrics_by_partition.csv`, `SUMMARY.md`
- `timestamp_status_scores.csv`: accuracy on unseen sessions vs frames without timestamp
