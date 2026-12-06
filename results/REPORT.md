# ASL hand-landmark classification: v2 results

Selected model (by validation macro-F1, fixed before the test set was opened): **SVM (RBF)**, test accuracy 99.61% and test macro-F1 0.9968 on 12,406 test frames.

## What changed from v1

1. **Split (Phase 1).** Frames of the same letter closer than 0.022 (about one video-frame step) are linked into one group, together with the exact-match and 1-second timestamp links. Groups never cross train, validation and test.
2. **Features (Phase 2).** `HandNormalizer` moves the wrist to the origin, scales by palm length and mirrors left hands. It uses only each frame's own landmarks, so it learns nothing across rows.
3. **Models (Phase 3).** Five models, each tuned with 5-fold `StratifiedGroupKFold` on training groups only (macro-F1).
4. **Test (Phase 4).** All five frozen pipelines were scored on the test set once, after the validation selection was saved.

## Data and split

Original frames: 64,376. Exact repeated rows removed: 657. Retained: 63,719 in 5,141 groups; 28 classes, all present in every partition.

| Partition | Frames | Share |
|---|---:|---:|
| train | 38,938 | 61.1% |
| validation | 12,375 | 19.4% |
| test | 12,406 | 19.5% |

## Leakage audit

- Exact vectors shared between partitions: 0.
- Same-class timestamp links crossing partitions: 0 of 29,224.
- Same-class near-duplicate pairs (< 0.022) across partitions: {'train_vs_validation': 0, 'train_vs_test': 0, 'validation_vs_test': 0}.
- Closest same-class distance across partitions: {'train_vs_validation': 0.022002, 'train_vs_test': 0.022027, 'validation_vs_test': 0.022105}.
- Limitation: Zero overlap refers to exact vectors, known SAME-CLASS filename timestamps within the chosen gap, and same-class vectors closer than near_dup. Signer and session identity overlap is not ruled out.

## Five-model comparison

| Model | Best setting | CV macro-F1 (mean ± std) | Train % | Validation % | Validation macro-F1 | Test % | Test macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Random Forest | `{"max_depth": null, "max_features": 0.3, "min_samples_leaf": 2}` | 0.920 ± 0.046 | 99.98 | 86.22 | 0.8839 | 97.78 | 0.9734 |
| KNN | `{"n_neighbors": 3, "weights": "distance"}` | 0.907 ± 0.038 | 100.00 | 94.94 | 0.9473 | 90.24 | 0.9308 |
| Decision Tree | `{"ccp_alpha": 0.0, "max_depth": null, "min_samples_leaf": 1}` | 0.863 ± 0.037 | 100.00 | 72.75 | 0.7818 | 85.38 | 0.8298 |
| Logistic Regression | `{"C": 10}` | 0.918 ± 0.052 | 99.88 | 95.88 | 0.9617 | 98.41 | 0.9861 |
| SVM (RBF) (selected) | `{"C": 1000, "gamma": 0.01}` | 0.937 ± 0.047 | 100.00 | 96.82 | 0.9649 | 99.61 | 0.9968 |

Reading the table:

- Validation and test disagree for several models because each letter comes from only a few recording sessions; which sessions land in each partition changes the difficulty. The CV mean ± std over training groups is the steadiest estimate of accuracy on new sessions.
- Models whose validation macro-F1 differ by less than the CV standard deviation are treated as tied; the selection rule still picks one.
- Settings at the edge of a grid are noted in each model's `cv_results.csv`.

## Test accuracy by timestamp status

| Model | Timestamped sessions | No timestamp |
|---|---:|---:|
| Random Forest | 96.26% of 6,849 | 99.64% of 5,557 |
| KNN | 82.45% of 6,849 | 99.84% of 5,557 |
| Decision Tree | 79.87% of 6,849 | 92.17% of 5,557 |
| Logistic Regression | 97.47% of 6,849 | 99.57% of 5,557 |
| SVM (RBF) | 99.28% of 6,849 | 100.00% of 5,557 |

## Before and after

Each row measures a different scoring population, so the differences are not a measured "amount of leakage".

| Version | Model | Test % | Test %, timestamped sessions |
|---|---|---:|---:|
| Random 80/20 row split (v0) | Random Forest | 99.87 |  |
| Random 80/20 row split (v0) | KNN | 99.85 |  |
| Random 80/20 row split (v0) | SVM | 99.84 |  |
| Random 80/20 row split (v0) | Decision Tree | 99.08 |  |
| Group holdout, raw coordinates (v1) | Random Forest | 68.07 | 33.93 |
| Group holdout, raw coordinates (v1) | KNN | 65.87 | 28.44 |
| Group holdout, raw coordinates (v1) | Decision Tree | 64.71 | 27.30 |
| Near-duplicate groups + normalised hands (v2) | Random Forest | 97.78 | 96.26 |
| Near-duplicate groups + normalised hands (v2) | KNN | 90.24 | 82.45 |
| Near-duplicate groups + normalised hands (v2) | Decision Tree | 85.38 | 79.87 |
| Near-duplicate groups + normalised hands (v2) | Logistic Regression | 98.41 | 97.47 |
| Near-duplicate groups + normalised hands (v2) | SVM (RBF) | 99.61 | 99.28 |

## Sanity controls

- Majority-class baseline test accuracy: 1.18%.
- Decision tree trained on shuffled training labels: 2.67% test accuracy.
- One negative control: permute only training labels, fit a fresh tree, compare with unchanged true test labels. Low performance supports a functioning evaluation path but cannot prove all leakage is absent. Not an inferential permutation test.

## Claims and limits

- Supported: on this dataset and split, the selected model reaches the test score above, with zero exact, timestamp or near-duplicate overlap between partitions.
- Not supported: accuracy for new signers. Signer and session identities are not in the data, so some correlation between partitions may remain.
- Not supported: one algorithm is best in general. Close scores are within the CV spread.
- The test set has now been seen; any further tuning must use training and validation data only.

Data/split SHA-256 fingerprint: `00daf11989dd5d767b1d32f4ae80341f2cb3c622b607587a485a3fa93cfe4237`.
