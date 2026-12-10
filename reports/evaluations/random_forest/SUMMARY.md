# Random Forest: evaluation

Computed from the saved prediction files; nothing was retrained or re-scored.

## Test set

| Measure | Value |
|---|---:|
| Accuracy | 0.9778 |
| Balanced accuracy | 0.9745 |
| Precision (macro / weighted) | 0.9759 / 0.9820 |
| Recall (macro / weighted) | 0.9745 / 0.9778 |
| F1 (macro / weighted) | 0.9734 / 0.9784 |
| Cohen's kappa | 0.9765 |
| Matthews correlation | 0.9766 |
| Errors | 276 of 12,406 (2.22%) |

### Weakest letters (by F1)

| Letter | Precision | Recall | F1 | Specificity | Support |
|---|---:|---:|---:|---:|---:|
| U | 0.644 | 0.948 | 0.767 | 0.9859 | 325 |
| R | 0.862 | 0.801 | 0.830 | 0.9970 | 281 |
| K | 1.000 | 0.759 | 0.863 | 1.0000 | 349 |
| B | 0.993 | 0.863 | 0.924 | 0.9997 | 519 |
| X | 0.961 | 1.000 | 0.980 | 0.9995 | 148 |

### Most frequent mistakes

| Actual | Predicted as | Count | Share of that letter |
|---|---|---:|---:|
| B | U | 69 | 13.3% |
| R | U | 56 | 19.9% |
| K | U | 45 | 12.9% |
| K | R | 24 | 6.9% |
| L | T | 22 | 3.0% |
| U | R | 12 | 3.7% |
| K | N | 9 | 2.6% |
| L | G | 5 | 0.7% |
| U | X | 3 | 0.9% |
| M | N | 3 | 0.3% |

Heatmaps: `confusion_matrix_test.png` (counts) and `confusion_matrix_test_normalized.png` (each row sums to 1).

## All partitions

| Partition | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | Kappa | MCC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 0.9998 | 0.9998 | 0.9998 | 0.9998 | 0.9998 | 0.9998 | 8 |
| validation | 0.8622 | 0.9190 | 0.8839 | 0.8630 | 0.8553 | 0.8603 | 1,705 |
| test | 0.9778 | 0.9745 | 0.9734 | 0.9784 | 0.9765 | 0.9766 | 276 |
