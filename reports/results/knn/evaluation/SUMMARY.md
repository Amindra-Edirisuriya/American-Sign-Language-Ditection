# KNN: evaluation

Computed from the saved prediction files; nothing was retrained or re-scored.

## Test set

| Measure | Value |
|---|---:|
| Accuracy | 0.9024 |
| Balanced accuracy | 0.9541 |
| Precision (macro / weighted) | 0.9238 / 0.8791 |
| Recall (macro / weighted) | 0.9541 / 0.9024 |
| F1 (macro / weighted) | 0.9308 / 0.8837 |
| Cohen's kappa | 0.8973 |
| Matthews correlation | 0.9046 |
| Errors | 1,211 of 12,406 (9.76%) |

### Weakest letters (by F1)

| Letter | Precision | Recall | F1 | Specificity | Support |
|---|---:|---:|---:|---:|---:|
| M | 0.000 | 0.000 | 0.000 | 1.0000 | 1093 |
| N | 0.265 | 1.000 | 0.419 | 0.9097 | 391 |
| K | 0.963 | 0.811 | 0.880 | 0.9991 | 349 |
| R | 0.849 | 1.000 | 0.918 | 0.9959 | 281 |
| V | 0.936 | 1.000 | 0.967 | 0.9992 | 147 |

### Most frequent mistakes

| Actual | Predicted as | Count | Share of that letter |
|---|---|---:|---:|
| M | N | 1083 | 99.1% |
| K | R | 48 | 13.8% |
| L | K | 11 | 1.5% |
| L | V | 9 | 1.2% |
| E | B | 9 | 1.6% |
| K | T | 7 | 2.0% |
| K | X | 5 | 1.4% |
| M | T | 4 | 0.4% |
| E | Confirm | 4 | 0.7% |
| U | X | 3 | 0.9% |

Heatmaps: `confusion_matrix_test.png` (counts) and `confusion_matrix_test_normalized.png` (each row sums to 1).

## All partitions

| Partition | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | Kappa | MCC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| validation | 0.9494 | 0.9665 | 0.9473 | 0.9495 | 0.9466 | 0.9472 | 626 |
| test | 0.9024 | 0.9541 | 0.9308 | 0.8837 | 0.8973 | 0.9046 | 1,211 |
