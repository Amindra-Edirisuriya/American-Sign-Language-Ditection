# Decision Tree: evaluation

Computed from the saved prediction files; nothing was retrained or re-scored.

## Test set

| Measure | Value |
|---|---:|
| Accuracy | 0.8538 |
| Balanced accuracy | 0.8675 |
| Precision (macro / weighted) | 0.8428 / 0.8974 |
| Recall (macro / weighted) | 0.8675 / 0.8538 |
| F1 (macro / weighted) | 0.8298 / 0.8518 |
| Cohen's kappa | 0.8459 |
| Matthews correlation | 0.8487 |
| Errors | 1,814 of 12,406 (14.62%) |

### Weakest letters (by F1)

| Letter | Precision | Recall | F1 | Specificity | Support |
|---|---:|---:|---:|---:|---:|
| X | 0.096 | 0.182 | 0.126 | 0.9792 | 148 |
| B | 0.359 | 0.116 | 0.175 | 0.9910 | 519 |
| L | 1.000 | 0.279 | 0.437 | 1.0000 | 727 |
| U | 0.304 | 0.880 | 0.452 | 0.9459 | 325 |
| W | 0.450 | 1.000 | 0.621 | 0.9964 | 36 |

### Most frequent mistakes

| Actual | Predicted as | Count | Share of that letter |
|---|---|---:|---:|
| B | U | 446 | 85.9% |
| L | X | 255 | 35.1% |
| S | N | 233 | 26.6% |
| L | V | 96 | 13.2% |
| Confirm | B | 83 | 5.7% |
| L | U | 79 | 10.9% |
| L | T | 73 | 10.0% |
| R | U | 57 | 20.3% |
| X | T | 52 | 35.1% |
| K | U | 52 | 14.9% |

Heatmaps: `confusion_matrix_test.png` (counts) and `confusion_matrix_test_normalized.png` (each row sums to 1).

## All partitions

| Partition | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | Kappa | MCC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| validation | 0.7275 | 0.8397 | 0.7818 | 0.7201 | 0.7148 | 0.7231 | 3,372 |
| test | 0.8538 | 0.8675 | 0.8298 | 0.8518 | 0.8459 | 0.8487 | 1,814 |
