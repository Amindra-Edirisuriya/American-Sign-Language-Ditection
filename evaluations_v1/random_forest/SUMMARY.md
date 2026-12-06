# Random Forest: evaluation

Computed from the saved prediction files; nothing was retrained or re-scored.

## Test set

| Measure | Value |
|---|---:|
| Accuracy | 0.6807 |
| Balanced accuracy | 0.8119 |
| Precision (macro / weighted) | 0.7239 / 0.6400 |
| Recall (macro / weighted) | 0.8119 / 0.6807 |
| F1 (macro / weighted) | 0.7244 / 0.6121 |
| Cohen's kappa | 0.6696 |
| Matthews correlation | 0.6820 |
| Errors | 3,997 of 12,517 (31.93%) |

### Weakest letters (by F1)

| Letter | Precision | Recall | F1 | Specificity | Support |
|---|---:|---:|---:|---:|---:|
| C | 0.000 | 0.000 | 0.000 | 0.9995 | 550 |
| Confirm | 0.000 | 0.000 | 0.000 | 0.9951 | 1469 |
| F | 0.250 | 0.001 | 0.003 | 0.9997 | 737 |
| A | 0.782 | 0.110 | 0.193 | 0.9981 | 719 |
| D | 0.331 | 0.997 | 0.497 | 0.9459 | 327 |

### Most frequent mistakes

| Actual | Predicted as | Count | Share of that letter |
|---|---|---:|---:|
| Confirm | B | 931 | 63.4% |
| Confirm | V | 532 | 36.2% |
| A | N | 511 | 71.1% |
| C | D | 381 | 69.3% |
| F | D | 271 | 36.8% |
| F | Speak | 253 | 34.3% |
| T | K | 158 | 25.3% |
| C | E | 105 | 19.1% |
| R | K | 103 | 35.8% |
| K | U | 100 | 26.0% |

Heatmaps: `confusion_matrix_test.png` (counts) and `confusion_matrix_test_normalized.png` (each row sums to 1).

## All partitions

| Partition | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | Kappa | MCC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| validation | 0.7411 | 0.8288 | 0.7705 | 0.6983 | 0.7313 | 0.7400 | 3,291 |
| test | 0.6807 | 0.8119 | 0.7244 | 0.6121 | 0.6696 | 0.6820 | 3,997 |
