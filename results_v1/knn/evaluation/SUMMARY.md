# KNN: evaluation

Computed from the saved prediction files; nothing was retrained or re-scored.

## Test set

| Measure | Value |
|---|---:|
| Accuracy | 0.6587 |
| Balanced accuracy | 0.7961 |
| Precision (macro / weighted) | 0.7126 / 0.6464 |
| Recall (macro / weighted) | 0.7961 / 0.6587 |
| F1 (macro / weighted) | 0.7165 / 0.5956 |
| Cohen's kappa | 0.6468 |
| Matthews correlation | 0.6618 |
| Errors | 4,272 of 12,517 (34.13%) |

### Weakest letters (by F1)

| Letter | Precision | Recall | F1 | Specificity | Support |
|---|---:|---:|---:|---:|---:|
| A | 0.000 | 0.000 | 0.000 | 0.9858 | 719 |
| C | 0.000 | 0.000 | 0.000 | 0.9970 | 550 |
| F | 0.000 | 0.000 | 0.000 | 0.9997 | 737 |
| Confirm | 0.538 | 0.005 | 0.009 | 0.9995 | 1469 |
| B | 0.232 | 0.998 | 0.377 | 0.8631 | 499 |

### Most frequent mistakes

| Actual | Predicted as | Count | Share of that letter |
|---|---|---:|---:|
| Confirm | B | 971 | 66.1% |
| F | B | 619 | 84.0% |
| A | N | 525 | 73.0% |
| C | D | 464 | 84.4% |
| Confirm | V | 439 | 29.9% |
| K | U | 171 | 44.4% |
| H | A | 167 | 20.6% |
| T | K | 129 | 20.6% |
| A | S | 107 | 14.9% |
| T | I | 101 | 16.2% |

Heatmaps: `confusion_matrix_test.png` (counts) and `confusion_matrix_test_normalized.png` (each row sums to 1).

## All partitions

| Partition | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | Kappa | MCC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 0.9991 | 0.9990 | 0.9991 | 0.9991 | 0.9990 | 0.9990 | 36 |
| validation | 0.7852 | 0.8620 | 0.8026 | 0.7386 | 0.7773 | 0.7880 | 2,730 |
| test | 0.6587 | 0.7961 | 0.7165 | 0.5956 | 0.6468 | 0.6618 | 4,272 |
