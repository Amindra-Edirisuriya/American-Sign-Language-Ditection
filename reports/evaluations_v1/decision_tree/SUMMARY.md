# Decision Tree: evaluation

Computed from the saved prediction files; nothing was retrained or re-scored.

## Test set

| Measure | Value |
|---|---:|
| Accuracy | 0.6471 |
| Balanced accuracy | 0.7921 |
| Precision (macro / weighted) | 0.7445 / 0.6709 |
| Recall (macro / weighted) | 0.7921 / 0.6471 |
| F1 (macro / weighted) | 0.7133 / 0.5896 |
| Cohen's kappa | 0.6352 |
| Matthews correlation | 0.6470 |
| Errors | 4,417 of 12,517 (35.29%) |

### Weakest letters (by F1)

| Letter | Precision | Recall | F1 | Specificity | Support |
|---|---:|---:|---:|---:|---:|
| Confirm | 0.000 | 0.000 | 0.000 | 0.9951 | 1469 |
| F | 0.714 | 0.007 | 0.013 | 0.9998 | 737 |
| H | 0.983 | 0.144 | 0.251 | 0.9998 | 812 |
| A | 0.473 | 0.197 | 0.279 | 0.9866 | 719 |
| K | 0.297 | 0.756 | 0.426 | 0.9432 | 385 |

### Most frequent mistakes

| Actual | Predicted as | Count | Share of that letter |
|---|---|---:|---:|
| F | E | 671 | 91.0% |
| A | N | 542 | 75.4% |
| Confirm | K | 510 | 34.7% |
| Confirm | B | 439 | 29.9% |
| H | P | 298 | 36.7% |
| Confirm | N | 267 | 18.2% |
| H | G | 255 | 31.4% |
| T | A | 158 | 25.3% |
| Confirm | E | 127 | 8.6% |
| Confirm | R | 106 | 7.2% |

Heatmaps: `confusion_matrix_test.png` (counts) and `confusion_matrix_test_normalized.png` (each row sums to 1).

## All partitions

| Partition | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | Kappa | MCC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| validation | 0.6377 | 0.7620 | 0.6744 | 0.5723 | 0.6254 | 0.6386 | 4,606 |
| test | 0.6471 | 0.7921 | 0.7133 | 0.5896 | 0.6352 | 0.6470 | 4,417 |
