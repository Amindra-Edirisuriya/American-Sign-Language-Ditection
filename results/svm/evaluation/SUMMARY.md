# SVM (RBF): evaluation

Computed from the saved prediction files; nothing was retrained or re-scored.

## Test set

| Measure | Value |
|---|---:|
| Accuracy | 0.9961 |
| Balanced accuracy | 0.9965 |
| Precision (macro / weighted) | 0.9971 / 0.9961 |
| Recall (macro / weighted) | 0.9965 / 0.9961 |
| F1 (macro / weighted) | 0.9968 / 0.9960 |
| Cohen's kappa | 0.9958 |
| Matthews correlation | 0.9958 |
| Errors | 49 of 12,406 (0.39%) |

### Weakest letters (by F1)

| Letter | Precision | Recall | F1 | Specificity | Support |
|---|---:|---:|---:|---:|---:|
| E | 1.000 | 0.958 | 0.979 | 1.0000 | 552 |
| K | 0.997 | 0.963 | 0.980 | 0.9999 | 349 |
| N | 0.965 | 1.000 | 0.982 | 0.9988 | 391 |
| Confirm | 0.987 | 0.999 | 0.993 | 0.9982 | 1469 |
| B | 0.990 | 1.000 | 0.995 | 0.9996 | 519 |

### Most frequent mistakes

| Actual | Predicted as | Count | Share of that letter |
|---|---|---:|---:|
| E | Confirm | 18 | 3.3% |
| K | N | 9 | 2.6% |
| M | N | 5 | 0.5% |
| E | B | 5 | 0.9% |
| K | T | 3 | 0.9% |
| M | Confirm | 2 | 0.2% |
| M | P | 1 | 0.1% |
| M | D | 1 | 0.1% |
| L | K | 1 | 0.1% |
| K | R | 1 | 0.3% |

Heatmaps: `confusion_matrix_test.png` (counts) and `confusion_matrix_test_normalized.png` (each row sums to 1).

## All partitions

| Partition | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | Kappa | MCC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| validation | 0.9682 | 0.9803 | 0.9649 | 0.9698 | 0.9665 | 0.9667 | 393 |
| test | 0.9961 | 0.9965 | 0.9968 | 0.9960 | 0.9958 | 0.9958 | 49 |
