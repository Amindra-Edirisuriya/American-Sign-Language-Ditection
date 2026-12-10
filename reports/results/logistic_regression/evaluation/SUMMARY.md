# Logistic Regression: evaluation

Computed from the saved prediction files; nothing was retrained or re-scored.

## Test set

| Measure | Value |
|---|---:|
| Accuracy | 0.9841 |
| Balanced accuracy | 0.9900 |
| Precision (macro / weighted) | 0.9842 / 0.9870 |
| Recall (macro / weighted) | 0.9900 / 0.9841 |
| F1 (macro / weighted) | 0.9861 / 0.9845 |
| Cohen's kappa | 0.9832 |
| Matthews correlation | 0.9833 |
| Errors | 197 of 12,406 (1.59%) |

### Weakest letters (by F1)

| Letter | Precision | Recall | F1 | Specificity | Support |
|---|---:|---:|---:|---:|---:|
| N | 0.742 | 1.000 | 0.852 | 0.9887 | 391 |
| M | 1.000 | 0.873 | 0.932 | 1.0000 | 1093 |
| X | 0.937 | 1.000 | 0.967 | 0.9992 | 148 |
| U | 0.997 | 0.954 | 0.975 | 0.9999 | 325 |
| V | 0.961 | 1.000 | 0.980 | 0.9995 | 147 |

### Most frequent mistakes

| Actual | Predicted as | Count | Share of that letter |
|---|---|---:|---:|
| M | N | 134 | 12.3% |
| E | Confirm | 17 | 3.1% |
| U | X | 6 | 1.8% |
| U | V | 5 | 1.5% |
| R | X | 4 | 1.4% |
| K | T | 4 | 1.1% |
| D | O | 4 | 1.2% |
| U | B | 3 | 0.9% |
| M | L | 2 | 0.2% |
| K | R | 2 | 0.6% |

Heatmaps: `confusion_matrix_test.png` (counts) and `confusion_matrix_test_normalized.png` (each row sums to 1).

## All partitions

| Partition | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | Kappa | MCC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 0.9988 | 0.9989 | 0.9988 | 0.9988 | 0.9988 | 0.9988 | 46 |
| validation | 0.9588 | 0.9770 | 0.9617 | 0.9592 | 0.9565 | 0.9570 | 510 |
| test | 0.9841 | 0.9900 | 0.9861 | 0.9845 | 0.9832 | 0.9833 | 197 |
