# Evaluations: all five models

Everything here is produced by `python -m src.evaluation.make_evaluations`. Confusion matrices and measures come from the
saved prediction files (nothing retrained). Learning curves refit each tuned pipeline on 5%–100% of the
training rows with 5-fold group cross-validation; the validation and test sets are not used for them.

## Test results

| Model | Accuracy | Balanced acc. | Macro precision | Macro recall | Macro F1 | Kappa | MCC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9778 | 0.9745 | 0.9759 | 0.9745 | 0.9734 | 0.9765 | 0.9766 | 276 |
| KNN | 0.9024 | 0.9541 | 0.9238 | 0.9541 | 0.9308 | 0.8973 | 0.9046 | 1,211 |
| Decision Tree | 0.8538 | 0.8675 | 0.8428 | 0.8675 | 0.8298 | 0.8459 | 0.8487 | 1,814 |
| Logistic Regression | 0.9841 | 0.9900 | 0.9842 | 0.9900 | 0.9861 | 0.9832 | 0.9833 | 197 |
| SVM (RBF) | 0.9961 | 0.9965 | 0.9971 | 0.9965 | 0.9968 | 0.9958 | 0.9958 | 49 |

## Learning curves (accuracy at 100% of the training rows)

| Model | Training | Cross-validation | Gap | CV gain from 50% to 100% |
|---|---:|---:|---:|---:|
| Random Forest | 0.9998 | 0.9052 ± 0.0683 | 0.0946 | +0.0648 |
| KNN | 1.0000 | 0.8857 ± 0.0508 | 0.1143 | +0.0262 |
| Decision Tree | 1.0000 | 0.8489 ± 0.0601 | 0.1511 | +0.1302 |
| Logistic Regression | 0.9990 | 0.8847 ± 0.0869 | 0.1143 | +0.0054 |
| SVM (RBF) | 1.0000 | 0.9128 ± 0.0627 | 0.0872 | +0.0102 |

A large gap means the model fits the training data much better than new signers/sessions.
A cross-validation curve that is still rising at 100% means more data would likely help.

## Files

- `learning_curves_all_models.png`: all learning curves on one page
- `evaluation_summary.csv`: every measure for every model and partition

### Random Forest (`random_forest/`)

- `learning_curve.png` / `learning_curve.csv`
- `confusion_matrix_{train,validation,test}.png` and `_normalized.png`, with matching `.csv` files
- `per_class_*.csv`, `top_confusions_*.csv`, `metrics_by_partition.csv`, `SUMMARY.md`

### KNN (`knn/`)

- `learning_curve.png` / `learning_curve.csv`
- `confusion_matrix_{train,validation,test}.png` and `_normalized.png`, with matching `.csv` files
- `per_class_*.csv`, `top_confusions_*.csv`, `metrics_by_partition.csv`, `SUMMARY.md`

### Decision Tree (`decision_tree/`)

- `learning_curve.png` / `learning_curve.csv`
- `confusion_matrix_{train,validation,test}.png` and `_normalized.png`, with matching `.csv` files
- `per_class_*.csv`, `top_confusions_*.csv`, `metrics_by_partition.csv`, `SUMMARY.md`

### Logistic Regression (`logistic_regression/`)

- `learning_curve.png` / `learning_curve.csv`
- `confusion_matrix_{train,validation,test}.png` and `_normalized.png`, with matching `.csv` files
- `per_class_*.csv`, `top_confusions_*.csv`, `metrics_by_partition.csv`, `SUMMARY.md`

### SVM (RBF) (`svm/`)

- `learning_curve.png` / `learning_curve.csv`
- `confusion_matrix_{train,validation,test}.png` and `_normalized.png`, with matching `.csv` files
- `per_class_*.csv`, `top_confusions_*.csv`, `metrics_by_partition.csv`, `SUMMARY.md`
