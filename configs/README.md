# configs/

Settings that the code reads at run time. Changing them changes what the next run does; the saved
models and results in `models/` and `reports/` stay as they are until you rerun the pipeline.

| File | Read by | What it holds |
|---|---|---|
| `preprocessing.json` | `src/data/preprocessing.py` | Timestamp gap and near-duplicate distance that link frames into groups; folds and seeds of the test and validation split |
| `training.json` | `src/training/trainer.py` | Cross-validation folds, seed and scoring used for tuning |
| `models.json` | `src/models/*.py` | Hyperparameter grid searched for each model |

Grid notes: Random Forest `max_depth`/`min_samples_leaf` (shallower trees and bigger leaves memorise less),
`max_features` (features tried per split); KNN `n_neighbors`, `weights` (`distance` trusts closer neighbours more);
Decision Tree `ccp_alpha` (cost-complexity pruning strength); Logistic Regression `C` (small C = strong L2 penalty);
SVM `C` (wide margin vs fitting every training frame) and `gamma` (reach of one support vector). `null` means no limit.
