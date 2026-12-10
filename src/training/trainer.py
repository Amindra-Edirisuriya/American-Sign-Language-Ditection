"""Shared tuning, training and evaluation for all five models (v2).

Phase 3 (default):  tune on TRAINING groups only with StratifiedGroupKFold,
                    refit the best setting on all training rows, score train
                    and validation. The test set is NOT touched.
Phase 4 (--final):  load the saved, frozen pipeline and score the test set once.
"""
import argparse
import importlib.metadata
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from src.common import PREPARED, RESULTS, load_config, load_prepared, pipeline_path, table, write_json
from src.data.audit import audit_arrays
from src.features import HandNormalizer

_TRAINING = load_config('training')
CV_FOLDS = _TRAINING['cv_folds']
CV_SEED = _TRAINING['cv_seed']
SCORING = _TRAINING['scoring']


def build_pipeline(estimator):
    """Same three steps for every model. Grid keys use the 'model__' prefix."""
    return Pipeline([('hand', HandNormalizer()), ('scale', StandardScaler()), ('model', estimator)])


def _load(prepared):
    X, y, ids, t, g, k, tr, va, te, meta = load_prepared(prepared)
    audit_arrays(X, y, t, g, k, tr, va, te, meta['config']['gap_ms'], meta['config'].get('near_dup', 0.0))
    return X, y, ids, t, g, tr, va, te, meta


def _score(pipeline, X, y, idx):
    start = time.perf_counter()
    pred = pipeline.predict(X[idx])
    seconds = time.perf_counter() - start
    return pred, dict(samples=len(idx), accuracy_pct=100 * accuracy_score(y[idx], pred),
                      macro_f1=f1_score(y[idx], pred, average='macro'),
                      errors=int(np.sum(y[idx] != pred)), predict_seconds=seconds)


def _save_predictions(path, ids, y, g, t, idx, pred):
    table(path, [dict(sample_id=ids[i], actual=y[i], predicted=p, correct=bool(y[i] == p),
                      group_id=int(g[i]), timestamp_known=bool(t[i] >= 0)) for i, p in zip(idx, pred)])


def _plain(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if value is None or isinstance(value, (int, float, str, bool)): return value
    return str(value)


def tune_and_fit(name, estimator, grid, prepared=PREPARED, output=RESULTS, n_jobs=-1):
    X, y, ids, t, g, tr, va, te, meta = _load(prepared)
    out = Path(output) / name
    out.mkdir(parents=True, exist_ok=True)
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    search = GridSearchCV(build_pipeline(estimator), {'model__' + k: v for k, v in grid.items()},
                          cv=cv, scoring=SCORING, n_jobs=n_jobs, return_train_score=True, refit=True, error_score='raise')
    tick = time.perf_counter()
    search.fit(X[tr], y[tr], groups=g[tr])          # training rows and their groups ONLY
    tune_seconds = time.perf_counter() - tick
    r = search.cv_results_
    rows = []
    for i in range(len(r['params'])):
        row = {k.replace('model__', ''): _plain(v) for k, v in r['params'][i].items()}
        row.update(rank=int(r['rank_test_score'][i]),
                   cv_macro_f1_mean=float(r['mean_test_score'][i]), cv_macro_f1_std=float(r['std_test_score'][i]),
                   train_macro_f1_mean=float(r['mean_train_score'][i]),
                   overfit_gap=float(r['mean_train_score'][i] - r['mean_test_score'][i]),
                   fit_seconds=float(r['mean_fit_time'][i]))
        rows.append(row)
    table(out / 'cv_results.csv', sorted(rows, key=lambda row: row['rank']))
    best = search.best_estimator_                   # refit on ALL training rows with the best setting
    b = search.best_index_
    scores = {}
    for part, idx in (('train', tr), ('validation', va)):
        pred, scores[part] = _score(best, X, y, idx)
        _save_predictions(out / f'{part}_predictions.csv', ids, y, g, t, idx, pred)
    versions = {p: importlib.metadata.version(p) for p in ['numpy', 'scipy', 'scikit-learn', 'joblib', 'threadpoolctl']}
    result = dict(model=name, protocol=meta['config']['protocol'], fingerprint=meta['fingerprint'],
                  tuning=dict(cv=f'StratifiedGroupKFold({CV_FOLDS}, shuffle=True, random_state={CV_SEED}) on training groups',
                              scoring=SCORING, settings_tried=len(rows),
                              grid={k: [_plain(v) for v in vals] for k, vals in grid.items()},
                              best_params={k.replace('model__', ''): _plain(v) for k, v in search.best_params_.items()},
                              cv_macro_f1_mean=float(r['mean_test_score'][b]), cv_macro_f1_std=float(r['std_test_score'][b]),
                              train_macro_f1_mean=float(r['mean_train_score'][b]), tune_seconds=tune_seconds),
                  scores=scores, test_opened=False,
                  estimator_params={k: _plain(v) for k, v in best.named_steps['model'].get_params().items()},
                  versions=versions, python=platform.python_version())
    model_file = pipeline_path(name, output)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, model_file, compress=3)
    write_json(out / 'metrics.json', result)
    print(f"{name}: best {result['tuning']['best_params']} | CV macro-F1 "
          f"{result['tuning']['cv_macro_f1_mean']:.4f} +/- {result['tuning']['cv_macro_f1_std']:.4f} | "
          f"train acc {scores['train']['accuracy_pct']:.2f}% | validation acc {scores['validation']['accuracy_pct']:.2f}% "
          f"(macro-F1 {scores['validation']['macro_f1']:.4f}) | {tune_seconds:.0f}s", flush=True)
    return result


def final_test(name, prepared=PREPARED, output=RESULTS):
    """Phase 4 only: score the frozen pipeline on the test set. No refitting."""
    X, y, ids, t, g, tr, va, te, meta = _load(prepared)
    out = Path(output) / name
    result = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
    if result['fingerprint'] != meta['fingerprint']:
        raise ValueError(f'{name}: metrics belong to another split. Rerun tuning first.')
    pipeline = joblib.load(pipeline_path(name, output))
    pred, score = _score(pipeline, X, y, te)
    result['scores']['test'] = score
    labels = meta['classes']
    report = classification_report(y[te], pred, labels=labels, output_dict=True, zero_division=0)
    write_json(out / 'classification_report.json', report)
    table(out / 'classification_report.csv', [dict(label=l, **report[l]) for l in labels])
    matrix = confusion_matrix(y[te], pred, labels=labels)
    table(out / 'confusion_matrix.csv', [dict(actual=l, **dict(zip(labels, row.tolist()))) for l, row in zip(labels, matrix)])
    _save_predictions(out / 'test_predictions.csv', ids, y, g, t, te, pred)
    subgroup = []
    for status, mask in (('timestamped_sessions', t[te] >= 0), ('no_timestamp', t[te] < 0)):
        n = int(mask.sum())
        subgroup.append(dict(group=status, samples=n, errors=int(np.sum(y[te][mask] != pred[mask])),
                             accuracy_pct=100 * accuracy_score(y[te][mask], pred[mask]) if n else None))
    table(out / 'timestamp_status_scores.csv', subgroup)
    result.update(test_opened=True, timestamp_status_scores=subgroup,
                  train_test_gap_pp=result['scores']['train']['accuracy_pct'] - score['accuracy_pct'],
                  test_macro_f1=report['macro avg']['f1-score'], test_weighted_f1=report['weighted avg']['f1-score'])
    write_json(out / 'metrics.json', result)
    print(f"{name}: TEST accuracy {score['accuracy_pct']:.2f}% | macro-F1 {score['macro_f1']:.4f}", flush=True)
    return result


def cli(name, estimator, grid):
    p = argparse.ArgumentParser(description=f'Tune and evaluate {name} (test stays closed unless --final).')
    p.add_argument('--prepared', type=Path, default=PREPARED)
    p.add_argument('--output', type=Path, default=RESULTS)
    p.add_argument('--jobs', type=int, default=-1, help='CPU cores for tuning (-1 = all)')
    p.add_argument('--final', action='store_true', help='Phase 4 only: score the saved pipeline on the test set')
    a = p.parse_args()
    if a.final:
        final_test(name, a.prepared, a.output)
    else:
        tune_and_fit(name, estimator, grid, a.prepared, a.output, a.jobs)
