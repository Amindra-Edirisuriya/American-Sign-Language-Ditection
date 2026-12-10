"""Collect every evaluation result into one folder, reports/evaluations/, and add learning curves.

Learning curves
  Each model's tuned pipeline (reports/results/<model>/pipeline.joblib) is cloned UNFITTED, so the same
  hyper-parameters are used, and refitted on growing parts of the TRAINING rows only:
  StratifiedGroupKFold(5, shuffle=True, random_state=42) on training groups, the same CV as tuning.
  In every fold the training part is cut down to 5% ... 100% by adding whole groups in a fixed random
  order (so near-duplicates never end up on both sides). Scores: accuracy and macro-F1 on the rows the
  model was fitted on (training score) and on the held-out fold (cross-validation score).
  The validation and test sets are NOT used, so the "test opened once" rule still holds.
  Results are cached in reports/results/<model>/learning_curve.csv; use --redo to compute them again.

Output: reports/evaluations/
  README.md                                 index and table of all models
  evaluation_summary.csv                    every measure, every model and partition
  learning_curves_all_models.png            all five learning curves side by side
  <model>/confusion_matrix_<part>.png       counts heatmap for train, validation and test
  <model>/confusion_matrix_<part>_normalized.png   row-normalised heatmap (= recall per letter)
  <model>/confusion_matrix_*.csv, per_class_*.csv, top_confusions_*.csv, metrics_by_partition.csv, SUMMARY.md
  <model>/learning_curve.png, learning_curve.csv

v1 (--v1): the same evaluation for the earlier v1 models (reports/results_v1/, split data/processed_v1/: raw coordinates,
  groups from exact matches + 1 s timestamp links only), written separately to reports/evaluations_v1/, with a
  v1-vs-final comparison and the v1 scores on unseen recording sessions. Learning-curve cache:
  reports/results_v1/<model>/learning_curve.csv.

Usage:
  python -m src.evaluation.make_evaluations              # all five models (learning curves take a while the first time)
  python -m src.evaluation.make_evaluations --redo       # recompute the learning curves
  python -m src.evaluation.make_evaluations --v1         # the three v1 models -> reports/evaluations_v1/
"""
import argparse
import csv
import shutil
import time
import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from src.common import PREPARED, PREPARED_V1, REPORTS, RESULTS, RESULTS_V1, MODEL_NAMES, PARTITIONS, load_prepared, pipeline_path, table
from src.evaluation.evaluate_models import NAMES, evaluate, heatmap, read_predictions
from src.training.trainer import CV_FOLDS, CV_SEED

OUT = REPORTS / 'evaluations'
OUT_V1 = REPORTS / 'evaluations_v1'
FRACTIONS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


def _subset(train_idx, groups, fraction, seed):
    """Whole groups in a fixed random order until `fraction` of the fold's training rows is reached."""
    if fraction >= 1:
        return train_idx
    order = np.random.default_rng(seed).permutation(np.unique(groups[train_idx]))
    target = int(round(fraction * len(train_idx)))
    sizes = {gid: n for gid, n in zip(*np.unique(groups[train_idx], return_counts=True))}
    keep, total = set(), 0
    for gid in order:
        if total >= target:
            break
        keep.add(gid); total += sizes[gid]
    return train_idx[np.isin(groups[train_idx], list(keep))]


def _fit_score(template, X, y, groups, labels, fold, train_idx, test_idx, fraction):
    sub = _subset(train_idx, groups, fraction, seed=CV_SEED + fold)
    model = clone(template)
    tick = time.perf_counter()
    model.fit(X[sub], y[sub])
    fit_seconds = time.perf_counter() - tick
    row = dict(fold=fold, fraction=fraction, train_samples=len(sub), fit_seconds=fit_seconds)
    for name, idx in (('train', sub), ('cv', test_idx)):
        pred = model.predict(X[idx])
        row[f'{name}_accuracy'] = accuracy_score(y[idx], pred)
        row[f'{name}_macro_f1'] = f1_score(y[idx], pred, labels=labels, average='macro', zero_division=0)
    return row


def learning_curve(model, X, y, groups, train, labels, redo, results=RESULTS):
    cache = results / model / 'learning_curve.csv'
    if cache.exists() and not redo:
        with cache.open(newline='', encoding='utf-8') as f:
            return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    template = joblib.load(pipeline_path(model, results))
    Xt, yt, gt = X[train], y[train], groups[train]
    folds = list(StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED).split(Xt, yt, gt))
    tick = time.perf_counter()
    raw = Parallel(n_jobs=-1)(delayed(_fit_score)(template, Xt, yt, gt, labels, f, tr, te, fr)
                              for f, (tr, te) in enumerate(folds) for fr in FRACTIONS)
    rows = []
    for fr in FRACTIONS:
        part = [r for r in raw if r['fraction'] == fr]
        row = dict(fraction=fr, train_samples=float(np.mean([r['train_samples'] for r in part])))
        for key in ('train_accuracy', 'cv_accuracy', 'train_macro_f1', 'cv_macro_f1', 'fit_seconds'):
            vals = np.array([r[key] for r in part])
            row[f'{key}_mean'], row[f'{key}_std'] = float(vals.mean()), float(vals.std())
        rows.append(row)
    table(cache, rows)
    print(f'{NAMES[model]:20s} learning curve: {time.perf_counter() - tick:.0f}s | at 100%: train acc '
          f"{rows[-1]['train_accuracy_mean']:.4f}, CV acc {rows[-1]['cv_accuracy_mean']:.4f}", flush=True)
    return rows


def plot_curve(ax, rows, title, metric='accuracy'):
    n = np.array([r['train_samples'] for r in rows])
    for key, label, color in (('train', 'Training score', '#1f77b4'), ('cv', 'Cross-validation score', '#d62728')):
        m = np.array([r[f'{key}_{metric}_mean'] for r in rows]); s = np.array([r[f'{key}_{metric}_std'] for r in rows])
        ax.plot(n, m, 'o-', color=color, label=label)
        ax.fill_between(n, m - s, m + s, color=color, alpha=0.15)
    ax.set_title(title); ax.set_xlabel('Training samples'); ax.set_ylabel(metric.replace('_', ' ').replace('macro f1', 'macro F1').capitalize())
    ax.grid(alpha=0.3); ax.set_ylim(min(0.5, ax.get_ylim()[0]), 1.01); ax.legend(loc='lower right')


def save_curve_png(model, rows, path, prefix=''):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_curve(axes[0], rows, 'Accuracy', 'accuracy')
    plot_curve(axes[1], rows, 'Macro F1', 'macro_f1')
    fig.suptitle(f'{prefix}{NAMES[model]}: learning curve (5-fold group CV on training data, mean ± 1 std)')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def save_overview_png(curves, path, title='Learning curves'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n_rows = -(-(len(curves) + 1) // 3)
    fig, axes = plt.subplots(n_rows, 3, figsize=(18, 5 * n_rows))
    axes = list(axes.flat)
    for ax, (model, rows) in zip(axes, curves.items()):
        plot_curve(ax, rows, NAMES[model])
    for ax in axes[len(curves) + 1:]:
        ax.set_visible(False)
    ax = axes[len(curves)]
    for model, rows in curves.items():
        ax.plot([r['train_samples'] for r in rows], [r['cv_accuracy_mean'] for r in rows], 'o-', label=NAMES[model])
    ax.set_title('Cross-validation accuracy, all models'); ax.set_xlabel('Training samples'); ax.set_ylabel('Accuracy')
    ax.grid(alpha=0.3); ax.legend(loc='lower right')
    fig.suptitle(f'{title} (accuracy, 5-fold group CV on training data, mean ± 1 std)', fontsize=14)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def collect(model, labels, results=RESULTS, out=OUT, prefix=''):
    src, dst = results / model / 'evaluation', out / model
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.suffix in ('.csv', '.md'):
            shutil.copy2(f, dst / f.name)
    for part in PARTITIONS:
        pred = read_predictions(model, part, results)
        if pred is None:
            continue
        cm = confusion_matrix(*pred, labels=labels)
        with np.errstate(invalid='ignore', divide='ignore'):
            cm_norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
        heatmap(cm, labels, f'{prefix}{NAMES[model]}: {part} confusion matrix (counts)', dst / f'confusion_matrix_{part}.png', False)
        heatmap(cm_norm, labels, f'{prefix}{NAMES[model]}: {part} confusion matrix (row-normalised = recall)',
                dst / f'confusion_matrix_{part}_normalized.png', True)


def write_index(summary, curves):
    test = {r['model']: r for r in summary if r['partition'] == 'test'}
    md = ['# Evaluations: all five models', '',
          'Everything here is produced by `python -m src.evaluation.make_evaluations`. Confusion matrices and measures come from the',
          'saved prediction files (nothing retrained). Learning curves refit each tuned pipeline on 5%–100% of the',
          'training rows with 5-fold group cross-validation; the validation and test sets are not used for them.', '',
          '## Test results', '',
          '| Model | Accuracy | Balanced acc. | Macro precision | Macro recall | Macro F1 | Kappa | MCC | Errors |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in curves:
        r = test.get(m)
        if r:
            md.append(f"| {NAMES[m]} | {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | {r['precision_macro']:.4f} | "
                      f"{r['recall_macro']:.4f} | {r['f1_macro']:.4f} | {r['cohen_kappa']:.4f} | {r['matthews_corrcoef']:.4f} | {r['errors']:,} |")
    md += ['', '## Learning curves (accuracy at 100% of the training rows)', '',
           '| Model | Training | Cross-validation | Gap | CV gain from 50% to 100% |', '|---|---:|---:|---:|---:|']
    for m, rows in curves.items():
        last, half = rows[-1], next(r for r in rows if r['fraction'] == 0.5)
        md.append(f"| {NAMES[m]} | {last['train_accuracy_mean']:.4f} | {last['cv_accuracy_mean']:.4f} ± {last['cv_accuracy_std']:.4f} | "
                  f"{last['train_accuracy_mean'] - last['cv_accuracy_mean']:.4f} | {last['cv_accuracy_mean'] - half['cv_accuracy_mean']:+.4f} |")
    md += ['', 'A large gap means the model fits the training data much better than new signers/sessions.',
           'A cross-validation curve that is still rising at 100% means more data would likely help.', '',
           '## Files', '', '- `learning_curves_all_models.png`: all learning curves on one page',
           '- `evaluation_summary.csv`: every measure for every model and partition', '']
    for m in curves:
        md += [f'### {NAMES[m]} (`{m}/`)', '',
               '- `learning_curve.png` / `learning_curve.csv`',
               '- `confusion_matrix_{train,validation,test}.png` and `_normalized.png`, with matching `.csv` files',
               '- `per_class_*.csv`, `top_confusions_*.csv`, `metrics_by_partition.csv`, `SUMMARY.md`', '']
    (OUT / 'README.md').write_text('\n'.join(md), encoding='utf-8')


def _read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_index_v1(summary, curves):
    """reports/evaluations_v1/README.md: v1 measures, v1 learning curves, and v1 next to the final (v2) models."""
    test = {r['model']: r for r in summary if r['partition'] == 'test'}
    by_part = {(r['model'], r['partition']): r for r in summary}
    md = ['# Evaluations: v1 models (kept for the before/after comparison)', '',
          'Produced by `python -m src.evaluation.make_evaluations --v1` from `reports/results_v1/` and the v1 split `data/processed_v1/`',
          '(git tag `v1-group-holdout`). v1 trained Random Forest, KNN and Decision Tree on **raw camera coordinates**',
          '(StandardScaler only, default settings, no tuning) with groups built from exact matches and 1 s timestamp',
          'links. Frames without timestamps were still split one by one, so many v1 test frames had a near-twin in',
          'training. Confusion matrices and measures come from the saved v1 prediction files (nothing retrained).',
          'The final models are in `../evaluations/`.', '',
          '## v1 test results', '',
          '| Model | Accuracy | Balanced acc. | Macro precision | Macro recall | Macro F1 | Kappa | MCC | Errors |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in curves:
        r = test[m]
        md.append(f"| {NAMES[m]} | {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | {r['precision_macro']:.4f} | "
                  f"{r['recall_macro']:.4f} | {r['f1_macro']:.4f} | {r['cohen_kappa']:.4f} | {r['matthews_corrcoef']:.4f} | {r['errors']:,} |")
    md += ['', '## v1 by partition (accuracy)', '', '| Model | Train | Validation | Test | Train - test gap |', '|---|---:|---:|---:|---:|']
    for m in curves:
        tr, va, te = (by_part[(m, p)]['accuracy'] for p in PARTITIONS)
        md.append(f'| {NAMES[m]} | {tr:.4f} | {va:.4f} | {te:.4f} | {tr - te:.4f} |')
    md += ['', '## v1 on unseen recording sessions', '',
           'v1 test frames split by whether they came from a timestamped recording session (whole sessions held out)',
           'or not (frames split one by one, so near-twins of training frames). From `reports/results_v1/<model>/timestamp_status_scores.csv`.', '',
           '| Model | Timestamped sessions (unseen) | Frames without timestamp |', '|---|---:|---:|']
    for m in curves:
        rows = {r['group']: r for r in _read_csv(RESULTS_V1 / m / 'timestamp_status_scores.csv')}
        k, u = rows['known_timestamp'], rows['unknown_timestamp']
        md.append(f"| {NAMES[m]} | {float(k['accuracy_pct']):.2f}% ({int(k['samples']):,} frames) | "
                  f"{float(u['accuracy_pct']):.2f}% ({int(u['samples']):,} frames) |")
    md += ['', 'About 96% on frames that have near-twins in training, about 30% on new sessions: raw camera coordinates',
           'do not carry over to new recording sessions. v2 fixed this with hand-normalised features (`src/features/hand_normalizer.py`).', '',
           '## v1 learning curves (accuracy at 100% of the training rows)', '',
           '| Model | Training | Cross-validation | Gap | CV gain from 50% to 100% |', '|---|---:|---:|---:|---:|']
    for m, rows in curves.items():
        last, half = rows[-1], next(r for r in rows if r['fraction'] == 0.5)
        md.append(f"| {NAMES[m]} | {last['train_accuracy_mean']:.4f} | {last['cv_accuracy_mean']:.4f} ± {last['cv_accuracy_std']:.4f} | "
                  f"{last['train_accuracy_mean'] - last['cv_accuracy_mean']:.4f} | {last['cv_accuracy_mean'] - half['cv_accuracy_mean']:+.4f} |")
    md += ['', 'Same method as the final learning curves (each v1 pipeline refitted on 5%–100% of the v1 training rows,',
           '5-fold StratifiedGroupKFold on the v1 groups). Training accuracy stays near 100% while CV accuracy only',
           'climbs from about 0.52–0.56 (5% of the rows) to 0.66–0.69 (100%): a gap of about 0.31–0.35 remains,',
           'compared with about 0.09–0.15 for the final models.', '',
           '## v1 compared with the final models (test set)', '',
           'Each version is scored on its own test set (the v2 split is stricter: it also keeps near-duplicates together).', '',
           '| Model | v1 accuracy | Final accuracy | Change | v1 macro F1 | Final macro F1 | Change |', '|---|---:|---:|---:|---:|---:|---:|']
    compare = []
    for m in curves:
        final_path = RESULTS / m / 'evaluation' / 'metrics_by_partition.csv'
        final = next((r for r in _read_csv(final_path) if r['partition'] == 'test'), None) if final_path.exists() else None
        if not final:
            continue
        v1, fa, ff = test[m], float(final['accuracy']), float(final['f1_macro'])
        md.append(f"| {NAMES[m]} | {v1['accuracy']:.4f} | {fa:.4f} | {fa - v1['accuracy']:+.4f} | "
                  f"{v1['f1_macro']:.4f} | {ff:.4f} | {ff - v1['f1_macro']:+.4f} |")
        compare.append(dict(model=m, v1_test_accuracy=v1['accuracy'], final_test_accuracy=fa,
                            accuracy_change=fa - v1['accuracy'], v1_test_macro_f1=v1['f1_macro'],
                            final_test_macro_f1=ff, macro_f1_change=ff - v1['f1_macro']))
    if compare:
        table(OUT_V1 / 'v1_vs_final.csv', compare)
    md += ['', 'Logistic Regression and SVM were added in v2, so they have no v1 counterpart.', '',
           '## Files', '', '- `learning_curves_all_models.png`: the three v1 learning curves on one page',
           '- `evaluation_summary.csv`: every measure for every v1 model and partition',
           '- `v1_vs_final.csv`: the comparison table above', '']
    for m in curves:
        md += [f'### {NAMES[m]} (`{m}/`)', '',
               '- `learning_curve.png` / `learning_curve.csv`',
               '- `confusion_matrix_{train,validation,test}.png` and `_normalized.png`, with matching `.csv` files',
               '- `per_class_*.csv`, `top_confusions_*.csv`, `metrics_by_partition.csv`, `SUMMARY.md`',
               '- `timestamp_status_scores.csv`: accuracy on unseen sessions vs frames without timestamp', '']
    (OUT_V1 / 'README.md').write_text('\n'.join(md), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--redo', action='store_true', help='recompute the cached learning curves')
    p.add_argument('--v1', action='store_true', help='evaluate the v1 models (reports/results_v1/) into reports/evaluations_v1/')
    a = p.parse_args()
    results, out = (RESULTS_V1, OUT_V1) if a.v1 else (RESULTS, OUT)
    X, y, ids, t, groups, keep, train, val, test, meta = load_prepared(PREPARED_V1 if a.v1 else PREPARED)
    labels = list(meta['classes'])
    prefix = 'v1 ' if a.v1 else ''
    models = [m for m in MODEL_NAMES if pipeline_path(m, results).exists()]
    out.mkdir(exist_ok=True)
    summary, curves = [], {}
    for m in models:
        summary += evaluate(m, labels, results)  # refresh <results>/<model>/evaluation from saved predictions
        collect(m, labels, results, out, prefix)
        if a.v1:
            shutil.copy2(results / m / 'timestamp_status_scores.csv', out / m / 'timestamp_status_scores.csv')
        curves[m] = learning_curve(m, X, y, groups, train, labels, a.redo, results)
        table(out / m / 'learning_curve.csv', curves[m])
        save_curve_png(m, curves[m], out / m / 'learning_curve.png', prefix)
    table(out / 'evaluation_summary.csv', summary)
    save_overview_png(curves, out / 'learning_curves_all_models.png', 'v1 learning curves' if a.v1 else 'Learning curves')
    write_index_v1(summary, curves) if a.v1 else write_index(summary, curves)
    print('Done ->', out)
