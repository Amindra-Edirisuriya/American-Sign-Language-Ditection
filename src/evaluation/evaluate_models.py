"""Per-model evaluation: confusion matrices and evaluation measures, computed separately for each model.

Reads only the SAVED prediction files (reports/results/<model>/<partition>_predictions.csv).
Nothing is retrained, re-tuned or re-scored, so the "test opened once" rule still holds.

Output per model, in reports/results/<model>/evaluation/:
  metrics_by_partition.csv         accuracy, balanced accuracy, precision/recall/F1 (macro and weighted),
                                   Cohen's kappa, Matthews correlation, error rate, errors
  per_class_<partition>.csv        precision, recall, F1, specificity, support, TP/FP/FN/TN for every letter
  confusion_matrix_<partition>.csv counts (rows = actual, columns = predicted)
  confusion_matrix_<partition>_normalized.csv   each row divided by its total (= recall per letter)
  top_confusions_<partition>.csv   the most frequent actual -> predicted mistakes
  confusion_matrix_test.png, confusion_matrix_test_normalized.png   heatmaps (if matplotlib is installed)
  SUMMARY.md                       readable summary of all of the above
Plus reports/results/evaluation_summary.csv: one row per model and partition, all measures side by side.

Usage:
  python -m src.evaluation.evaluate_models                  # all five models
  python -m src.evaluation.evaluate_models --model svm      # one model
"""
import argparse
import csv
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             matthews_corrcoef, precision_recall_fscore_support)
from src.common import RESULTS, MODEL_NAMES, PARTITIONS, load_prepared, table

NAMES = dict(random_forest='Random Forest', knn='KNN', decision_tree='Decision Tree',
             logistic_regression='Logistic Regression', svm='SVM (RBF)')


def read_predictions(model, part, results=RESULTS):
    path = results / model / f'{part}_predictions.csv'
    if not path.exists():
        return None
    with path.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return np.array([r['actual'] for r in rows]), np.array([r['predicted'] for r in rows])


def overall(y, p, labels):
    pm, rm, fm, _ = precision_recall_fscore_support(y, p, labels=labels, average='macro', zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y, p, labels=labels, average='weighted', zero_division=0)
    acc = accuracy_score(y, p)
    return dict(samples=len(y), errors=int(np.sum(y != p)), accuracy=acc, error_rate=1 - acc,
                balanced_accuracy=balanced_accuracy_score(y, p),
                precision_macro=pm, recall_macro=rm, f1_macro=fm,
                precision_weighted=pw, recall_weighted=rw, f1_weighted=fw,
                cohen_kappa=cohen_kappa_score(y, p, labels=labels), matthews_corrcoef=matthews_corrcoef(y, p))


def per_class(cm, labels):
    rows, total = [], cm.sum()
    for i, label in enumerate(labels):
        tp = int(cm[i, i]); fn = int(cm[i].sum() - tp); fp = int(cm[:, i].sum() - tp); tn = int(total - tp - fn - fp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(dict(label=label, support=tp + fn, TP=tp, FP=fp, FN=fn, TN=tn, precision=precision, recall=recall,
                         f1=f1, specificity=tn / (tn + fp) if tn + fp else 0.0))
    return rows


def top_confusions(cm, labels, n=10):
    pairs = [(int(cm[i, j]), labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j and cm[i, j]]
    pairs.sort(reverse=True)
    return [dict(actual=a, predicted=b, count=c, share_of_actual=c / cm[labels.index(a)].sum()) for c, a, b in pairs[:n]]


def heatmap(cm, labels, title, path, normalized):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1 if normalized else None)
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title(title)
    limit = cm.max() / 2 if cm.max() else 0
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = cm[i, j]
            if v:
                text = ('<.01' if v < 0.005 else f'{v:.2f}') if normalized else str(int(v))
                ax.text(j, i, text, ha='center', va='center', fontsize=6, color='white' if v > limit else 'black')
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return True


def evaluate(model, labels, results=RESULTS):
    out = results / model / 'evaluation'
    out.mkdir(parents=True, exist_ok=True)
    summary_rows, md = [], [f'# {NAMES[model]}: evaluation', '',
                            'Computed from the saved prediction files; nothing was retrained or re-scored.', '']
    for part in PARTITIONS:
        pred = read_predictions(model, part, results)
        if pred is None:
            continue
        y, p = pred
        cm = confusion_matrix(y, p, labels=labels)
        with np.errstate(invalid='ignore', divide='ignore'):
            cm_norm = np.nan_to_num(cm / cm.sum(axis=1, keepdims=True))
        table(out / f'confusion_matrix_{part}.csv', [dict(actual=l, **dict(zip(labels, r.tolist()))) for l, r in zip(labels, cm)])
        table(out / f'confusion_matrix_{part}_normalized.csv',
              [dict(actual=l, **{k: round(float(v), 4) for k, v in zip(labels, r)}) for l, r in zip(labels, cm_norm)])
        pc = per_class(cm, labels)
        table(out / f'per_class_{part}.csv', pc)
        tc = top_confusions(cm, labels)
        table(out / f'top_confusions_{part}.csv', tc if tc else [dict(actual='', predicted='', count=0, share_of_actual=0)])
        o = overall(y, p, labels)
        summary_rows.append(dict(model=model, partition=part, **o))
        if part == 'test':
            heatmap(cm, labels, f'{NAMES[model]}: test confusion matrix (counts)', out / 'confusion_matrix_test.png', False)
            heatmap(cm_norm, labels, f'{NAMES[model]}: test confusion matrix (row-normalised = recall)',
                    out / 'confusion_matrix_test_normalized.png', True)
            weakest = sorted(pc, key=lambda r: r['f1'])[:5]
            md += ['## Test set', '',
                   '| Measure | Value |', '|---|---:|',
                   f"| Accuracy | {o['accuracy']:.4f} |", f"| Balanced accuracy | {o['balanced_accuracy']:.4f} |",
                   f"| Precision (macro / weighted) | {o['precision_macro']:.4f} / {o['precision_weighted']:.4f} |",
                   f"| Recall (macro / weighted) | {o['recall_macro']:.4f} / {o['recall_weighted']:.4f} |",
                   f"| F1 (macro / weighted) | {o['f1_macro']:.4f} / {o['f1_weighted']:.4f} |",
                   f"| Cohen's kappa | {o['cohen_kappa']:.4f} |", f"| Matthews correlation | {o['matthews_corrcoef']:.4f} |",
                   f"| Errors | {o['errors']:,} of {o['samples']:,} ({o['error_rate']:.2%}) |", '',
                   '### Weakest letters (by F1)', '', '| Letter | Precision | Recall | F1 | Specificity | Support |',
                   '|---|---:|---:|---:|---:|---:|']
            md += [f"| {r['label']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['specificity']:.4f} | {r['support']} |" for r in weakest]
            md += ['', '### Most frequent mistakes', '', '| Actual | Predicted as | Count | Share of that letter |', '|---|---|---:|---:|']
            md += [f"| {r['actual']} | {r['predicted']} | {r['count']} | {r['share_of_actual']:.1%} |" for r in tc] or ['| none | | | |']
            md += ['', 'Heatmaps: `confusion_matrix_test.png` (counts) and `confusion_matrix_test_normalized.png` (each row sums to 1).', '']
    md += ['## All partitions', '', '| Partition | Accuracy | Balanced acc. | Macro F1 | Weighted F1 | Kappa | MCC | Errors |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    md += [f"| {r['partition']} | {r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | {r['f1_macro']:.4f} | {r['f1_weighted']:.4f} | "
           f"{r['cohen_kappa']:.4f} | {r['matthews_corrcoef']:.4f} | {r['errors']:,} |" for r in summary_rows]
    table(out / 'metrics_by_partition.csv', summary_rows)
    (out / 'SUMMARY.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    test = next((r for r in summary_rows if r['partition'] == 'test'), None)
    if test:
        print(f"{NAMES[model]:20s} test acc {test['accuracy']:.4f} | bal.acc {test['balanced_accuracy']:.4f} | "
              f"macro P/R/F1 {test['precision_macro']:.4f}/{test['recall_macro']:.4f}/{test['f1_macro']:.4f} | "
              f"kappa {test['cohen_kappa']:.4f} | MCC {test['matthews_corrcoef']:.4f} | errors {test['errors']}  -> {out}")
    return summary_rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', choices=list(MODEL_NAMES))
    a = p.parse_args()
    *_, meta = load_prepared()
    labels = list(meta['classes'])
    rows = []
    for m in ([a.model] if a.model else MODEL_NAMES):
        rows += evaluate(m, labels)
    if not a.model:
        table(RESULTS / 'evaluation_summary.csv', rows)
        print('All models side by side:', RESULTS / 'evaluation_summary.csv')
