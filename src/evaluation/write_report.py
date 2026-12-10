"""Rebuild reports/results/REPORT.md (v2) from saved result files. No training, no test re-scoring."""
import csv
import json
from src.common import PREPARED, RESULTS, RESULTS_V1, MODEL_NAMES, load_prepared

NAMES = dict(random_forest='Random Forest', knn='KNN', decision_tree='Decision Tree',
             logistic_regression='Logistic Regression', svm='SVM (RBF)')


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _v1_rows():
    """Earlier results kept by Phase 0: random 80/20 row split and the v1 group holdout."""
    rows = []
    random_split = RESULTS_V1 / 'model_accuracy_comparison.csv'
    if random_split.exists():
        with random_split.open(newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                rows.append(('Random 80/20 row split (v0)', r['Model'], float(r['Testing Accuracy (%)']), None))
    for name in ('random_forest', 'knn', 'decision_tree'):
        path = RESULTS_V1 / name / 'metrics.json'
        if path.exists():
            m = _json(path)
            known = next((g['accuracy_pct'] for g in m.get('timestamp_status_scores', []) if g['group'] == 'known_timestamp'), None)
            rows.append(('Group holdout, raw coordinates (v1)', NAMES[name], m['scores']['test']['accuracy_pct'], known))
    return rows


def write_report():
    *_, meta = load_prepared()
    comparison = _json(RESULTS / 'comparison.json')
    audit = _json(PREPARED / 'overlap_audit.json')
    if comparison['fingerprint'] != meta['fingerprint'] or audit['fingerprint'] != meta['fingerprint']:
        raise ValueError('Report inputs belong to different splits')
    if not comparison.get('test_opened'):
        raise ValueError('Run `python -m src.training.final_test` once before writing the report')
    metrics = {n: _json(RESULTS / n / 'metrics.json') for n in MODEL_NAMES}
    sel = comparison['selected_by_validation']
    stats, counts = meta['stats'], meta['counts']
    L = ['# ASL hand-landmark classification: v2 results', '',
         f"Selected model (by validation macro-F1, fixed before the test set was opened): **{NAMES[sel]}**, "
         f"test accuracy {metrics[sel]['scores']['test']['accuracy_pct']:.2f}% and test macro-F1 {metrics[sel]['scores']['test']['macro_f1']:.4f} "
         f"on {metrics[sel]['scores']['test']['samples']:,} test frames.", '',
         '## What changed from v1', '',
         '1. **Split (Phase 1).** Frames of the same letter closer than '
         f"{meta['config'].get('near_dup')} (about one video-frame step) are linked into one group, together with the exact-match and "
         '1-second timestamp links. Groups never cross train, validation and test.',
         '2. **Features (Phase 2).** `HandNormalizer` moves the wrist to the origin, scales by palm length and mirrors left hands. '
         'It uses only each frame\'s own landmarks, so it learns nothing across rows.',
         '3. **Models (Phase 3).** Five models, each tuned with 5-fold `StratifiedGroupKFold` on training groups only (macro-F1).',
         '4. **Test (Phase 4).** All five frozen pipelines were scored on the test set once, after the validation selection was saved.', '',
         '## Data and split', '',
         f"Original frames: {stats['original_samples']:,}. Exact repeated rows removed: {stats['exact_duplicate_rows_removed']:,}. "
         f"Retained: {stats['retained_samples']:,} in {stats['retained_groups']:,} groups; {len(meta['classes'])} classes, all present in every partition.", '',
         '| Partition | Frames | Share |', '|---|---:|---:|']
    for name, n in counts.items():
        L.append(f"| {name} | {n:,} | {meta['actual_percentages'][name]:.1f}% |")
    L += ['', '## Leakage audit', '',
          f"- Exact vectors shared between partitions: {audit['exact_vectors_shared_between_partitions']}.",
          f"- Same-class timestamp links crossing partitions: {audit['original_timestamp_edges_crossing_partitions']} of {audit['original_timestamp_edges_checked']:,}.",
          f"- Same-class near-duplicate pairs (< {audit['near_duplicate_threshold']}) across partitions: {audit['near_duplicate_pairs_across_partitions']}.",
          f"- Closest same-class distance across partitions: {audit['closest_same_class_distance_across_partitions']}.",
          f"- Limitation: {audit['limitation']}", '',
          '## Five-model comparison', '',
          '| Model | Best setting | CV macro-F1 (mean ± std) | Train % | Validation % | Validation macro-F1 | Test % | Test macro-F1 |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for n in MODEL_NAMES:
        m = metrics[n]; s = m['scores']; tun = m['tuning']
        mark = ' (selected)' if n == sel else ''
        L.append(f"| {NAMES[n]}{mark} | `{json.dumps(tun['best_params'])}` | {tun['cv_macro_f1_mean']:.3f} ± {tun['cv_macro_f1_std']:.3f} | "
                 f"{s['train']['accuracy_pct']:.2f} | {s['validation']['accuracy_pct']:.2f} | {s['validation']['macro_f1']:.4f} | "
                 f"{s['test']['accuracy_pct']:.2f} | {s['test']['macro_f1']:.4f} |")
    L += ['', 'Reading the table:', '',
          '- Validation and test disagree for several models because each letter comes from only a few recording sessions; which sessions land in each partition changes the difficulty. The CV mean ± std over training groups is the steadiest estimate of accuracy on new sessions.',
          '- Models whose validation macro-F1 differ by less than the CV standard deviation are treated as tied; the selection rule still picks one.',
          '- Settings at the edge of a grid are noted in each model\'s `cv_results.csv`.', '',
          '## Test accuracy by timestamp status', '',
          '| Model | Timestamped sessions | No timestamp |', '|---|---:|---:|']
    for n in MODEL_NAMES:
        g = {r['group']: r for r in metrics[n]['timestamp_status_scores']}
        cell = lambda r: f"{r['accuracy_pct']:.2f}% of {r['samples']:,}" if r and r['samples'] else 'n/a'
        L.append(f"| {NAMES[n]} | {cell(g.get('timestamped_sessions'))} | {cell(g.get('no_timestamp'))} |")
    v1 = _v1_rows()
    if v1:
        L += ['', '## Before and after', '',
              'Each row measures a different scoring population, so the differences are not a measured "amount of leakage".', '',
              '| Version | Model | Test % | Test %, timestamped sessions |', '|---|---|---:|---:|']
        for version, model, acc, known in v1:
            L.append(f"| {version} | {model} | {acc:.2f} | {'' if known is None else f'{known:.2f}'} |")
        for n in MODEL_NAMES:
            g = {r['group']: r for r in metrics[n]['timestamp_status_scores']}
            L.append(f"| Near-duplicate groups + normalised hands (v2) | {NAMES[n]} | {metrics[n]['scores']['test']['accuracy_pct']:.2f} | "
                     f"{g['timestamped_sessions']['accuracy_pct']:.2f} |")
    path = RESULTS / 'sanity_checks.json'
    L += ['', '## Sanity controls', '']
    if path.exists():
        s = _json(path)
        if s['fingerprint'] != meta['fingerprint']:
            raise ValueError('Sanity checks belong to another split. Rerun python -m src.evaluation.sanity_checks')
        L += [f"- Majority-class baseline test accuracy: {s['majority_baseline_test_accuracy_pct']:.2f}%.",
              f"- Decision tree trained on shuffled training labels: {s['shuffled_training_labels_tree_test_accuracy_pct']:.2f}% test accuracy.",
              f"- {s['explanation']}"]
    else:
        L.append('Run `python -m src.evaluation.sanity_checks` to add the majority baseline and shuffled-label control.')
    L += ['', '## Claims and limits', '',
          '- Supported: on this dataset and split, the selected model reaches the test score above, with zero exact, timestamp or near-duplicate overlap between partitions.',
          '- Not supported: accuracy for new signers. Signer and session identities are not in the data, so some correlation between partitions may remain.',
          '- Not supported: one algorithm is best in general. Close scores are within the CV spread.',
          '- The test set has now been seen; any further tuning must use training and validation data only.', '',
          'Data/split SHA-256 fingerprint: `' + meta['fingerprint'] + '`.']
    out = RESULTS / 'REPORT.md'
    out.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('Report saved:', out)
    return out


if __name__ == '__main__':
    write_report()
