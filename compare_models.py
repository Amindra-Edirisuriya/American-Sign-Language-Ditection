"""Compare the five tuned models. Select by VALIDATION macro-F1 (accuracy breaks ties).
Test scores are shown only after Phase 4 (final_test.py) and never change the selection.
"""
import argparse
import json
from pathlib import Path
from common import ROOT, MODEL_NAMES, load_prepared, table, write_json


def compare(output=ROOT / 'results', prepared=ROOT / 'prepared'):
    output = Path(output)
    *_, meta = load_prepared(prepared)
    missing = [n for n in MODEL_NAMES if not (output / n / 'metrics.json').exists()]
    if missing:
        raise FileNotFoundError('Run these model scripts first: ' + ', '.join(n + '.py' for n in missing))
    metrics = [json.loads((output / n / 'metrics.json').read_text(encoding='utf-8')) for n in MODEL_NAMES]
    for n, m in zip(MODEL_NAMES, metrics):
        if m['fingerprint'] != meta['fingerprint'] or m['model'] != n:
            raise ValueError(f'{n}: result belongs to another split or model. Rerun {n}.py.')
    v = lambda m: (m['scores']['validation']['macro_f1'], m['scores']['validation']['accuracy_pct'])
    selected = max(metrics, key=v)['model']
    rows = []
    for m in metrics:
        s, tun = m['scores'], m['tuning']
        row = dict(model=m['model'], best_params=json.dumps(tun['best_params']),
                   cv_macro_f1_mean=tun['cv_macro_f1_mean'], cv_macro_f1_std=tun['cv_macro_f1_std'],
                   train_accuracy_pct=s['train']['accuracy_pct'],
                   validation_accuracy_pct=s['validation']['accuracy_pct'], validation_macro_f1=s['validation']['macro_f1'],
                   train_validation_gap_pp=s['train']['accuracy_pct'] - s['validation']['accuracy_pct'])
        if m.get('test_opened'):
            ts = {r['group']: r['accuracy_pct'] for r in m['timestamp_status_scores']}
            row.update(test_accuracy_pct=s['test']['accuracy_pct'], test_macro_f1=s['test']['macro_f1'],
                       test_timestamped_sessions_pct=ts.get('timestamped_sessions'), test_no_timestamp_pct=ts.get('no_timestamp'))
        rows.append(row)
    summary = dict(protocol=meta['config']['protocol'], fingerprint=meta['fingerprint'], selected_by_validation=selected,
                   selection_rule='Highest validation macro-F1, then validation accuracy. Test scores never change the selection.',
                   test_opened=all(m.get('test_opened') for m in metrics), rows=rows)
    table(output / 'comparison.csv', rows)
    write_json(output / 'comparison.json', summary)
    write_json(output / 'selection.json', dict(model=selected, fingerprint=meta['fingerprint'], pipeline=selected + '/pipeline.joblib'))
    print(f"{'model':20s}{'CV macro-F1':>18s}{'train %':>9s}{'val %':>8s}{'val F1':>8s}" + (f"{'test %':>8s}" if summary['test_opened'] else ''))
    for r in rows:
        line = f"{r['model']:20s}{r['cv_macro_f1_mean']:>10.4f} +/-{r['cv_macro_f1_std']:.3f}{r['train_accuracy_pct']:>9.2f}{r['validation_accuracy_pct']:>8.2f}{r['validation_macro_f1']:>8.4f}"
        if 'test_accuracy_pct' in r:
            line += f"{r['test_accuracy_pct']:>8.2f}"
        print(line)
    print('SELECTED USING VALIDATION:', selected, flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=ROOT / 'results')
    p.add_argument('--prepared', type=Path, default=ROOT / 'prepared')
    a = p.parse_args()
    compare(a.output, a.prepared)
