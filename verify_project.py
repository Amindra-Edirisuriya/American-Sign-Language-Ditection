"""Verify the prepared data, all five tuned models and their saved predictions (v2)."""
import argparse
import csv
import json
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from common import ROOT, MODEL_NAMES, PARTITIONS, load_prepared, write_json
from audit import audit_arrays
from asl_data import load_dataset
from features import HandNormalizer


def verify(raw=None):
    X, y, ids, t, g, k, tr, va, te, meta = load_prepared()
    checks = []
    if raw:
        original = load_dataset(raw)
        for a, b in zip(original, (X, y, ids, t)):
            np.testing.assert_array_equal(a, b)
        checks.append('Every input vector, label, ID and timestamp matches the original source')
    audit = audit_arrays(X, y, t, g, k, tr, va, te, meta['config']['gap_ms'], meta['config'].get('near_dup', 0.0))
    checks.append('Overlap audit passed: exact, timestamp and near-duplicate overlap are all zero')
    train_features = HandNormalizer().transform(X[tr])
    for name in MODEL_NAMES:
        directory = ROOT / 'results' / name
        m = json.loads((directory / 'metrics.json').read_text())
        if m['fingerprint'] != meta['fingerprint']:
            raise ValueError(f'{name}: mismatched fingerprint')
        if not m.get('test_opened'):
            raise ValueError(f'{name}: test not scored yet. Run final_test.py once.')
        model = joblib.load(directory / 'pipeline.joblib')
        if [s for s, _ in model.steps] != ['hand', 'scale', 'model']:
            raise ValueError(f'{name}: pipeline must be hand -> scale -> model')
        scaler = model.named_steps['scale']
        if int(scaler.n_samples_seen_) != len(tr):
            raise ValueError(f'{name}: scaler was not fitted on exactly the training rows')
        np.testing.assert_allclose(scaler.mean_, train_features.mean(axis=0), rtol=1e-9, atol=1e-12)
        for part, idx in zip(PARTITIONS, (tr, va, te)):
            with (directory / (part + '_predictions.csv')).open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            if len(rows) != len(idx): raise ValueError(f'{name} {part}: prediction count mismatch')
            if [r['sample_id'] for r in rows] != ids[idx].tolist(): raise ValueError(f'{name} {part}: sample ID mismatch')
            if [r['actual'] for r in rows] != y[idx].tolist(): raise ValueError(f'{name} {part}: label mismatch')
            if sum(r['actual'] != r['predicted'] for r in rows) != m['scores'][part]['errors']:
                raise ValueError(f'{name} {part}: error total mismatch')
            count = min(30, len(idx))
            with threadpool_limits(limits=2):
                pred = model.predict(X[idx[:count]])
            if list(pred) != [r['predicted'] for r in rows[:count]]:
                raise ValueError(f'{name} {part}: saved pipeline does not reproduce saved predictions')
        checks.append(f'{name}: hand->scale->model pipeline, training-only scaler, predictions and error totals for all partitions')
    summary = json.loads((ROOT / 'results/comparison.json').read_text())
    if [r['model'] for r in summary['rows']] != list(MODEL_NAMES):
        raise ValueError('Comparison must list exactly the five models')
    expected = max(summary['rows'], key=lambda r: (r['validation_macro_f1'], r['validation_accuracy_pct']))['model']
    if summary['selected_by_validation'] != expected:
        raise ValueError('Selection does not follow the validation rule')
    checks.append(f'Comparison lists all five models and selects by validation macro-F1 ({expected})')
    if not (ROOT / 'results/test_opened.json').exists():
        raise ValueError('Missing results/test_opened.json')
    checks.append('Test set opened once (results/test_opened.json present)')
    result = dict(passed=True, fingerprint=meta['fingerprint'], checks=checks, audit=audit)
    write_json(ROOT / 'results/verification.json', result)
    for c in checks: print('PASS', c)
    print('VERIFICATION PASSED')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--raw')
    verify(p.parse_args().raw)
