"""Phase 4: open the test set ONCE for all five frozen pipelines.

Rules:
  * run only after all five models are tuned and compare_models has chosen by validation;
  * nothing is refitted here: each saved models/<model>/pipeline.joblib is scored as it is;
  * the selection in reports/results/selection.json is NOT changed by the test scores;
  * a lock file stops a second run, so the test set cannot quietly become a tuning set.
"""
import argparse
import json
from datetime import datetime
from src.common import RESULTS, MODEL_NAMES, load_prepared, write_json
from src.training.trainer import final_test
from src.training.compare_models import compare


def run(force=False):
    *_, meta = load_prepared()
    lock = RESULTS / 'test_opened.json'
    if lock.exists() and not force:
        raise SystemExit('The test set was already opened (reports/results/test_opened.json). '
                         'Do not rerun to chase a better score. Use --force only to repeat the SAME frozen evaluation.')
    selection_before = json.loads((RESULTS / 'selection.json').read_text())['model']
    for name in MODEL_NAMES:
        final_test(name)
    summary = compare()
    if summary['selected_by_validation'] != selection_before:
        raise RuntimeError('Selection changed after opening test: this must never happen.')
    write_json(lock, dict(opened_at=datetime.now().isoformat(timespec='seconds'), fingerprint=meta['fingerprint'],
                          selected_by_validation=selection_before, models=list(MODEL_NAMES)))
    print('Test set opened once. Selected model (by validation, unchanged):', selection_before)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--force', action='store_true', help='repeat the same frozen evaluation (no refitting)')
    run(p.parse_args().force)
