"""Shared paths, data integrity and portable output formats."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from src.data.asl_data import load_dataset

# Project layout (see README, "Project structure").
ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'configs'
DATA = ROOT / 'data'
LANDMARKS = DATA / 'interim' / 'landmarks.npz'      # every sample, packed from data/raw/
PREPARED = DATA / 'processed'                        # v2 split, class counts, overlap audit
PREPARED_V1 = DATA / 'processed_v1'                  # earlier v1 split, kept for comparison
SAMPLES = DATA / 'my_samples'                        # your own webcam recordings (git-ignored)
MODELS = ROOT / 'models'                             # trained pipelines (v1 ones in models/v1/)
REPORTS = ROOT / 'reports'
RESULTS = REPORTS / 'results'                        # metrics, CV tables, predictions, REPORT.md
RESULTS_V1 = REPORTS / 'results_v1'
MODEL_NAMES = ('random_forest', 'knn', 'decision_tree', 'logistic_regression', 'svm')
PARTITIONS = ('train', 'validation', 'test')


def load_config(name):
    """Read configs/<name>.json."""
    return json.loads((CONFIGS / f'{name}.json').read_text(encoding='utf-8'))


def pipeline_path(name, results=RESULTS):
    """Where the trained pipeline for `name` lives: models/<name>/ for the v2 results,
    models/v1/<name>/ for the v1 results, and next to the results for any other output folder."""
    results = Path(results).resolve()
    if results == RESULTS.resolve():
        return MODELS / name / 'pipeline.joblib'
    if results == RESULTS_V1.resolve():
        return MODELS / 'v1' / name / 'pipeline.joblib'
    return results / name / 'pipeline.joblib'

def table(path, rows):
    rows=list(rows)
    if not rows: raise ValueError('Cannot write empty table')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def fingerprint(X,y,ids,t,groups,train,validation,test,config):
    h=hashlib.sha256(json.dumps(config,sort_keys=True).encode())
    for a in (X,y,ids,t,groups,train,validation,test):
        h.update(str((a.dtype.str,a.shape)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()

def load_prepared(prepared=PREPARED):
    prepared=Path(prepared)
    meta=json.loads((prepared/'metadata.json').read_text(encoding='utf-8'))
    X,y,ids,t=load_dataset(LANDMARKS)
    with np.load(prepared/'split.npz',allow_pickle=False) as d:
        groups,keep,train,val,test=[d[k] for k in ('groups','keep','train','validation','test')]
    digest=fingerprint(X,y,ids,t,groups,train,val,test,meta['config'])
    if digest != meta['fingerprint']:
        raise ValueError('Data or split changed. Run preprocessing, then all five models again.')
    expected=np.sort(np.concatenate([train,val,test]))
    if not np.array_equal(expected,keep) or len(np.unique(expected)) != len(expected):
        raise ValueError('Partitions must cover each retained sample exactly once.')
    if any(len(i)==0 for i in (train,val,test)):raise ValueError('Empty partition')
    if any(set(y[i]) != set(y[keep]) for i in (train,val,test)):
        raise ValueError('Every retained class must occur in each partition.')
    return X,y,ids,t,groups,keep,train,val,test,meta
