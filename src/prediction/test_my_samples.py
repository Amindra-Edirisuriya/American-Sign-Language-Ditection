"""Score all five saved models on YOUR recorded samples (data/my_samples/<LABEL>/*.csv).

This is a genuinely new test: a new signer, new camera, new lighting. The models are NOT retrained.

    python -m src.prediction.test_my_samples
    python -m src.prediction.test_my_samples --folder data/my_samples

Output: printed accuracy per model, and reports/results/my_samples/:
  summary.csv                 accuracy, macro-F1 and errors per model
  <model>_confusion.csv       confusion matrix (rows = what you signed, columns = prediction)
  <model>_per_letter.csv      accuracy for each letter you recorded
  <model>_predictions.csv     every file with its prediction
"""
import argparse
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from src.data.asl_data import read_sample
from src.common import RESULTS, SAMPLES, MODEL_NAMES, pipeline_path, load_prepared, table


def load_folder(folder):
    X, y, files = [], [], []
    for path in sorted(Path(folder).glob('*/*.csv')):
        with path.open('rb') as f:
            X.append(read_sample(f, str(path)))
        y.append(path.parent.name); files.append(str(path.relative_to(folder)))
    if not X:
        raise SystemExit(f'No samples found in {folder}. Record some with: python -m src.prediction.live_predict --label A')
    return np.array(X), np.array(y), files


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folder', type=Path, default=SAMPLES)
    a = p.parse_args()
    *_, meta = load_prepared()
    known = set(meta['classes'])
    X, y, files = load_folder(a.folder)
    unknown = sorted(set(y) - known)
    if unknown:
        raise SystemExit(f'Folder names must be dataset labels. Unknown: {unknown}. Valid: {sorted(known)}')
    letters = sorted(set(y))
    out = RESULTS / 'my_samples'
    out.mkdir(parents=True, exist_ok=True)
    print(f'{len(y)} samples, {len(letters)} letters: ' + ', '.join(f'{l}={int((y == l).sum())}' for l in letters))
    summary = []
    for name in MODEL_NAMES:
        model = joblib.load(pipeline_path(name))
        pred = model.predict(X)
        labels = sorted(set(letters) | set(pred))
        cm = confusion_matrix(y, pred, labels=labels)
        table(out / f'{name}_confusion.csv', [dict(signed=l, **dict(zip(labels, r.tolist()))) for l, r in zip(labels, cm) if l in letters])
        table(out / f'{name}_per_letter.csv', [dict(letter=l, samples=int((y == l).sum()),
              correct=int(((y == l) & (pred == l)).sum()), accuracy=float((pred[y == l] == l).mean()),
              most_common_prediction=max(set(pred[y == l]), key=list(pred[y == l]).count)) for l in letters])
        table(out / f'{name}_predictions.csv', [dict(file=f, signed=t, predicted=q, correct=bool(t == q)) for f, t, q in zip(files, y, pred)])
        row = dict(model=name, samples=len(y), accuracy=accuracy_score(y, pred),
                   macro_f1=f1_score(y, pred, labels=letters, average='macro', zero_division=0), errors=int((y != pred).sum()))
        summary.append(row)
        print(f"{name:20s} accuracy {row['accuracy']:.2%} | macro-F1 {row['macro_f1']:.3f} | errors {row['errors']}")
    table(out / 'summary.csv', summary)
    print('Details saved in', out)


if __name__ == '__main__':
    main()
