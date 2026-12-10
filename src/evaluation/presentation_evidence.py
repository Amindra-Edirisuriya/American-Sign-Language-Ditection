"""Evidence for the final presentation: every claim backed by a number, a table or a figure.

Nothing here touches the test set for model choices. Experiments (outliers, class weights, hand
normalisation, fine-grained k / depth curves) use 5-fold StratifiedGroupKFold on TRAINING groups only,
exactly like the original tuning. Leakage screening reads the frozen split indices.

    python -m src.evaluation.presentation_evidence            # everything (about 15-25 minutes)
    python -m src.evaluation.presentation_evidence --quick    # skip the slow Random Forest experiments

Output: reports/presentation_evidence/  (CSV tables, PNG figures, evidence.json with the headline numbers)
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.common import DATA, PREPARED, PREPARED_V1, REPORTS, RESULTS, load_prepared, table
from src.features import HandNormalizer
from src.training.trainer import CV_FOLDS, CV_SEED

OUT = REPORTS / 'presentation_evidence'
RAW = DATA / 'raw' / 'media_pipe_keypoints_dataset'
NEAR = 0.022
BLUE, ORANGE, GREY, GREEN, RED = '#2a6fdb', '#e8710a', '#8a8f98', '#1e8e3e', '#d93025'


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def best_models():
    """The tuned setting of each model, as chosen by the original grid search."""
    return {
        'Random Forest': RandomForestClassifier(n_estimators=300, max_depth=None, max_features=0.3, min_samples_leaf=2,
                                                random_state=42, n_jobs=-1),
        'KNN': KNeighborsClassifier(n_neighbors=3, weights='distance', n_jobs=-1),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Logistic Regression': LogisticRegression(C=10, max_iter=5000),
        'SVM': SVC(C=1000, gamma=0.01, random_state=42),
    }


def pipe(est, hand=True):
    steps = ([('hand', HandNormalizer())] if hand else []) + [('scale', StandardScaler()), ('model', est)]
    return Pipeline(steps)


def cv_scores(make, X, y, g, fit_filter=None, sample_weight=False):
    """Macro-F1 on each held-out fold of the training groups. fit_filter(Xtr) -> bool mask of rows to keep."""
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    out = []
    for tr, va in cv.split(X, y, g):
        Xtr, ytr = X[tr], y[tr]
        if fit_filter is not None:
            keep = fit_filter(Xtr)
            Xtr, ytr = Xtr[keep], ytr[keep]
        model = make()
        model.fit(Xtr, ytr)
        out.append(f1_score(y[va], model.predict(X[va]), average='macro'))
    return np.array(out)


# ---------------------------------------------------------------- 1. raw data quality
def raw_quality():
    files = sorted(RAW.glob('*/*.csv'))
    rows_bad, empty_cells, nan_cells, header_bad, vis_values = 0, 0, 0, 0, set()
    out_of_unit = 0
    for f in files:
        with f.open(newline='', encoding='utf-8-sig') as h:
            r = list(csv.reader(h))
        if r[0] != ['Landmark', 'X', 'Y', 'Z', 'Visibility']:
            header_bad += 1
        body = r[1:]
        if len(body) != 21 or sorted(int(x[0]) for x in body) != list(range(21)):
            rows_bad += 1
        for row in body:
            for cell in row[1:4]:
                if cell.strip() == '':
                    empty_cells += 1
                elif cell.strip().lower() in ('nan', 'inf', '-inf'):
                    nan_cells += 1
            vis_values.add(row[4])
            x, yy = float(row[1]), float(row[2])
            if not (0 <= x <= 1 and 0 <= yy <= 1):
                out_of_unit += 1
    res = dict(csv_files=len(files), wrong_header=header_bad, files_without_exactly_21_landmarks=rows_bad,
               empty_coordinate_cells=empty_cells, nan_or_inf_cells=nan_cells,
               landmark_points_outside_image_0_1=out_of_unit, total_landmark_points=21 * len(files),
               visibility_values=sorted(vis_values)[:5], visibility_distinct=len(vis_values))
    log('raw quality', res)
    return res


# ---------------------------------------------------------------- 2. duplicates and near-twins
def nearest_same_class(X, y, train, test):
    """Distance from each test frame to the closest training frame of the same letter (raw coordinates)."""
    d = np.empty(len(test))
    for label in np.unique(y[test]):
        sel = y[test] == label
        nn = NearestNeighbors(n_neighbors=1).fit(X[train[y[train] == label]])
        d[sel] = nn.kneighbors(X[test[sel]])[0][:, 0]
    return d


def near_twins():
    X, y, ids, t, g, keep, tr2, va2, te2, _ = load_prepared(PREPARED)
    _, _, _, _, _, _, tr1, va1, te1, _ = load_prepared(PREPARED_V1)
    # v0: the original random 80/20 row split (stratified, seed 42) over the deduplicated rows
    tr0, te0 = train_test_split(keep, test_size=0.2, stratify=y[keep], random_state=42)
    rows, dists = [], {}
    for name, tr, te in (('v0 random 80/20 split', np.sort(tr0), np.sort(te0)),
                         ('v1 group split (exact + 1 s timestamp)', np.sort(tr1), np.sort(te1)),
                         ('v2 group split (+ near-duplicate links)', np.sort(tr2), np.sort(te2))):
        d = nearest_same_class(X, y, tr, te)
        dists[name] = d
        known = t[te] >= 0
        rows.append({'split': name, 'test_frames': len(te),
                     'pct_test_with_twin_below_0.022': round(100 * np.mean(d < NEAR), 2),
                     'pct_no_timestamp_test_with_twin': round(100 * np.mean(d[~known] < NEAR), 2),
                     'pct_timestamped_test_with_twin': round(100 * np.mean(d[known] < NEAR), 2),
                     'median_distance_to_nearest_training_frame': round(float(np.median(d)), 4)})
    table(OUT / 'near_twins_by_split.csv', rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.logspace(-4, 0, 60)
    for (name, d), c in zip(dists.items(), (RED, ORANGE, BLUE)):
        ax.hist(np.clip(d, 1e-4, None), bins=bins, histtype='step', lw=2, color=c, label=name)
    ax.axvline(NEAR, color='k', ls='--', lw=1)
    ax.text(NEAR * 1.08, ax.get_ylim()[1] * 0.9, 'near-duplicate\nthreshold 0.022', fontsize=8)
    ax.set_xscale('log'); ax.set_xlabel('Distance from each test frame to its nearest same-letter training frame')
    ax.set_ylabel('Test frames'); ax.legend(fontsize=8, frameon=False)
    ax.set_title('How close test frames are to training frames, per split version')
    fig.tight_layout(); fig.savefig(OUT / 'near_twins_by_split.png', dpi=160); plt.close(fig)
    log('near twins', rows)
    return rows


# ---------------------------------------------------------------- 3. outliers
def iqr_mask(Xtr, k=1.5):
    """Keep rows with no feature outside [Q1 - k*IQR, Q3 + k*IQR]; thresholds from the rows given."""
    q1, q3 = np.percentile(Xtr, [25, 75], axis=0)
    iqr = q3 - q1
    return np.all((Xtr >= q1 - k * iqr) & (Xtr <= q3 + k * iqr), axis=1)


def z_mask(Xtr, z=4.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    return np.all(np.abs((Xtr - mu) / sd) <= z, axis=1)


def outliers(quick):
    X, y, ids, t, g, keep, tr, va, te, _ = load_prepared()
    Xtr, ytr, gtr = X[tr], y[tr], g[tr]
    H = HandNormalizer().transform(Xtr)
    hand = lambda Z: HandNormalizer().transform(Z)
    counts = {
        'raw_iqr_1.5_rows_flagged_pct': 100 * (1 - iqr_mask(Xtr).mean()),
        'raw_iqr_3.0_rows_flagged_pct': 100 * (1 - iqr_mask(Xtr, 3).mean()),
        'normalised_iqr_1.5_rows_flagged_pct': 100 * (1 - iqr_mask(H).mean()),
        'normalised_iqr_3.0_rows_flagged_pct': 100 * (1 - iqr_mask(H, 3).mean()),
        'normalised_z_4_rows_flagged_pct': 100 * (1 - z_mask(H).mean()),
    }
    # per-class view of the z>4 rule on normalised features
    per_class = []
    m = z_mask(H)
    for label in np.unique(ytr):
        sel = ytr == label
        per_class.append(dict(label=label, training_frames=int(sel.sum()), flagged_z4=int((~m[sel]).sum()),
                              flagged_pct=round(100 * (~m[sel]).mean(), 2)))
    table(OUT / 'outliers_per_class.csv', per_class)
    rows = []
    models = best_models()
    names = ['KNN', 'Logistic Regression', 'Decision Tree', 'SVM'] + ([] if quick else ['Random Forest'])
    rules = [('keep all rows (used)', None),
             ('remove IQR 3.0 outliers (normalised)', lambda Z: iqr_mask(hand(Z), 3)),
             ('remove z > 4 outliers (normalised)', lambda Z: z_mask(hand(Z)))]
    for name in names:
        for rule, f in rules:
            s = cv_scores(lambda: pipe(clone(models[name])), Xtr, ytr, gtr, fit_filter=f)
            rows.append(dict(model=name, rule=rule, cv_macro_f1_mean=round(s.mean(), 4), cv_macro_f1_std=round(s.std(), 4)))
            log('outliers', rows[-1])
    table(OUT / 'outlier_removal_cv.csv', rows)
    # figure: palm length (hand size in image) and normalised feature spread
    palm = np.linalg.norm(Xtr.reshape(-1, 21, 3)[:, 9, :2] - Xtr.reshape(-1, 21, 3)[:, 0, :2], axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(palm, bins=80, color=BLUE)
    axes[0].set_title('Hand size in the image (wrist to middle-finger base)'); axes[0].set_xlabel('Distance in image units')
    axes[0].set_ylabel('Training frames')
    zmax = np.abs((H - H.mean(0)) / (H.std(0) + 1e-12)).max(1)
    axes[1].hist(zmax, bins=80, color=ORANGE)
    axes[1].axvline(4, color='k', ls='--', lw=1); axes[1].set_yscale('log')
    axes[1].set_title('Largest |z| per frame after hand normalisation'); axes[1].set_xlabel('max |z| over 63 features')
    fig.tight_layout(); fig.savefig(OUT / 'outlier_distributions.png', dpi=160); plt.close(fig)
    return {k: round(v, 2) for k, v in counts.items()}, rows


# ---------------------------------------------------------------- 4. class balance and class weights
def class_weights(quick):
    X, y, ids, t, g, keep, tr, va, te, meta = load_prepared()
    labels = meta['classes']
    counts = {p: {l: int(np.sum(y[idx] == l)) for l in labels} for p, idx in (('train', tr), ('validation', va), ('test', te))}
    rows = [dict(label=l, train=counts['train'][l], validation=counts['validation'][l], test=counts['test'][l]) for l in labels]
    table(OUT / 'class_counts.csv', rows)
    trc = np.array([counts['train'][l] for l in labels])
    balance = dict(largest_class=labels[int(trc.argmax())], largest=int(trc.max()), smallest_class=labels[int(trc.argmin())],
                   smallest=int(trc.min()), imbalance_ratio=round(trc.max() / trc.min(), 2),
                   coefficient_of_variation_pct=round(100 * trc.std() / trc.mean(), 1))
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(labels, trc, color=BLUE)
    ax.axhline(trc.mean(), color='k', ls='--', lw=1); ax.text(len(labels) - 0.5, trc.mean(), ' mean', va='bottom', ha='right', fontsize=8)
    ax.set_ylabel('Training frames'); ax.set_title(f'Training frames per sign (largest / smallest = {balance["imbalance_ratio"]})')
    plt.setp(ax.get_xticklabels(), rotation=60, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'class_balance.png', dpi=160); plt.close(fig)
    Xtr, ytr, gtr = X[tr], y[tr], g[tr]
    out = []
    models = best_models()
    names = ['Logistic Regression', 'Decision Tree', 'SVM'] + ([] if quick else ['Random Forest'])
    for name in names:
        for cw in (None, 'balanced'):
            est = clone(models[name]).set_params(class_weight=cw)
            s = cv_scores(lambda: pipe(clone(est)), Xtr, ytr, gtr)
            out.append(dict(model=name, class_weight=str(cw), cv_macro_f1_mean=round(s.mean(), 4), cv_macro_f1_std=round(s.std(), 4)))
            log('class weight', out[-1])
    for w in ('uniform', 'distance'):
        s = cv_scores(lambda: pipe(KNeighborsClassifier(n_neighbors=3, weights=w, n_jobs=-1)), Xtr, ytr, gtr)
        out.append(dict(model='KNN', class_weight=f'neighbour weights={w}', cv_macro_f1_mean=round(s.mean(), 4), cv_macro_f1_std=round(s.std(), 4)))
        log('class weight', out[-1])
    table(OUT / 'class_weight_cv.csv', out)
    return balance, out


# ---------------------------------------------------------------- 5. hand normalisation on/off
def normalisation(quick):
    X, y, ids, t, g, keep, tr, va, te, _ = load_prepared()
    Xtr, ytr, gtr = X[tr], y[tr], g[tr]
    rows = []
    models = best_models()
    for name, est in models.items():
        if quick and name == 'Random Forest':
            continue
        for hand in (False, True):
            s = cv_scores(lambda: pipe(clone(est), hand), Xtr, ytr, gtr)
            rows.append(dict(model=name, features='hand-normalised + scaled' if hand else 'raw coordinates + scaled',
                             cv_macro_f1_mean=round(s.mean(), 4), cv_macro_f1_std=round(s.std(), 4),
                             cv_macro_f1_min_fold=round(s.min(), 4)))
            log('normalisation', rows[-1])
    table(OUT / 'normalisation_ablation_cv.csv', rows)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = [r['model'] for r in rows if r['features'].startswith('raw')]
    raw = [r['cv_macro_f1_mean'] for r in rows if r['features'].startswith('raw')]
    nor = [r['cv_macro_f1_mean'] for r in rows if r['features'].startswith('hand')]
    xx = np.arange(len(names))
    ax.bar(xx - 0.2, raw, 0.4, color=GREY, label='raw coordinates')
    ax.bar(xx + 0.2, nor, 0.4, color=BLUE, label='hand-normalised')
    for i, (a, b) in enumerate(zip(raw, nor)):
        ax.text(i - 0.2, a + 0.005, f'{a:.3f}', ha='center', fontsize=8)
        ax.text(i + 0.2, b + 0.005, f'{b:.3f}', ha='center', fontsize=8)
    ax.set_xticks(xx, names); ax.set_ylim(0, 1.05); ax.set_ylabel('CV macro-F1 (training groups)')
    ax.set_title('Effect of HandNormalizer, same v2 split and same settings'); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'normalisation_ablation.png', dpi=160); plt.close(fig)
    # scaling before/after for a few features
    H = HandNormalizer().transform(Xtr)
    S = StandardScaler().fit_transform(H)
    sc = [dict(stage=s, mean_of_feature_means=round(float(A.mean(0).mean()), 4), min_feature_std=round(float(A.std(0).min()), 4),
               max_feature_std=round(float(A.std(0).max()), 4))
          for s, A in (('raw coordinates', Xtr), ('after HandNormalizer', H), ('after StandardScaler', S))]
    table(OUT / 'scaling_stages.csv', sc)
    # correlation matrices: raw vs normalised
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, A, title in ((axes[0], Xtr, 'Raw coordinates'), (axes[1], H, 'After HandNormalizer')):
        C = np.corrcoef(A[:, np.std(A, 0) > 1e-9].T)
        im = ax.imshow(C, cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_title(f'{title}: feature correlation\nmean |r| = {np.abs(C[np.triu_indices_from(C, 1)]).mean():.2f}')
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(OUT / 'feature_correlation.png', dpi=160, bbox_inches='tight'); plt.close(fig)
    return rows, sc


# ---------------------------------------------------------------- 6. fine-grained hyperparameter curves
def curves():
    X, y, ids, t, g, keep, tr, va, te, _ = load_prepared()
    Xtr, ytr, gtr = X[tr], y[tr], g[tr]
    rows = []
    for w in ('uniform', 'distance'):
        for k in list(range(1, 16)) + [19, 25, 35]:
            s = cv_scores(lambda: pipe(KNeighborsClassifier(n_neighbors=k, weights=w, n_jobs=-1)), Xtr, ytr, gtr)
            rows.append(dict(model='KNN', weights=w, k=k, cv_macro_f1_mean=round(s.mean(), 4), cv_macro_f1_std=round(s.std(), 4)))
    log('knn curve done')
    table(OUT / 'knn_k_curve.csv', rows)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for w, c in (('distance', BLUE), ('uniform', GREY)):
        r = [x for x in rows if x['weights'] == w]
        k = np.array([x['k'] for x in r]); m = np.array([x['cv_macro_f1_mean'] for x in r]); s = np.array([x['cv_macro_f1_std'] for x in r])
        ax.plot(k, m, 'o-', color=c, label=f'weights = {w}', ms=4)
        ax.fill_between(k, m - s / np.sqrt(CV_FOLDS), m + s / np.sqrt(CV_FOLDS), color=c, alpha=0.12)
    best = max(rows, key=lambda x: x['cv_macro_f1_mean'])
    ax.annotate(f"best: k={best['k']}, {best['weights']}\nCV macro-F1 {best['cv_macro_f1_mean']:.3f}",
                (best['k'], best['cv_macro_f1_mean']), xytext=(best['k'] + 6, best['cv_macro_f1_mean'] - 0.01),
                arrowprops=dict(arrowstyle='->'), fontsize=8)
    ax.set_xlabel('k (number of neighbours)'); ax.set_ylabel('CV macro-F1'); ax.legend(frameon=False, fontsize=8)
    ax.set_title('KNN: choosing k by 5-fold group cross-validation on training data (band = ±1 s.e.)')
    fig.tight_layout(); fig.savefig(OUT / 'knn_k_curve.png', dpi=160); plt.close(fig)

    drows = []
    for depth in [4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, None]:
        cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
        tr_s, va_s, depths, leaves = [], [], [], []
        for a, b in cv.split(Xtr, ytr, gtr):
            m = pipe(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(Xtr[a], ytr[a])
            tr_s.append(f1_score(ytr[a], m.predict(Xtr[a]), average='macro'))
            va_s.append(f1_score(ytr[b], m.predict(Xtr[b]), average='macro'))
            depths.append(m.named_steps['model'].get_depth()); leaves.append(m.named_steps['model'].get_n_leaves())
        drows.append(dict(max_depth='None' if depth is None else depth, actual_depth_mean=round(np.mean(depths), 1),
                          leaves_mean=int(np.mean(leaves)), train_macro_f1=round(np.mean(tr_s), 4),
                          cv_macro_f1_mean=round(np.mean(va_s), 4), cv_macro_f1_std=round(np.std(va_s), 4)))
        log('depth', drows[-1])
    table(OUT / 'tree_depth_curve.csv', drows)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    xs = np.arange(len(drows))
    ax.plot(xs, [r['train_macro_f1'] for r in drows], 'o-', color=GREY, label='training folds')
    ax.plot(xs, [r['cv_macro_f1_mean'] for r in drows], 'o-', color=BLUE, label='held-out folds (CV)')
    ax.set_xticks(xs, [f"{r['max_depth']}\n({r['actual_depth_mean']:.0f})" for r in drows], fontsize=7)
    ax.set_xlabel('max_depth setting (actual depth reached)'); ax.set_ylabel('macro-F1'); ax.legend(frameon=False, fontsize=8)
    ax.set_title('Decision Tree: depth vs score; the gap is overfitting')
    fig.tight_layout(); fig.savefig(OUT / 'tree_depth_curve.png', dpi=160); plt.close(fig)
    return rows, drows


# ---------------------------------------------------------------- 7. figures from the saved grid searches
def grid_figures():
    def read(m):
        with (RESULTS / m / 'cv_results.csv').open(newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))
    # SVM heatmap
    r = read('svm'); Cs = ['1', '10', '100', '1000']; gs = ['scale', '0.01', '0.1']
    M = np.array([[next(float(x['cv_macro_f1_mean']) for x in r if x['C'] == c and x['gamma'] == gm) for gm in gs] for c in Cs])
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    im = ax.imshow(M, cmap='Blues', vmin=M.min() - 0.01, vmax=M.max())
    for i in range(len(Cs)):
        for j in range(len(gs)):
            ax.text(j, i, f'{M[i, j]:.4f}', ha='center', va='center', fontsize=8, color='white' if M[i, j] > M.mean() else 'black')
    ax.set_xticks(range(len(gs)), gs); ax.set_yticks(range(len(Cs)), Cs); ax.set_xlabel('gamma'); ax.set_ylabel('C')
    ax.set_title('SVM grid: CV macro-F1'); fig.tight_layout(); fig.savefig(OUT / 'svm_grid.png', dpi=160); plt.close(fig)
    # LR C curve
    r = sorted(read('logistic_regression'), key=lambda x: float(x['C']))
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    C = [float(x['C']) for x in r]
    ax.plot(C, [float(x['train_macro_f1_mean']) for x in r], 'o-', color=GREY, label='training folds')
    ax.errorbar(C, [float(x['cv_macro_f1_mean']) for x in r], yerr=[float(x['cv_macro_f1_std']) for x in r], fmt='o-',
                color=BLUE, capsize=3, label='held-out folds')
    ax.set_xscale('log'); ax.set_xlabel('C (1 / regularisation strength)'); ax.set_ylabel('macro-F1')
    ax.set_title('Logistic Regression: choosing C'); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'lr_c_curve.png', dpi=160); plt.close(fig)
    # RF bars
    r = sorted(read('random_forest'), key=lambda x: -float(x['cv_macro_f1_mean']))
    fig, ax = plt.subplots(figsize=(7, 4))
    lab = [f"depth={x['max_depth'] or 'None'}, feat={x['max_features']}, leaf={x['min_samples_leaf']}" for x in r]
    ax.barh(range(len(r)), [float(x['cv_macro_f1_mean']) for x in r], color=[BLUE] + [GREY] * (len(r) - 1))
    ax.set_yticks(range(len(r)), lab, fontsize=7); ax.invert_yaxis(); ax.set_xlim(0.89, 0.925)
    ax.set_xlabel('CV macro-F1'); ax.set_title('Random Forest: all 18 settings tried')
    fig.tight_layout(); fig.savefig(OUT / 'rf_grid.png', dpi=160); plt.close(fig)


# ---------------------------------------------------------------- 8. version comparison figure
def versions_figure():
    v = {'Random Forest': (99.87, 68.07, 97.78), 'KNN': (99.85, 65.87, 90.24), 'Decision Tree': (99.08, 64.71, 85.38)}
    for m, name in (('logistic_regression', 'Logistic Regression'), ('svm', 'SVM')):
        v[name] = (None, None, json.loads((RESULTS / m / 'metrics.json').read_text())['scores']['test']['accuracy_pct'])
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    xx = np.arange(len(v))
    for k, (lab, c) in enumerate((('v0 random split (leaky)', RED), ('v1 group split, raw coords', ORANGE), ('v2 final', BLUE))):
        vals = [x[k] for x in v.values()]
        ax.bar(xx + (k - 1) * 0.27, [0 if a is None else a for a in vals], 0.27, color=c, label=lab)
        for i, a in enumerate(vals):
            ax.text(i + (k - 1) * 0.27, (a or 0) + 1, '-' if a is None else f'{a:.1f}', ha='center', fontsize=7)
    ax.set_xticks(xx, list(v)); ax.set_ylabel('Test accuracy %'); ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.12))
    ax.set_title('Test accuracy across versions (each version tests a different, harder population)')
    fig.tight_layout(); fig.savefig(OUT / 'versions.png', dpi=160); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--only', nargs='*', help='run only these parts: raw twins outliers weights norm curves grids versions')
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'evidence.json'
    ev = json.loads(path.read_text()) if path.exists() else {}
    want = lambda k: not a.only or k in a.only
    if want('grids'): grid_figures()
    if want('versions'): versions_figure()
    if want('raw') and RAW.exists(): ev['raw_quality'] = raw_quality()
    if want('twins'): ev['near_twins'] = near_twins()
    if want('weights'): ev['class_balance'], ev['class_weight_cv'] = class_weights(a.quick)
    if want('norm'): ev['normalisation_cv'], ev['scaling_stages'] = normalisation(a.quick)
    if want('outliers'): ev['outlier_counts'], ev['outlier_removal_cv'] = outliers(a.quick)
    if want('curves'):
        knn, tree = curves()
        ev['knn_best'] = max(knn, key=lambda x: x['cv_macro_f1_mean']); ev['tree_depth_curve'] = tree
    path.write_text(json.dumps(ev, indent=2, default=str) + '\n', encoding='utf-8')
    log('done ->', OUT)


if __name__ == '__main__':
    main()
