"""Member 2: Random Forest. Tuned on training groups only; see evaluation.py."""
from sklearn.ensemble import RandomForestClassifier
from evaluation import cli

GRID = {
    'max_depth': [None, 20, 12],          # shallower trees memorise less
    'min_samples_leaf': [1, 2, 5],        # bigger leaves = smoother decisions
    'max_features': ['sqrt', 0.3],        # features tried at each split
}

def build_model():
    return RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1)

if __name__ == '__main__':
    cli('random_forest', build_model(), GRID)
