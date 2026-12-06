"""Logistic Regression (new in v2). Tuned on training groups only; see evaluation.py."""
from sklearn.linear_model import LogisticRegression
from evaluation import cli

GRID = {
    'C': [0.01, 0.1, 1, 10, 100],         # small C = strong L2 penalty = simpler boundary
}

def build_model():
    return LogisticRegression(max_iter=5000)

if __name__ == '__main__':
    cli('logistic_regression', build_model(), GRID)
