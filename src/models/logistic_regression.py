"""Logistic Regression (new in v2). Tuned on training groups only; see src/training/trainer.py."""
from sklearn.linear_model import LogisticRegression
from src.common import load_config
from src.training.trainer import cli

GRID = load_config('models')['logistic_regression']   # hyperparameter grid: configs/models.json

def build_model():
    return LogisticRegression(max_iter=5000)

if __name__ == '__main__':
    cli('logistic_regression', build_model(), GRID)
