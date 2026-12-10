"""Support Vector Machine, RBF kernel (new in v2). Tuned on training groups only; see src/training/trainer.py."""
from sklearn.svm import SVC
from src.common import load_config
from src.training.trainer import cli

GRID = load_config('models')['svm']   # hyperparameter grid: configs/models.json

def build_model():
    # probability=False: faster, and src/prediction/predict.py ranks classes with decision_function instead.
    return SVC(kernel='rbf', random_state=42)

if __name__ == '__main__':
    cli('svm', build_model(), GRID)
