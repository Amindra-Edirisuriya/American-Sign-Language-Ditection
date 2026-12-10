"""Member 3: K nearest neighbours. Tuned on training groups only; see src/training/trainer.py."""
from sklearn.neighbors import KNeighborsClassifier
from src.common import load_config
from src.training.trainer import cli

GRID = load_config('models')['knn']   # hyperparameter grid: configs/models.json

def build_model():
    return KNeighborsClassifier(n_jobs=1)

if __name__ == '__main__':
    cli('knn', build_model(), GRID)
