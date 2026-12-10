"""Member 2: Random Forest. Tuned on training groups only; see src/training/trainer.py."""
from sklearn.ensemble import RandomForestClassifier
from src.common import load_config
from src.training.trainer import cli

GRID = load_config('models')['random_forest']   # hyperparameter grid: configs/models.json

def build_model():
    return RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1)

if __name__ == '__main__':
    cli('random_forest', build_model(), GRID)
