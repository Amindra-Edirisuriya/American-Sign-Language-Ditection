"""Member 4: Decision Tree. Tuned on training groups only; see src/training/trainer.py."""
from sklearn.tree import DecisionTreeClassifier
from src.common import load_config
from src.training.trainer import cli

GRID = load_config('models')['decision_tree']   # hyperparameter grid: configs/models.json

def build_model():
    return DecisionTreeClassifier(random_state=42)

if __name__ == '__main__':
    cli('decision_tree', build_model(), GRID)
