"""Member 4: Decision Tree. Tuned on training groups only; see evaluation.py."""
from sklearn.tree import DecisionTreeClassifier
from evaluation import cli

GRID = {
    'max_depth': [None, 25, 15, 10],      # limit how many questions a path may ask
    'min_samples_leaf': [1, 5, 10],       # a leaf must cover at least this many frames
    'ccp_alpha': [0.0, 1e-4, 1e-3],       # cost-complexity pruning strength
}

def build_model():
    return DecisionTreeClassifier(random_state=42)

if __name__ == '__main__':
    cli('decision_tree', build_model(), GRID)
