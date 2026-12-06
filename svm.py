"""Support Vector Machine, RBF kernel (new in v2). Tuned on training groups only; see evaluation.py."""
from sklearn.svm import SVC
from evaluation import cli

GRID = {
    'C': [1, 10, 100, 1000],              # trade-off: wide margin vs fitting every training frame
    'gamma': ['scale', 0.01, 0.1],        # how far one support vector's influence reaches
}

def build_model():
    # probability=False: faster, and predict.py ranks classes with decision_function instead.
    return SVC(kernel='rbf', random_state=42)

if __name__ == '__main__':
    cli('svm', build_model(), GRID)
