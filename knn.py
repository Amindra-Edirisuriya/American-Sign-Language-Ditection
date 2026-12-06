"""Member 3: K nearest neighbours. Tuned on training groups only; see evaluation.py."""
from sklearn.neighbors import KNeighborsClassifier
from evaluation import cli

GRID = {
    'n_neighbors': [3, 5, 9, 15, 25],     # larger k votes over more neighbours
    'weights': ['uniform', 'distance'],   # 'distance' trusts closer neighbours more
}

def build_model():
    return KNeighborsClassifier(n_jobs=1)

if __name__ == '__main__':
    cli('knn', build_model(), GRID)
