"""Follow-up experiment designed after seeing the failure. Train partition only."""
from sklearn.linear_model import LogisticRegression
import numpy as np
from engine import Recognizer, scan

if __name__ == '__main__':
    m = Recognizer()
    train, _, test = m.parts
    augmented = np.concatenate([scan(m.x[train], d) for d in (0, .5, 1)])
    fixed = LogisticRegression(C=5, max_iter=500).fit(
        augmented.reshape(-1, 64), np.tile(m.y[train], 3))
    print("offset,original_errors,augmented_errors")
    for d in (0, .5, 1, -.5):
        batch = scan(m.x[test], d).reshape(-1, 64)
        counts = [np.sum(model.predict(batch) != m.y[test]) for model in (m.linear, fixed)]
        print(d, *counts, sep=",")
