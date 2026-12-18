"""Selective digit recognition. The model never sees an evaluation label."""
import numpy as np
from scipy.special import softmax, log_softmax
from scipy.optimize import minimize_scalar
from scipy.ndimage import shift
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def scan(images, severity):
    # Shift the whole batch horizontally. No interpolation across examples.
    return shift(images.astype(float), (0, 0, severity), order=1, mode="constant")


class Recognizer:
    def __init__(self, seed=42):
        data = load_digits()
        x, y = data.images / 16., data.target
        fit, self.test = train_test_split(np.arange(len(y)), test_size=.30,
                                          stratify=y, random_state=seed)
        train, cal = train_test_split(fit, test_size=.20, stratify=y[fit],
                                      random_state=seed)
        self.parts = train, cal, self.test
        self.x, self.y = x, y
        flat = x.reshape(len(x), -1)
        self.linear = LogisticRegression(C=5, max_iter=500).fit(flat[train], y[train])
        self.knn = KNeighborsClassifier(n_neighbors=7, weights="distance").fit(
            flat[train], y[train])
        logits = self.linear.decision_function(flat[cal])

        def loss(t):
            return -log_softmax(logits / t, axis=1)[np.arange(len(cal)), y[cal]].mean()

        self.temperature = float(minimize_scalar(loss, bounds=(.1, 5),
                                                  method="bounded").x)
        self.nll = [float(loss(t)) for t in (1, self.temperature)]

    def predict(self, images):
        flat = np.asarray(images).reshape(-1, 64)
        prob = softmax(self.linear.decision_function(flat) / self.temperature, axis=1)
        label = prob.argmax(1)
        votes = self.knn.predict_proba(flat)
        support = votes[np.arange(len(label)), label]
        # Ranking heuristic only. Do not interpret as a probability of error.
        risk = 1 - (prob.max(1) + support) / 2
        return label, prob.max(1), votes.argmax(1), risk, support
