"""KMeans（从零实现）
运行：
    python 03_ml_from_scratch/kmeans_scratch.py
"""
from __future__ import annotations
import numpy as np


def make_data(n: int = 600, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = np.array([[-3, -3], [0, 3], [3, -2]], dtype=float)
    X = []
    for c in centers:
        X.append(rng.normal(c, [0.8, 0.8], size=(n // 3, 2)))
    X = np.vstack(X)
    rng.shuffle(X)
    return X


def kmeans(X: np.ndarray, k: int = 3, steps: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    # init centers by random samples
    centers = X[rng.choice(len(X), size=k, replace=False)]
    for t in range(steps):
        # assign
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        # update
        new_centers = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        shift = np.linalg.norm(new_centers - centers)
        centers = new_centers
        print(f"step {t+1}: center shift={shift:.4f}")
        if shift < 1e-4:
            break
    return centers, labels


def main():
    X = make_data()
    centers, labels = kmeans(X, k=3)
    print("centers:\n", centers)
    print("label counts:", np.bincount(labels))


if __name__ == "__main__":
    main()
