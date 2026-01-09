"""逻辑回归（从零实现）：二分类 + 交叉熵
运行：
    python 03_ml_from_scratch/logistic_regression_scratch.py
"""
from __future__ import annotations
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def make_data(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    # 两团高斯
    x0 = rng.normal([-2, -2], [1.0, 1.0], size=(n//2, 2))
    x1 = rng.normal([ 2,  2], [1.0, 1.0], size=(n//2, 2))
    X = np.vstack([x0, x1])
    y = np.vstack([np.zeros((n//2, 1)), np.ones((n//2, 1))])
    # shuffle
    idx = rng.permutation(n)
    return X[idx], y[idx]


def add_bias(X: np.ndarray) -> np.ndarray:
    return np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)


def bce(y_hat: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-9
    y_hat = np.clip(y_hat, eps, 1 - eps)
    return float(-np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)))


def train(X: np.ndarray, y: np.ndarray, lr: float = 0.2, steps: int = 2000):
    w = np.zeros((X.shape[1], 1))
    n = X.shape[0]
    for t in range(steps):
        p = sigmoid(X @ w)
        grad = (1.0 / n) * X.T @ (p - y)
        w -= lr * grad
        if (t + 1) % 400 == 0:
            print(f"step {t+1}: loss={bce(p, y):.4f}")
    return w


def predict(X: np.ndarray, w: np.ndarray, thr: float = 0.5):
    p = sigmoid(X @ w)
    return (p >= thr).astype(int), p


def main():
    X, y = make_data()
    Xb = add_bias(X)
    w = train(Xb, y)
    y_pred, p = predict(Xb, w)
    acc = (y_pred == y).mean()
    print("w:", w.ravel())
    print("acc:", float(acc))


if __name__ == "__main__":
    main()
