"""线性回归（从零实现）：正规方程 + 梯度下降
运行：
    python 03_ml_from_scratch/linear_regression_scratch.py
"""
from __future__ import annotations
import numpy as np


def make_data(n: int = 200, noise: float = 0.5, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=n)
    y = 2.0 * x + 1.0 + rng.normal(0, noise, size=n)
    return x.reshape(-1, 1), y.reshape(-1, 1)


def add_bias(X: np.ndarray) -> np.ndarray:
    return np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)


def mse(y_hat: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((y_hat - y) ** 2))


def normal_equation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """w = (X^T X)^{-1} X^T y"""
    return np.linalg.pinv(X.T @ X) @ X.T @ y


def gradient_descent(X: np.ndarray, y: np.ndarray, lr: float = 0.05, steps: int = 2000):
    w = np.zeros((X.shape[1], 1))
    n = X.shape[0]
    for t in range(steps):
        y_hat = X @ w
        grad = (2.0 / n) * X.T @ (y_hat - y)
        w -= lr * grad
        if (t + 1) % 400 == 0:
            print(f"step {t+1}: loss={mse(y_hat, y):.4f}")
    return w


def main():
    X, y = make_data()
    Xb = add_bias(X)

    w_ne = normal_equation(Xb, y)
    y_hat_ne = Xb @ w_ne
    print("normal equation w:", w_ne.ravel(), "mse:", mse(y_hat_ne, y))

    w_gd = gradient_descent(Xb, y)
    y_hat_gd = Xb @ w_gd
    print("gradient descent w:", w_gd.ravel(), "mse:", mse(y_hat_gd, y))


if __name__ == "__main__":
    main()
