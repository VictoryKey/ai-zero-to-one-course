"""Numpy入门：张量/矩阵计算的地基
运行：
    python 02_math_and_stats/numpy_intro.py
"""
import numpy as np


def main():
    a = np.array([1, 2, 3], dtype=np.float32)
    b = np.array([10, 20, 30], dtype=np.float32)
    print("a:", a, "shape:", a.shape)
    print("b:", b, "shape:", b.shape)
    print("a+b:", a + b)
    print("a*b:", a * b)

    X = np.random.randn(4, 3)
    w = np.random.randn(3, 1)
    y = X @ w  # 矩阵乘法
    print("X shape:", X.shape, "w shape:", w.shape, "y shape:", y.shape)

    # 广播
    m = X.mean(axis=0)
    X_centered = X - m
    print("mean:", m)
    print("centered mean:", X_centered.mean(axis=0))


if __name__ == "__main__":
    main()
