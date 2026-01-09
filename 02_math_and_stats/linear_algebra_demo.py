"""线性代数直觉演示：向量、投影、PCA直觉
运行：
    python 02_math_and_stats/linear_algebra_demo.py
"""
import numpy as np


def projection(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """把向量u投影到v上"""
    v_norm2 = (v @ v)
    return (u @ v) / v_norm2 * v


def main():
    u = np.array([2.0, 1.0])
    v = np.array([1.0, 0.0])
    print("u:", u, "v:", v)
    print("proj(u on v):", projection(u, v))

    # 简化版PCA直觉：构造二维数据，寻找最大方差方向
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(0, 1.0, size=n)
    y = 2.0 * x + rng.normal(0, 0.3, size=n)
    X = np.stack([x, y], axis=1)
    X -= X.mean(axis=0)

    cov = (X.T @ X) / (n - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
    print("cov:\n", cov)
    print("top eigenvalue:", eigvals[0])
    print("top eigenvector (principal direction):", eigvecs[:, 0])


if __name__ == "__main__":
    main()
