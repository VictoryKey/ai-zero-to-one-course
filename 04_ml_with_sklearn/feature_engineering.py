"""特征工程常见招式：分箱、交叉、目标编码（示意）
运行：
    python 04_ml_with_sklearn/feature_engineering.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def binning(series: pd.Series, bins, labels=None):
    return pd.cut(series, bins=bins, labels=labels, include_lowest=True)


def main():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "age": rng.integers(18, 70, size=10),
        "income": rng.normal(6000, 2000, size=10),
        "city": rng.choice(["A", "B", "C"], size=10),
        "y": rng.integers(0, 2, size=10),
    })
    df["age_bin"] = binning(df["age"], bins=[17, 25, 35, 50, 70])
    df["income_log"] = np.log1p(np.clip(df["income"], a_min=0, a_max=None))
    df["age_x_city"] = df["age_bin"].astype(str) + "_" + df["city"]
    print(df)


if __name__ == "__main__":
    main()
