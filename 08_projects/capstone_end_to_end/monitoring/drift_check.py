"""简单漂移检测（教学版）
思路：
- 读取训练期profile（均值/分位数）
- 读取线上/新数据profile
- 对数值特征比较均值变化，对类别特征比较频率变化（可扩展到PSI/KS等）

运行：
    python 08_projects/capstone_end_to_end/monitoring/drift_check.py
"""
from __future__ import annotations
import pandas as pd


def main():
    train_profile = pd.read_csv("artifacts/train_profile.csv", index_col=0)
    # 这里用一个“模拟线上数据”替代（真实情况你读取线上采样数据）
    # 你可以把这块替换成：pd.read_csv("online_sample.csv")
    import numpy as np
    rng = np.random.default_rng(2)
    online = pd.DataFrame({
        "age": rng.integers(18, 70, size=2000).astype(float),
        "income": rng.normal(6500, 2600, size=2000),  # 故意偏移
        "city": rng.choice(["A", "B", "C"], size=2000, p=[0.35, 0.45, 0.20]),
    })
    online_profile = online.describe(include="all")

    # 数值均值漂移
    for col in ["age", "income"]:
        m_train = float(train_profile.loc["mean", col])
        m_online = float(online_profile.loc["mean", col])
        rel = (m_online - m_train) / (abs(m_train) + 1e-9)
        print(f"{col}: train mean={m_train:.2f}, online mean={m_online:.2f}, rel_change={rel:.3f}")

    # 类别频率漂移
    vc = online["city"].value_counts(normalize=True)
    print("\nonline city freq:\n", vc)


if __name__ == "__main__":
    main()
