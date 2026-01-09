"""sklearn 表格任务最小Pipeline：清洗->特征->训练->评估
运行：
    python 04_ml_with_sklearn/tabular_pipeline.py
"""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression


def make_synthetic(n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, size=n).astype(float)
    income = rng.normal(6000, 2000, size=n)
    city = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    # missing
    income[rng.random(n) < 0.05] = np.nan

    # label with some rule + noise
    logits = 0.03 * (age - 35) + 0.0004 * (np.nan_to_num(income, nan=6000) - 6000) + (city == "A") * 0.4
    p = 1 / (1 + np.exp(-logits))
    y = (rng.random(n) < p).astype(int)

    X = {
        "age": age,
        "income": income,
        "city": city,
    }
    return X, y


def main():
    X, y = make_synthetic()
    # sklearn可以直接用dict-like转成DataFrame，但为避免pandas依赖，这里用numpy结构化
    import pandas as pd
    X = pd.DataFrame(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    num_cols = ["age", "income"]
    cat_cols = ["city"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore")),
    ])

    pre = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

    clf = Pipeline([
        ("pre", pre),
        ("model", LogisticRegression(max_iter=200)),
    ])

    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print("AUC:", auc)


if __name__ == "__main__":
    main()
