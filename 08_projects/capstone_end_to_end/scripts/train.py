"""Capstone训练：统一配置 + 保存模型（教学版）
运行：
    python 08_projects/capstone_end_to_end/scripts/train.py
"""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


def make_data(n=8000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 70, size=n).astype(float),
        "income": rng.normal(6000, 2000, size=n),
        "city": rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2]),
    })
    df.loc[rng.random(n) < 0.05, "income"] = np.nan
    logits = 0.03 * (df["age"] - 35) + 0.0004 * (df["income"].fillna(6000) - 6000) + (df["city"] == "A") * 0.4
    p = 1 / (1 + np.exp(-logits))
    y = (rng.random(n) < p).astype(int)
    return df, y


def build_pipeline():
    num_cols = ["age", "income"]
    cat_cols = ["city"]
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])
    model = LogisticRegression(max_iter=300)
    return Pipeline([("pre", pre), ("model", model)])


def main():
    cfg = {
        "seed": 0,
        "test_size": 0.2,
        "model": "logreg",
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    X, y = make_data(seed=cfg["seed"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=cfg["test_size"], random_state=42, stratify=y)

    clf = build_pipeline()
    clf.fit(X_tr, y_tr)

    joblib.dump(clf, "artifacts/model.joblib")
    # 保存一份“训练分布”用于漂移检测
    X_tr.describe(include="all").to_csv("artifacts/train_profile.csv")
    print("saved artifacts/model.joblib")


if __name__ == "__main__":
    main()
