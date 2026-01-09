"""Capstone评估：离线指标 + 误差分析（教学版）
运行：
    python 08_projects/capstone_end_to_end/scripts/eval.py
"""
from __future__ import annotations
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split


def make_data(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(18, 70, size=n).astype(float),
        "income": rng.normal(6000, 2200, size=n),
        "city": rng.choice(["A", "B", "C"], size=n, p=[0.45, 0.35, 0.20]),
    })
    df.loc[rng.random(n) < 0.06, "income"] = np.nan
    logits = 0.03 * (df["age"] - 35) + 0.0004 * (df["income"].fillna(6000) - 6000) + (df["city"] == "A") * 0.4
    p = 1 / (1 + np.exp(-logits))
    y = (rng.random(n) < p).astype(int)
    return df, y


def main():
    clf = joblib.load("artifacts/model.joblib")
    X, y = make_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=42, stratify=y)

    proba = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    pred = (proba >= 0.5).astype(int)
    print("AUC:", auc)
    print(classification_report(y_te, pred, digits=3))

    # 简单误差分析：看看哪些city更容易错
    df = X_te.copy()
    df["y_true"] = y_te
    df["y_pred"] = pred
    df["err"] = (df["y_true"] != df["y_pred"]).astype(int)
    print("\nerror rate by city:")
    print(df.groupby("city")["err"].mean())


if __name__ == "__main__":
    main()
