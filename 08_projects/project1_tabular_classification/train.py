"""项目1训练脚本：表格二分类（合成数据）
运行：
    python 08_projects/project1_tabular_classification/train.py
"""
from __future__ import annotations
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression


def make_synthetic(n: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 70, size=n).astype(float)
    income = rng.normal(6000, 2000, size=n)
    city = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    income[rng.random(n) < 0.05] = np.nan

    logits = 0.03 * (age - 35) + 0.0004 * (np.nan_to_num(income, nan=6000) - 6000) + (city == "A") * 0.4
    p = 1 / (1 + np.exp(-logits))
    y = (rng.random(n) < p).astype(int)

    X = pd.DataFrame({"age": age, "income": income, "city": city})
    return X, y


def build_pipeline():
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
    model = LogisticRegression(max_iter=300)
    return Pipeline([("pre", pre), ("model", model)])


def main():
    X, y = make_synthetic()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = build_pipeline()
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, proba)
    pred = (proba >= 0.5).astype(int)
    print("AUC:", auc)
    print(classification_report(y_te, pred, digits=3))

    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_dir / "tabular_clf.joblib")
    print("saved:", (out_dir / "tabular_clf.joblib").resolve())


if __name__ == "__main__":
    main()
