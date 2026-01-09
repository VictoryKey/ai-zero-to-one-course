"""项目1推理脚本：加载模型并预测
运行：
    python 08_projects/project1_tabular_classification/predict.py
"""
from __future__ import annotations
import joblib
import pandas as pd
from pathlib import Path


def main():
    model_path = Path("artifacts/tabular_clf.joblib")
    clf = joblib.load(model_path)

    X_new = pd.DataFrame([
        {"age": 22, "income": 4500, "city": "B"},
        {"age": 55, "income": 12000, "city": "A"},
    ])
    proba = clf.predict_proba(X_new)[:, 1]
    print("proba:", proba)


if __name__ == "__main__":
    main()
