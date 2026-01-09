"""模型评估套路：混淆矩阵、PR、阈值
运行：
    python 04_ml_with_sklearn/model_eval.py
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_curve, auc


def choose_threshold(y_true, y_score, min_precision=0.8):
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    # thr长度比prec少1
    best = None
    for i in range(len(thr)):
        if prec[i] >= min_precision:
            best = thr[i]
            break
    return best, prec, rec, thr


def main():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=200)
    y_score = rng.random(200)

    t, prec, rec, thr = choose_threshold(y_true, y_score, min_precision=0.7)
    print("chosen threshold:", t)

    y_pred = (y_score >= (t if t is not None else 0.5)).astype(int)
    print("confusion:\n", confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, digits=3))

    pr_auc = auc(rec, prec)
    print("PR AUC:", pr_auc)


if __name__ == "__main__":
    main()
