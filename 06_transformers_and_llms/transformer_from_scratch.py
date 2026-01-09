"""Transformer注意力最小实现（教学版）
目标：让你看懂Self-Attention到底算了啥，而不是追求性能。
运行：
    python 06_transformers_and_llms/transformer_from_scratch.py
"""
from __future__ import annotations
import numpy as np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def self_attention(X, Wq, Wk, Wv):
    """单头自注意力：Attention(Q,K,V)=softmax(QK^T/sqrt(d))*V"""
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv
    d = Q.shape[-1]
    scores = (Q @ K.T) / np.sqrt(d)
    A = softmax(scores, axis=-1)
    out = A @ V
    return out, A


def main():
    np.random.seed(0)
    T, d_model, d_head = 5, 8, 4
    X = np.random.randn(T, d_model)  # 5个token的embedding
    Wq = np.random.randn(d_model, d_head)
    Wk = np.random.randn(d_model, d_head)
    Wv = np.random.randn(d_model, d_head)

    out, A = self_attention(X, Wq, Wk, Wv)
    print("attention matrix A shape:", A.shape)
    print("A (row sum should be 1):\n", A)
    print("output shape:", out.shape)
    print("output sample:\n", out[:2])


if __name__ == "__main__":
    main()
