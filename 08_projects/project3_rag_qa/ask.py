"""RAG问答（教学版）：检索topk并输出引用片段
运行：
    python 08_projects/project3_rag_qa/ask.py
"""
from __future__ import annotations
import json
import re
import numpy as np
from pathlib import Path


def simple_embed(text: str, dim: int = 512):
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[A-Za-z]+|[\u4e00-\u9fa5]+", text.lower())
    for t in tokens:
        vec[hash(t) % dim] += 1.0
    vec /= (np.linalg.norm(vec) + 1e-9)
    return vec


def main():
    embs = np.load("artifacts/index_embs.npy")
    chunks = json.loads(Path("artifacts/index_chunks.json").read_text(encoding="utf-8"))

    query = input("Question> ").strip()
    q = simple_embed(query)
    scores = embs @ q
    idx = np.argsort(scores)[::-1][:3]

    print("\nTop contexts:")
    for i in idx:
        print("- idx:", int(i), "score:", float(scores[i]))
        print(chunks[i][:260].replace("\n", " "), "...\n")


if __name__ == "__main__":
    main()
